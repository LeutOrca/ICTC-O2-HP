"""CPU-AMD qualification of the integer, real, flat time-graded O(2) adapter."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path

import pytest

# The full qualification is opt-in. Its launcher enforces the allocation,
# interpreter, GPU HOLD and source seal before selecting this campaign.
if os.environ.get("O2_TR_STAGE") not in {"smoke", "qualification"}:
    pytest.skip("Full CPU-AMD qualification is opt-in; use its campaign launcher", allow_module_level=True)
if (not os.environ.get("SLURM_JOB_ID")
        or os.environ.get("SLURM_JOB_PARTITION") != "CPU-AMD"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or not os.environ.get("O2_TR_SNAPSHOT")
        or not os.environ.get("O2_TR_OUTPUT")):
    pytest.skip("Full qualification requires the CPU-AMD launcher environment", allow_module_level=True)

import torch
from torch import nn

from ictc_o2_hp import TensorProduct, o2_math
from ictc_o2_hp.native_o2 import canonical_blocks, full_parity_blocks
from ictc_o2_hp import (
    TimeParityTensorProduct, TimeReversal, coupled_time_parity,
)


ROOT = Path(os.environ["O2_TR_SNAPSHOT"])
CONTRACT = json.loads((ROOT / "configs/o2_time_reversal_amd_r1.json").read_text())
SEEDS = CONTRACT["seeds"]
LAYOUTS = CONTRACT["space_layouts"]
SMALL = [(m, c, 17, layout) for m in range(7) for c in (1, 3) for layout in LAYOUTS]
MEDIUM = [(m, c, 257, layout) for m in range(1, 7) for c in (32, 128) for layout in LAYOUTS]
LARGE = [(m, c, 8192, layout) for m in (1, 6) for c in (32, 128) for layout in LAYOUTS]
CASES = SMALL + MEDIUM + LARGE
SMOKE = os.environ.get("O2_TR_STAGE") == "smoke"
if SMOKE:
    SEEDS = [SEEDS[0]]
    CASES = [(0, 1, 17, "canonical"), (2, 3, 257, "full")]


class Checks:
    def __init__(self):
        self.rows = []
        self.metadata = {}

    def close(self, name, actual, expected, diagnostic=False):
        a, b = actual.detach().double(), expected.detach().double()
        assert a.device.type == b.device.type == "cpu"
        assert a.shape == b.shape, (name, a.shape, b.shape)
        atol = CONTRACT["fp64_diagnostic_atol"] if diagnostic else CONTRACT["fp32_atol"]
        rtol = CONTRACT["fp64_diagnostic_rtol"] if diagnostic else CONTRACT["fp32_rtol"]
        difference = (a - b).abs()
        finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        passed = finite and bool((difference <= atol + rtol * b.abs()).all())
        self.rows.append({
            "name": name, "numel": a.numel(), "atol": atol, "rtol": rtol,
            "max_abs": float(difference.max()) if a.numel() else 0.0,
            "relative_l2": float((a-b).norm() / b.norm().clamp_min(1.e-30)),
            "passed": passed,
        })
        if not passed:
            torch.save({"name": name, "actual": actual.detach().cpu(),
                        "reference": expected.detach().cpu(), "atol": atol, "rtol": rtol},
                       Path(os.environ["O2_TR_OUTPUT"])/"FAILURE_ARRAYS.pt")
        assert passed, self.rows[-1]


@pytest.fixture
def checks(request):
    result = Checks()
    yield result
    name = hashlib.sha256(request.node.nodeid.encode()).hexdigest()[:20]
    out = Path(os.environ["O2_TR_OUTPUT"]) / "checks"
    out.mkdir(parents=True, exist_ok=True)
    (out / (name + ".json")).write_text(json.dumps({
        "test": request.node.nodeid, "metadata": result.metadata, "checks": result.rows,
    }, indent=2) + "\n")


def candidate(m, c, layout, seed):
    torch.manual_seed(seed)
    module = TimeParityTensorProduct(lambda: TensorProduct(c, m, parity=layout)).float()
    assert len(list(module.parameters())) == 4
    assert all(p.requires_grad and p.device.type == "cpu" for p in module.parameters())
    return module


def inputs(module, edges, seed, dtype=torch.float32):
    generator = torch.Generator(device="cpu").manual_seed(seed + 941)
    width = module.products["pp"].representation_dimension
    return tuple((0.3 * torch.randn(edges, width, generator=generator)).to(dtype).requires_grad_()
                 for _ in range(4))


def reverse(pair):
    return TimeReversal(1)(pair[0]), TimeReversal(-1)(pair[1])


def spatial_action(value, m, c, layout, angle, reflection):
    """Independent analytic real R(m theta) S action in stored copy bases."""
    blocks = (canonical_blocks if layout == "canonical" else full_parity_blocks)(m, c)
    output, cursor = [], 0
    determinant = -1 if reflection else 1
    for block in blocks:
        width = block.multiplicity * block.irrep_dimension
        x = value[..., cursor:cursor+width].reshape(*value.shape[:-1], block.multiplicity, block.irrep_dimension)
        if not block.frequency:
            y = x if block.key[1] == 1 else determinant * x
        else:
            cs, sn = math.cos(block.frequency * angle), math.sin(block.frequency * angle)
            matrix = value.new_tensor([[cs, -determinant * sn], [sn, determinant * cs]])
            y = torch.einsum("ij,...cj->...ci", matrix, x)
            if layout == "full":
                y = torch.cat((y[..., :c, :], determinant * y[..., c:, :]), dim=-2)
        output.append(y.flatten(start_dim=-2))
        cursor += width
    return torch.cat(output, dim=-1)


class DenseReference(nn.Module):
    """Dense per-path CG oracle, with independently enumerated time routing.

    Weights are four packed leaves matching the candidate, while arithmetic
    uses dense einsum and cyclic gathers instead of the HP sparse CPU path.
    FP64 CGs are constructed before any cast. No hidden FP32 compute cast.
    """

    def __init__(self, module, m, c, layout, dtype):
        super().__init__()
        self.channels, self.layout = c, layout
        self.blocks = (canonical_blocks if layout == "canonical" else full_parity_blocks)(m, c)
        self.by_key = {block.key: block for block in self.blocks}
        self.weights = nn.ParameterList([nn.Parameter(p.detach().to(dtype).clone()) for p in module.parameters()])
        self.paths = []
        cursor = 0
        for first in self.blocks:
            for second in self.blocks:
                for key in o2_math.o2_valid_output_keys(first.key, second.key):
                    if key not in self.by_key:
                        continue
                    out = self.by_key[key]
                    cg = o2_math.o2_cg_tensor(first.key, second.key, key, dtype=torch.float64)
                    cg = cg * (math.sqrt(out.irrep_dimension) / cg.norm())
                    name = "cg_" + str(len(self.paths))
                    self.register_buffer(name, cg.to(dtype))
                    self.paths.append((first, second, out, cursor, cursor+out.multiplicity, name))
                    cursor += out.multiplicity
        assert cursor == self.weights[0].numel()
        self.register_buffer("j", torch.tensor([[0., -1.], [1., 0.]], dtype=dtype))

    def unpack(self, value):
        blocks, cursor = {}, 0
        for block in self.blocks:
            width = block.multiplicity * block.irrep_dimension
            x = value[..., cursor:cursor+width].reshape(*value.shape[:-1], block.multiplicity, block.irrep_dimension)
            if block.frequency and self.layout == "full":
                x = torch.cat((x[..., :self.channels, :], x[..., self.channels:, :] @ self.j.T), dim=-2)
            blocks[block.key] = x
            cursor += width
        return blocks

    def forward(self, left, right):
        unpacked_left, unpacked_right = [self.unpack(x) for x in left], [self.unpack(y) for y in right]
        outputs = []
        for tau_out in (1, -1):
            accumulated = {b.key: None for b in self.blocks}
            for a, tau_a in enumerate((1, -1)):
                for b, tau_b in enumerate((1, -1)):
                    if tau_a * tau_b != tau_out:
                        continue
                    w = self.weights[2*a+b]
                    for first, second, out, start, end, name in self.paths:
                        idx = torch.arange(out.multiplicity)
                        x = unpacked_left[a][first.key].index_select(-2, idx % first.multiplicity)
                        y = unpacked_right[b][second.key].index_select(-2, idx % second.multiplicity)
                        # Form the angular tensor before applying the scalar
                        # path weight, as in the frozen operator equation.
                        # A four-factor einsum may instead absorb w into an
                        # input and use a different FP32 weight-VJP reduction.
                        outer = x.unsqueeze(-1) * y.unsqueeze(-2)
                        angular = torch.einsum("...cij,ijk->...ck", outer, getattr(self, name))
                        term = angular * w[start:end].unsqueeze(-1)
                        previous = accumulated[out.key]
                        accumulated[out.key] = term if previous is None else previous + term
            packed = []
            for block in self.blocks:
                value = accumulated[block.key]
                if block.frequency and self.layout == "full":
                    value = torch.cat((value[..., :self.channels, :], value[..., self.channels:, :] @ self.j), dim=-2)
                packed.append(value.flatten(start_dim=-2))
            outputs.append(torch.cat(packed, dim=-1))
        return tuple(outputs)


def vjp(module, values, cotangents):
    # Match the manuscript's streamed mathematical-reference policy: local
    # FP32 arithmetic, FP64 aggregation of shared-weight gradient partials.
    # Candidate arithmetic and all comparison tolerances stay unchanged.
    if isinstance(module, DenseReference) and module.weights[0].dtype == torch.float32 and values[0].shape[0] > 128:
        outputs, input_partials, weight_partials = [], [], []
        parameters = tuple(module.parameters())
        for start in range(0, values[0].shape[0], 128):
            local = tuple(x[start:start+128].detach().requires_grad_() for x in values)
            result = module(local[:2], local[2:])
            gradients = torch.autograd.grad(result, (*local, *parameters),
                                            grad_outputs=tuple(v[start:start+128] for v in cotangents))
            outputs.append(tuple(x.detach() for x in result))
            input_partials.append(gradients[:4])
            weight_partials.append(tuple(g.double() for g in gradients[4:]))
        output = tuple(torch.cat([part[i] for part in outputs], dim=0) for i in range(2))
        inputs_grad = tuple(torch.cat([part[i] for part in input_partials], dim=0) for i in range(4))
        weights_grad = tuple(torch.stack([part[i] for part in weight_partials]).sum(0) for i in range(4))
        return output, (*inputs_grad, *weights_grad)
    output = module(values[:2], values[2:])
    parameters = tuple(module.parameters())
    grads = torch.autograd.grad(output, (*values, *parameters), grad_outputs=cotangents)
    assert len(grads) == 8 and all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
    return output, grads


@pytest.mark.parametrize("tau", [1, -1])
def test_generator(tau, checks):
    for dtype in (torch.float32, torch.float64):
        x = torch.arange(30, dtype=dtype).reshape(5, 6) / 7
        tr = TimeReversal(tau)
        checks.close("square", tr(tr(x)), x, diagnostic=True)
        checks.close("norm", tr(x).norm(), x.norm(), diagnostic=True)
        assert not list(tr.parameters())
    for bad in (0, 2, -2, True, 1.0, None):
        with pytest.raises(ValueError):
            TimeReversal(bad)
        with pytest.raises(ValueError):
            coupled_time_parity(1, bad)
    with pytest.raises(TypeError):
        TimeReversal(tau)(torch.ones(2, dtype=torch.complex64))


@pytest.mark.parametrize("m", [0, 1, 2, 3, 4, 5, 6] if not SMOKE else [2])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_cg_and_generator_commutation(m, layout, checks):
    module = candidate(m, 3, layout, 91)
    reference = DenseReference(module, m, 3, layout, torch.float64)
    for first, second, out, _, _, name in reference.paths:
        cg = getattr(reference, name)
        for a, b, expected in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
            assert coupled_time_parity(a, b) == expected
            checks.close("cg/time", expected*cg, a*b*cg, diagnostic=True)
    x = inputs(module, 17, 92)[0].double()
    for tau in (1, -1):
        for reflection in (False, True):
            tr = TimeReversal(tau)
            lhs = tr(spatial_action(x, m, 3, layout, .37, reflection))
            rhs = spatial_action(tr(x), m, 3, layout, .37, reflection)
            checks.close("generator/space", lhs, rhs, diagnostic=True)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("case", CASES)
def test_forward_equivariance_and_all_vjps(case, seed, checks):
    m, c, edges, layout = case
    module = candidate(m, c, layout, seed)
    values = inputs(module, edges, seed)
    checks.metadata = {"m": m, "channels": c, "edges": edges, "layout": layout, "seed": seed,
                       "active_parameter_leaves": 4, "active_parameter_scalars": sum(p.numel() for p in module.parameters())}
    generator = torch.Generator().manual_seed(seed+109)
    cotangents = tuple(torch.randn(x.shape, generator=generator) for x in values[:2])
    output, gradients = vjp(module, values, cotangents)
    local_reference_gradients = None
    for dtype in (torch.float32, torch.float64):
        reference = DenseReference(module, m, c, layout, dtype)
        reference_values = tuple(x.detach().to(dtype).requires_grad_() for x in values)
        ref_output, ref_gradients = vjp(reference, reference_values, tuple(v.to(dtype) for v in cotangents))
        for i in range(2):
            checks.close(f"forward/{dtype}/{i}", output[i], ref_output[i])
        for i, (actual, expected) in enumerate(zip(gradients, ref_gradients)):
            checks.close(f"vjp/{dtype}/{i}", actual, expected)
        if dtype == torch.float32:
            local_reference_gradients = tuple(g.detach().clone() for g in ref_gradients)
        else:
            for i, (a, b) in enumerate(zip(local_reference_gradients, ref_gradients)):
                checks.close(f"reference32_vs64/vjp/{i}", a, b)
        del reference, reference_values, ref_output, ref_gradients
    with torch.no_grad():
        for angle, reflection, time_flip in ((.37, False, False), (-.41, True, False), (.29, True, True)):
            transformed = tuple(spatial_action(x, m, c, layout, angle, reflection) for x in values)
            expected = tuple(spatial_action(z, m, c, layout, angle, reflection) for z in output)
            if time_flip:
                transformed = (*reverse(transformed[:2]), *reverse(transformed[2:]))
                expected = reverse(expected)
            result = module(transformed[:2], transformed[2:])
            for i in range(2):
                checks.close(f"equivariance/{reflection}/{time_flip}/{i}", result[i], expected[i])
    transformed_values = tuple(x.detach().requires_grad_() for x in (*reverse(values[:2]), *reverse(values[2:])))
    transformed_output, transformed_grads = vjp(module, transformed_values, reverse(cotangents))
    for i in range(2):
        checks.close(f"time/forward/{i}", transformed_output[i], reverse(output)[i])
    for i, (actual, original) in enumerate(zip(transformed_grads, gradients)):
        sign = -1 if i in (1, 3) else 1
        checks.close(f"time/vjp/{i}", actual, sign*original)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("case", SMALL + MEDIUM if not SMOKE else CASES)
def test_continuous_three_step_adamw(case, seed, checks):
    m, c, edges, layout = case
    module = candidate(m, c, layout, seed)
    reference = DenseReference(module, m, c, layout, torch.float32)
    partner = candidate(m, c, layout, seed+1)
    partner.load_state_dict(module.state_dict(), strict=True)
    values = inputs(module, edges, seed)
    partner_values = tuple(x.detach().requires_grad_() for x in (*reverse(values[:2]), *reverse(values[2:])))
    reference_values = tuple(x.detach().clone().requires_grad_() for x in values)
    generator = torch.Generator().manual_seed(seed+919)
    targets = tuple(.2*torch.randn(x.shape, generator=generator) for x in values[:2])
    options = CONTRACT["adamw"].copy()
    options.pop("steps")
    optimizers = [torch.optim.AdamW(model.parameters(), **options) for model in (module, reference, partner)]
    checks.metadata = {"m": m, "channels": c, "edges": edges, "layout": layout, "seed": seed, "continuous_steps": 3,
                       "active_parameter_leaves": 4, "active_parameter_scalars": sum(p.numel() for p in module.parameters())}
    for step in range(3):
        gradients, losses = [], []
        for model, optimizer, data, target in zip((module, reference, partner), optimizers,
                                                 (values, reference_values, partner_values), (targets, targets, reverse(targets))):
            optimizer.zero_grad(set_to_none=True)
            for x in data:
                x.grad = None
            output = model(data[:2], data[2:])
            loss = sum((actual-expected).square().mean() for actual, expected in zip(output, target))
            loss.backward()
            grad = tuple(x.grad for x in (*data, *tuple(model.parameters())))
            assert all(g is not None and bool(torch.isfinite(g).all()) for g in grad)
            gradients.append(tuple(g.detach().clone() for g in grad))
            losses.append(loss.detach())
            optimizer.step()
        for other in (1, 2):
            checks.close(f"adam/{step}/loss/{other}", losses[0], losses[other])
            for i, (actual, expected) in enumerate(zip(gradients[0], gradients[other])):
                sign = -1 if other == 2 and i in (1, 3) else 1
                checks.close(f"adam/{step}/gradient/{other}/{i}", actual, sign*expected)
            for i, (a, b) in enumerate(zip(module.parameters(), (reference, partner)[other-1].parameters())):
                checks.close(f"adam/{step}/parameter/{other}/{i}", a, b)
                first = optimizers[0].state[a]
                second = optimizers[other].state[b]
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    checks.close(f"adam/{step}/{key}/{other}/{i}", first[key], second[key])
            with torch.no_grad():
                updated = module(values[:2], values[2:])
                expected = (reference(reference_values[:2], reference_values[2:]) if other == 1
                            else reverse(partner(partner_values[:2], partner_values[2:])))
                for i in range(2):
                    checks.close(f"adam/{step}/updated_output/{other}/{i}", updated[i], expected[i])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_coupling_negative_controls_and_checkpoint(layout, checks):
    module = candidate(2, 3, layout, 120)
    x = inputs(module, 17, 121)
    for a, b, expected in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        first = (x[0], torch.zeros_like(x[0])) if a == 1 else (torch.zeros_like(x[0]), x[0])
        second = (x[2], torch.zeros_like(x[2])) if b == 1 else (torch.zeros_like(x[2]), x[2])
        output = module(first, second)
        active = output[0 if expected == 1 else 1]
        inactive = output[1 if expected == 1 else 0]
        assert float(active.abs().max()) > 1.e-4
        checks.close("coupling/inactive", inactive, torch.zeros_like(inactive))
        transformed = module(reverse(first), reverse(second))
        checks.close("coupling/sign", transformed[0 if expected == 1 else 1], expected*active)
        assert not torch.allclose(transformed[0 if expected == 1 else 1], -expected*active,
                                  atol=CONTRACT["fp32_atol"], rtol=CONTRACT["fp32_rtol"])
    output = module(x[:2], x[2:])
    transformed = module(reverse(x[:2]), reverse(x[2:]))
    # Injecting a time-odd constant must be rejected by the same numerical gate.
    assert not torch.allclose(transformed[1]+.25, -(output[1]+.25),
                              atol=CONTRACT["fp32_atol"], rtol=CONTRACT["fp32_rtol"])
    state = io.BytesIO()
    torch.save(module.state_dict(), state)
    state.seek(0)
    restored = candidate(2, 3, layout, 999)
    restored.load_state_dict(torch.load(state, weights_only=True), strict=True)
    for a, b in zip(output, restored(x[:2], x[2:])):
        checks.close("checkpoint", a, b, diagnostic=True)
    for edges in (0, 1):
        data = inputs(module, edges, 123)
        result = module(data[:2], data[2:])
        ref = DenseReference(module, 2, 3, layout, torch.float32)
        _, gradients = vjp(module, data, tuple(torch.ones_like(v) for v in result))
        _, expected = vjp(ref, data, tuple(torch.ones_like(v) for v in result))
        for a, b in zip(gradients, expected):
            checks.close("edge-boundary/vjp", a, b)
    with pytest.raises(ValueError):
        TimeParityTensorProduct(lambda: module.products["pp"])
    with pytest.raises(ValueError):
        module((x[0],), x[2:])
    with pytest.raises(TypeError):
        module(tuple(v.to(torch.complex64) for v in x[:2]), x[2:])
