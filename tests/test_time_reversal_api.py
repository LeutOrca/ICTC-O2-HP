"""Small public CPU API tests; the full cluster campaign is separate."""
from __future__ import annotations

import pytest
import torch

from ictc_o2_hp import TimeParityTensorProduct, TimeReversal, coupled_time_parity


@pytest.mark.parametrize("tau", (1, -1))
def test_time_reversal_involution(tau):
    for dtype in (torch.float32, torch.float64):
        value = torch.arange(12, dtype=dtype).reshape(3, 4) / 7
        theta = TimeReversal(tau)
        torch.testing.assert_close(theta(theta(value)), value, rtol=0, atol=0)
        assert not list(theta.parameters())


@pytest.mark.parametrize("left,right,expected", ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)))
def test_ordered_time_couplings(left, right, expected):
    assert coupled_time_parity(left, right) == expected


@pytest.mark.parametrize("tau", (0, 2, -2, True, 1.0, None))
def test_invalid_time_parity(tau):
    with pytest.raises(ValueError):
        TimeReversal(tau)


@pytest.mark.parametrize("left_batch,right_batch", (
    ((256,), (384,)),
    ((384,), (256,)),
    ((255,), (256,)),
    ((256,), (255,)),
    ((127,), (128,)),
    ((128,), (129,)),
    ((129,), (128,)),
    ((2, 3), (2, 4)),
))
def test_mismatched_batch_shapes_fail_before_spatial_forward(left_batch, right_batch):
    pytest.importorskip("triton")
    from ictc_o2_hp import TensorProduct

    model = TimeParityTensorProduct(lambda: TensorProduct(1, 1, parity="canonical")).float()
    width = model.products["pp"].representation_dimension
    left = tuple(torch.zeros(*left_batch, width) for _ in range(2))
    right = tuple(torch.zeros(*right_batch, width) for _ in range(2))
    calls = {key: 0 for key in model.products}

    def count_calls(key):
        def record(module, arguments):
            calls[key] += 1
        return record

    handles = [product.register_forward_pre_hook(count_calls(key))
               for key, product in model.products.items()]
    try:
        with pytest.raises(ValueError, match="left and right time-sector inputs must have the same shape"):
            model(left, right)
    finally:
        for handle in handles:
            handle.remove()
    assert all(count == 0 for count in calls.values()), calls


@pytest.mark.parametrize("rows", (128, 129))
@pytest.mark.parametrize("parity", ("canonical", "full"))
@pytest.mark.parametrize("transform", ("vjp", "grad"))
def test_func_first_order_across_row_boundary(rows, parity, transform, tmp_path):
    # The packed spatial operator has an optional Triton import, even on CPU.
    # Generator/coupling tests above remain usable with base dependencies only.
    pytest.importorskip("triton")
    from ictc_o2_hp import TensorProduct

    torch.manual_seed(20261206)
    model = TimeParityTensorProduct(lambda: TensorProduct(3, 1, parity=parity)).float()
    parameters = dict(model.named_parameters())
    assert len(parameters) == 4 and all(p.requires_grad for p in parameters.values())
    width = model.products["pp"].representation_dimension
    generator = torch.Generator(device="cpu").manual_seed(20261206 + rows)
    values = tuple((0.3 * torch.randn(rows, width, generator=generator)).requires_grad_() for _ in range(4))
    cotangents = tuple(torch.randn(rows, width, generator=generator) for _ in range(2))
    expected_output = model(values[:2], values[2:])
    expected = torch.autograd.grad(expected_output, (*parameters.values(), *values), grad_outputs=cotangents)

    def evaluate(params, a, b, c, d):
        return torch.func.functional_call(model, params, ((a, b), (c, d)))

    if transform == "vjp":
        output, pullback = torch.func.vjp(evaluate, parameters, *values)
        for actual, reference in zip(output, expected_output):
            torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)
        parameter_grads, *input_grads = pullback(cotangents)
    else:
        def loss(params, a, b, c, d):
            result = evaluate(params, a, b, c, d)
            return sum((value * cotangent).sum() for value, cotangent in zip(result, cotangents))

        parameter_grads, *input_grads = torch.func.grad(loss, argnums=(0, 1, 2, 3, 4))(parameters, *values)

    actual = (*parameter_grads.values(), *input_grads)
    assert len(actual) == len(expected) == 8
    for gradient, reference in zip(actual, expected):
        assert gradient is not None and bool(torch.isfinite(gradient).all())
        torch.testing.assert_close(gradient, reference, rtol=1e-4, atol=1e-5)
    torch.save({
        "rows": rows, "parity": parity, "transform": transform,
        "parameter_names": list(parameters),
        "actual_gradients": tuple(g.detach() for g in actual),
        "reference_gradients": tuple(g.detach() for g in expected),
        "inputs": tuple(x.detach() for x in values),
        "cotangents": cotangents,
    }, tmp_path / "complete-vjp.pt")
