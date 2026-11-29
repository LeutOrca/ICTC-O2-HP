"""Deferred compute-node checks; these are not whole-network qualification."""
import os
import unittest

if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("Run numerical RBF checks only in an authorized scheduler allocation")

os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'] = '0'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch
from ictc_o2_hp import GaussianRBFTable, install_v3_rbf_table


class GaussianSmearing(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.num_output = 64
        offset = torch.linspace(0, 6, self.num_output, device=device, dtype=torch.float32)
        self.coeff = -0.5 / (2.0 * (offset[1] - offset[0])).item() ** 2
        self.register_buffer("offset", offset)

    def forward(self, dist):
        delta = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * torch.pow(delta, 2))


def local_check(test, candidate, reference):
    test.assertEqual(candidate.dtype, torch.float32)
    test.assertEqual(candidate.shape, reference.shape)
    test.assertTrue(bool(torch.isfinite(candidate).all()))
    scale = torch.maximum(candidate.abs().max(), reference.abs().max()).clamp_min(1e-7)
    error = (candidate - reference).abs().max() / scale
    test.assertLessEqual(float(error), 1e-5)


class RBFTableChecks(unittest.TestCase):
    device = 'cpu'
    backend = 'torch'

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '2')))
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        if cls.device == 'cuda':
            if torch.cuda.device_count() != 1 or 'A100' not in torch.cuda.get_device_name(0):
                raise RuntimeError('The registered GPU target is one A100')

    def modules(self):
        native = GaussianSmearing(self.device)
        return native, GaussianRBFTable(native, lower=0.05, upper=6, backend=self.backend)

    def distances(self):
        knots = torch.arange(1025, dtype=torch.float32, device=self.device) * (5.95 / 1024) + 0.05
        positive = torch.full_like(knots, float('inf'))
        negative = torch.full_like(knots, -float('inf'))
        return torch.cat((torch.linspace(0, 6.2, 4099, device=self.device), knots,
                          torch.nextafter(knots, positive), torch.nextafter(knots, negative),
                          torch.tensor([0.05, 0.5, 6.0], device=self.device)))

    def test_values_and_distance_derivatives(self):
        native, table = self.modules()
        values = []
        for module in (native, table):
            r = self.distances().requires_grad_()
            y = module(r)
            first_columns, second_columns = [], []
            # Compare every basis derivative, rather than a channel sum that
            # could hide equal-and-opposite errors between Gaussians.
            for column in range(y.shape[1]):
                d1 = torch.autograd.grad(y[:, column].sum(), r,
                                         create_graph=True, retain_graph=True)[0]
                d2 = torch.autograd.grad(d1.sum(), r, retain_graph=True)[0]
                first_columns.append(d1.detach())
                second_columns.append(d2)
            values.append((y.detach(), torch.stack(first_columns, dim=1),
                           torch.stack(second_columns, dim=1)))
        for candidate, reference in zip(values[1], values[0]):
            local_check(self, candidate, reference)

    def test_noncontiguous_cotangent_and_double_backward(self):
        native, table = self.modules()
        values = []
        torch.manual_seed(20261129)
        r0 = torch.linspace(0.01, 6.2, 71, device=self.device)
        g0 = torch.randn(64, 71, device=self.device).T
        direction = torch.randn_like(r0)
        for module in (native, table):
            r = r0.clone().requires_grad_()
            g = g0.detach().requires_grad_()
            first = torch.autograd.grad(module(r), r, g, create_graph=True)[0]
            mixed = torch.autograd.grad((first * direction).sum(), (r, g))
            values.append((first,) + mixed)
        for candidate, reference in zip(values[1], values[0]):
            local_check(self, candidate, reference)

    def test_original_parameters_receive_force_loss_gradients(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.cutoff = 6.0
                self.distance_expansion = GaussianSmearing(device)
                self.net = torch.nn.Sequential(torch.nn.Linear(64, 16), torch.nn.SiLU(),
                                               torch.nn.Linear(16, 1)).to(device)

            def forward(self, xyz):
                r = xyz.norm(dim=-1)
                return self.net(self.distance_expansion(r)).double().sum()

        torch.manual_seed(20261129)
        model = Model(self.device)
        original_ids = {n: id(p) for n, p in model.named_parameters()}
        state_keys = set(model.state_dict())
        xyz0 = torch.randn(19, 3, device=self.device) * 0.5 + 0.2
        target = torch.randn_like(xyz0) * 0.01
        outputs = []
        for mode in ('online', 'table'):
            if mode == 'table':
                install_v3_rbf_table(model, backend=self.backend)
            xyz = xyz0.clone().requires_grad_()
            energy = model(xyz)
            forces = -torch.autograd.grad(energy, xyz, create_graph=True)[0]
            # A small graph check, not the registered V3 true-loss gate.
            loss = (forces - target).square().mean()
            grads = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
            outputs.append((energy.float(), forces, grads))
        self.assertEqual(original_ids, {n: id(p) for n, p in model.named_parameters()})
        self.assertEqual(state_keys, set(model.state_dict()))
        for index in (0, 1):
            local_check(self, outputs[1][index], outputs[0][index])
        for candidate, reference in zip(outputs[1][2], outputs[0][2]):
            self.assertEqual(candidate is None, reference is None)
            if reference is not None:
                local_check(self, candidate, reference)

    def test_cache_reload_and_checkpoint_keys(self):
        native, table = self.modules()
        r = torch.tensor([0.03, 0.2, 0.5, 6.1], device=self.device)
        table(r)
        self.assertEqual(set(table.state_dict()), set(native.state_dict()))
        self.assertEqual(list(table.parameters()), [])
        builds = table.build_count
        table(r)
        self.assertEqual(table.build_count, builds)
        state = {k: v.clone() for k, v in table.state_dict().items()}
        state['offset'].add_(0.001)
        table.load_state_dict(state, strict=True)
        table(r)
        self.assertEqual(table.build_count, builds + 1)
        table.to(dtype=torch.float32)
        self.assertIsNone(table._table)

    def test_inference_cache_then_training(self):
        native, table = self.modules()
        with torch.inference_mode():
            table(torch.tensor([0.1, 0.5, 2.0], device=self.device))
        self.assertFalse(torch.is_inference(table._table))
        r = torch.tensor([0.1, 0.5, 2.0], device=self.device, requires_grad=True)
        first = torch.autograd.grad(table(r).sum(), r, create_graph=True)[0]
        self.assertTrue(bool(torch.isfinite(torch.autograd.grad(first.sum(), r)[0]).all()))

    def test_empty_and_tail_shapes(self):
        native, table = self.modules()
        empty = torch.empty(0, device=self.device, requires_grad=True)
        output = table(empty)
        self.assertEqual(output.shape, (0, 64))
        self.assertEqual(torch.autograd.grad(output.sum(), empty)[0].shape, (0,))
        for n in (1, 3, 33, 65):
            r = torch.linspace(0, 6.2, n * 2, device=self.device)[::2]
            local_check(self, table(r), native(r))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA qualification requires its own authorized allocation')
class CUDARBFTableChecks(RBFTableChecks):
    device = 'cuda'
    backend = 'triton'


if __name__ == '__main__':
    unittest.main()
