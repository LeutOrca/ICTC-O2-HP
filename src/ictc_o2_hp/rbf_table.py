"""FP32 Gaussian RBF tabulation with differentiable distance queries.

Only the fixed Gaussian basis is tabulated. Radial MLPs, element embeddings
and their trainable parameters remain in the original model and graph.
"""
from __future__ import annotations

import math

import torch


def _exponential_remainder3(x):
    """exp(x) - 1 - x - x**2/2 without subtracting nearly equal values."""
    tail = torch.full_like(x, 1.0 / math.factorial(16))
    for order in range(15, 2, -1):
        tail = tail * x + 1.0 / math.factorial(order)
    small = x.pow(3) * tail
    large = torch.expm1(x) - x - 0.5 * x.square()
    return torch.where(x.abs() <= 0.5, small, large)


def _coefficients(offset, coeff, lower, step, intervals):
    """Normalized quintic Hermite coefficients for exp(a*(r-mu)**2).

    Derive endpoint residuals analytically from exp(u*t+v*t*t). Directly
    subtracting FP32 endpoint samples would amplify cancellation in d2/dr2.
    All tensor arithmetic here has the original FP32 dtype.
    """
    left = torch.arange(intervals, dtype=torch.float32, device=offset.device)
    delta = (left * step + lower)[:, None] - offset[None, :]
    base = torch.exp(coeff * delta.pow(2))
    u = (2.0 * coeff * step) * delta
    v = coeff * step * step
    s = u + v
    r3 = _exponential_remainder3(s)
    r2 = 0.5 * s.square() + r3
    z = u + 2.0 * v
    # Residual value, first derivative and second derivative at t=1 after
    # subtracting the quadratic Taylor polynomial at t=0.
    d = u * v + 0.5 * v * v + r3
    dv = 3.0 * u * v + 2.0 * v * v + z * r2
    ddv = 4.0 * u * v + 4.0 * v * v + (z.square() + 2.0 * v) * (s + r2)
    return torch.stack((base, base * u, base * (v + 0.5 * u.square()),
                        base * (10.0 * d - 4.0 * dv + 0.5 * ddv),
                        base * (-15.0 * d + 7.0 * dv - ddv),
                        base * (6.0 * d - 3.0 * dv + 0.5 * ddv)), dim=-1).contiguous()


def _online(dist, offset, coeff):
    delta = dist.reshape(-1, 1) - offset.reshape(1, -1)
    return torch.exp(coeff * torch.pow(delta, 2))


def _torch_query(dist, table, offset, coeff, lower, upper, step):
    """Differentiable FP32 reference for CPU and explicit torch-backend checks."""
    inside = (dist >= lower) & (dist <= upper)
    # Keep unused polynomial operands finite for very large outside values.
    safe = torch.where(inside, dist, torch.full_like(dist, lower))
    index = torch.floor((safe - lower) / step).long().clamp(0, table.shape[0] - 1)
    t = ((safe - (lower + index.to(safe.dtype) * step)) / step)[:, None]
    c = table[index]
    value = c[..., 5]
    for power in range(4, -1, -1):
        value = value * t + c[..., power]
    return torch.where(inside[:, None], value, _online(dist, offset, coeff))


class _Evaluate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dist, table, offset, coeff, lower, upper, step, order):
        from .rbf_table_triton import evaluate
        ctx.save_for_backward(dist, table, offset)
        ctx._rbf_meta = coeff, lower, upper, step, order
        return evaluate(dist, table, offset, coeff, lower, upper, step, order)

    @staticmethod
    def backward(ctx, grad_output):
        dist, table, offset = ctx.saved_tensors
        coeff, lower, upper, step, order = ctx._rbf_meta
        gradient = _Contract.apply(dist, grad_output, table, offset,
                                   coeff, lower, upper, step, order + 1)
        return gradient, None, None, None, None, None, None, None


class _Contract(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dist, cotangent, table, offset, coeff, lower, upper, step, order):
        from .rbf_table_triton import contract
        # cotangent is an input, rather than a detached intermediate: its
        # derivative carries force-loss gradients back into the original MLP.
        ctx.save_for_backward(dist, cotangent, table, offset)
        ctx._rbf_meta = coeff, lower, upper, step, order
        return contract(dist, cotangent, table, offset, coeff, lower, upper, step, order)

    @staticmethod
    def backward(ctx, direction):
        dist, cotangent, table, offset = ctx.saved_tensors
        coeff, lower, upper, step, order = ctx._rbf_meta
        grad_dist = _Contract.apply(dist, cotangent * direction[:, None], table, offset,
                                    coeff, lower, upper, step, order + 1)
        grad_cotangent = direction[:, None] * _Evaluate.apply(
            dist, table, offset, coeff, lower, upper, step, order)
        return grad_dist, grad_cotangent, None, None, None, None, None, None, None


class GaussianRBFTable(torch.nn.Module):
    """Replace a fixed GaussianSmearing module, retaining its checkpoint keys.

    The default 1024 intervals are an UNQUALIFIED candidate grid. Installed
    tables must pass the caller's unchanged full-output/derivative gates.
    CUDA FP32 uses Triton; CPU FP32 uses a differentiable torch reference.
    Other dtypes or differentiable offsets retain the online Gaussian formula.
    """
    def __init__(self, gaussian, *, lower=0.05, upper=6.0, intervals=1024, backend="auto"):
        super().__init__()
        if type(gaussian).__name__ != "GaussianSmearing":
            raise TypeError("Expected the original GaussianSmearing module, not a radial MLP")
        if tuple(gaussian.parameters()):
            raise ValueError("Trainable radial modules must remain outside the fixed RBF table")
        if set(gaussian.state_dict()) != {"offset"}:
            raise ValueError("Expected the original GaussianSmearing offset-only state")
        if gaussian.offset.ndim != 1 or gaussian.offset.numel() != gaussian.num_output:
            raise ValueError("Gaussian offsets must be a vector with num_output elements")
        if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower < upper):
            raise ValueError("Require finite 0 < lower < upper")
        if isinstance(intervals, bool) or int(intervals) != intervals or intervals < 1:
            raise ValueError("intervals must be a positive integer")
        if not isinstance(gaussian.coeff, (int, float)):
            raise TypeError("The Gaussian coefficient must be the original fixed scalar")
        if not (math.isfinite(float(gaussian.coeff)) and gaussian.coeff < 0):
            raise ValueError("Expected a finite negative Gaussian coefficient")
        if backend not in ("auto", "torch", "triton"):
            raise ValueError("backend must be auto, torch or triton")
        self.register_buffer("offset", gaussian.offset)
        self.coeff = gaussian.coeff
        self.num_output = gaussian.num_output
        self.lower, self.upper = float(lower), float(upper)
        self.intervals, self.backend = int(intervals), backend
        self.enabled = True
        self._table = None
        self._cache_key = None
        self.build_count = 0
        self.train(gaussian.training)

    @property
    def step(self):
        return (self.upper - self.lower) / self.intervals

    def invalidate(self):
        self._table = None
        self._cache_key = None

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self.invalidate()
        return result

    def online(self, dist):
        return _online(dist, self.offset, self.coeff)

    def _get_table(self):
        key = (id(self.offset), self.offset.data_ptr(), self.offset._version,
               self.offset.device, self.offset.dtype, self.offset.numel(),
               float(self.coeff), self.lower, self.upper, self.intervals)
        if self._cache_key != key:
            # A table first built during inference must remain usable by a
            # later force-loss graph that saves these constant coefficients.
            with torch.inference_mode(False), torch.no_grad():
                table = _coefficients(self.offset, self.coeff, self.lower, self.step, self.intervals)
                if not bool(torch.isfinite(table).all()):
                    raise RuntimeError("RBF table coefficients are nonfinite; grid is not usable")
            self._table, self._cache_key = table, key
            self.build_count += 1
        return self._table

    def forward(self, dist):
        if (not self.enabled or dist.dtype != torch.float32 or self.offset.dtype != torch.float32
                or self.offset.requires_grad or torch.is_inference(self.offset)):
            return self.online(dist)
        if dist.device != self.offset.device:
            raise ValueError("Distances and original RBF offsets must share a device")
        table = self._get_table()
        flat = dist.reshape(-1).contiguous()
        if self.backend == "torch" or (self.backend == "auto" and not flat.is_cuda):
            return _torch_query(flat, table, self.offset, self.coeff, self.lower, self.upper, self.step)
        if not flat.is_cuda:
            raise ValueError("The Triton backend requires CUDA distances")
        return _Evaluate.apply(flat, table, self.offset.contiguous(), self.coeff,
                               self.lower, self.upper, self.step, 0)

    def table_info(self):
        return dict(lower=self.lower, upper=self.upper, intervals=self.intervals,
                    step=self.step, interpolation="normalized quintic Hermite",
                    backend=self.backend, enabled=self.enabled, builds=self.build_count,
                    table_bytes=0 if self._table is None else self._table.numel() * self._table.element_size(),
                    qualification="UNTESTED; original numerical and mixed-derivative gates required")


def install_v3_rbf_table(model, *, lower=0.05, intervals=1024, backend="auto"):
    """Change only V3 distance_expansion; preserve every original Parameter."""
    if not hasattr(model, "distance_expansion") or not hasattr(model, "cutoff"):
        raise TypeError("Expected a V3 model exposing distance_expansion and cutoff")
    if isinstance(model.distance_expansion, GaussianRBFTable):
        raise ValueError("An RBF table is already installed")
    replacement = GaussianRBFTable(model.distance_expansion, lower=lower, upper=float(model.cutoff),
                                   intervals=intervals, backend=backend)
    model.distance_expansion = replacement
    return replacement
