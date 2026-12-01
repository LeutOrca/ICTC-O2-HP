"""Live FP64 radial coefficients: Triton full VJP and mixed adjoint."""
import torch
import triton
import triton.language as tl

from .radial_polynomial_triton import _values


@triton.jit
def _vjp(T, R, PAIR, G, DR, DT, WIDTH: tl.constexpr, K: tl.constexpr,
         LOWER: tl.constexpr, UPPER: tl.constexpr, COLS: tl.constexpr):
    edge = tl.program_id(0)
    col = tl.arange(0, COLS)
    r = tl.load(R+edge)
    lower = tl.full((), LOWER, tl.float64)
    upper = tl.full((), UPPER, tl.float64)
    scale = tl.full((), K/(UPPER-LOWER), tl.float64)
    active = (r >= lower) & (r <= upper)
    coordinate = tl.where(active, (r-lower)*scale, 0.)
    segment = tl.minimum(tl.floor(coordinate).to(tl.int64), K-1)
    x = 2*coordinate-2*segment-1
    bank = tl.load(PAIR+edge)*K+segment
    index = bank*6*WIDTH+col
    mask = active & (col < WIDTH)
    value = tl.load(T+index+5*WIDTH, mask, 0.)
    slope = tl.full((COLS,), 0., tl.float64)
    for k in tl.static_range(4, -1, -1):
        slope = slope*x+value
        value = value*x+tl.load(T+index+k*WIDTH, mask, 0.)
    g = tl.load(G+edge*WIDTH+col, col < WIDTH, 0.).to(tl.float64)
    tl.store(DR+edge, tl.sum(g*slope, 0)*(2*scale))
    power = tl.full((), 1., tl.float64)
    for k in tl.static_range(6):
        tl.atomic_add(DT+index+k*WIDTH, g*power, mask, sem="relaxed")
        power = power*x


@triton.jit
def _mixed(T, R, PAIR, G, HR, HT, DR, DT, DG, WIDTH: tl.constexpr, K: tl.constexpr,
           LOWER: tl.constexpr, UPPER: tl.constexpr, HAS_R: tl.constexpr,
           HAS_T: tl.constexpr, COLS: tl.constexpr):
    edge = tl.program_id(0)
    col = tl.arange(0, COLS)
    r = tl.load(R+edge)
    lower = tl.full((), LOWER, tl.float64)
    upper = tl.full((), UPPER, tl.float64)
    scale = tl.full((), K/(UPPER-LOWER), tl.float64)
    active = (r >= lower) & (r <= upper)
    coordinate = tl.where(active, (r-lower)*scale, 0.)
    segment = tl.minimum(tl.floor(coordinate).to(tl.int64), K-1)
    x = 2*coordinate-2*segment-1
    bank = tl.load(PAIR+edge)*K+segment
    index = bank*6*WIDTH+col
    mask = active & (col < WIDTH)
    value = tl.load(T+index+5*WIDTH, mask, 0.)
    slope = tl.full((COLS,), 0., tl.float64)
    curve = tl.full((COLS,), 0., tl.float64)
    hv = tl.load(HT+index+5*WIDTH, mask, 0.) if HAS_T else tl.full((COLS,), 0., tl.float64)
    hs = tl.full((COLS,), 0., tl.float64)
    for k in tl.static_range(4, -1, -1):
        curve = curve*x+2*slope
        slope = slope*x+value
        value = value*x+tl.load(T+index+k*WIDTH, mask, 0.)
        hs = hs*x+hv
        hc = tl.load(HT+index+k*WIDTH, mask, 0.) if HAS_T else tl.full((COLS,), 0., tl.float64)
        hv = hv*x+hc
    h = tl.load(HR+edge) if HAS_R else tl.full((), 0., tl.float64)
    g = tl.load(G+edge*WIDTH+col, col < WIDTH, 0.).to(tl.float64)
    tl.store(DR+edge, tl.sum(g*(h*curve*(2*scale)*(2*scale)+hs*(2*scale)), 0))
    tl.store(DG+edge*WIDTH+col, h*slope*(2*scale)+hv, col < WIDTH)
    power = tl.full((), 1., tl.float64)
    for k in tl.static_range(1, 6):
        tl.atomic_add(DT+index+k*WIDTH, h*g*k*power*(2*scale), mask, sem="relaxed")
        power = power*x


class _LiveBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, radius, pair, table, gradient, lower, upper, intervals):
        dr, dt = torch.empty_like(radius), torch.zeros_like(table)
        gradient = gradient.contiguous()
        if radius.numel():
            _vjp[(len(radius),)](table, radius, pair, gradient, dr, dt, table.shape[-1], intervals,
                                 lower, upper, triton.next_power_of_2(table.shape[-1]),
                                 num_warps=8, enable_fp_fusion=False)
        ctx.save_for_backward(radius, pair, table, gradient)
        ctx.bounds = lower, upper, intervals
        ctx.set_materialize_grads(False)
        return dr, dt

    @staticmethod
    def backward(ctx, hr, ht):
        radius, pair, table, gradient = ctx.saved_tensors
        lower, upper, intervals = ctx.bounds
        if torch.is_grad_enabled():
            # Preserve derivatives beyond the training-required mixed adjoint.
            from .radial_polynomial import reference_values
            with torch.enable_grad():
                value = reference_values(radius, pair, table, lower, upper, intervals)
                first = torch.autograd.grad(value, (radius, table), gradient, create_graph=True)
                selected = [(v, h) for v, h in zip(first, (hr, ht)) if h is not None]
                dr, dt, dg = torch.autograd.grad(tuple(v for v, h in selected),
                                                (radius, table, gradient), tuple(h for v, h in selected),
                                                create_graph=True, allow_unused=True)
        else:
            dr, dt, dg = torch.empty_like(radius), torch.zeros_like(table), torch.empty_like(gradient)
            if radius.numel():
                _mixed[(len(radius),)](table, radius, pair, gradient,
                                       radius if hr is None else hr.contiguous(),
                                       table if ht is None else ht.contiguous(), dr, dt, dg,
                                       table.shape[-1], intervals, lower, upper, hr is not None, ht is not None,
                                       triton.next_power_of_2(table.shape[-1]), num_warps=8,
                                       enable_fp_fusion=False)
        return dr, None, dt, dg, None, None, None


class _LiveValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, radius, pair, table, lower, upper, intervals):
        output = table.new_empty((radius.numel(), table.shape[-1]), dtype=torch.float32)
        if radius.numel():
            _values[(triton.cdiv(len(radius), 16), triton.cdiv(table.shape[-1], 64))](
                table, radius, pair, output, len(radius), table.shape[-1], intervals,
                lower, upper, 16, 64, enable_fp_fusion=False)
        ctx.save_for_backward(radius, pair, table)
        ctx.bounds = lower, upper, intervals
        return output

    @staticmethod
    def backward(ctx, gradient):
        radius, pair, table = ctx.saved_tensors
        dr, dt = _LiveBackward.apply(radius, pair, table, gradient, *ctx.bounds)
        return dr, None, dt, None, None, None


def live_values(radius, pair, table, lower, upper, intervals):
    return _LiveValues.apply(radius.contiguous(), pair.contiguous(), table.contiguous(), lower, upper, intervals)
