"""FP64 polynomial evaluation with FP32 message outputs and FP64 radius VJP."""
import torch
import triton
import triton.language as tl


@triton.jit
def _values(T, R, PAIR, OUT, E: tl.constexpr, WIDTH: tl.constexpr,
            K: tl.constexpr, LOWER: tl.constexpr, UPPER: tl.constexpr,
            ROWS: tl.constexpr, COLS: tl.constexpr):
    edge = tl.program_id(0)*ROWS+tl.arange(0, ROWS)
    channel = tl.program_id(1)*COLS+tl.arange(0, COLS)
    radius = tl.load(R+edge, edge < E, 0.)
    lower = tl.full((), LOWER, tl.float64)
    upper = tl.full((), UPPER, tl.float64)
    scale = tl.full((), K/(UPPER-LOWER), tl.float64)
    valid = (edge < E) & (radius >= lower) & (radius <= upper)
    coordinate = tl.where(valid, (radius-lower)*scale, 0.)
    segment = tl.minimum(tl.floor(coordinate).to(tl.int64), K-1)
    x = (2*(coordinate-segment)-1)[:, None]
    pair = tl.load(PAIR+edge, edge < E, 0)
    base = ((pair*K+segment)*6*WIDTH)[:, None]+channel[None, :]
    mask = valid[:, None] & (channel[None, :] < WIDTH)
    value = tl.load(T+base+5*WIDTH, mask, 0.)
    for power in tl.static_range(4, -1, -1):
        value = value*x+tl.load(T+base+power*WIDTH, mask, 0.)
    tl.store(OUT+edge[:, None]*WIDTH+channel[None, :], value,
             (edge[:, None] < E) & (channel[None, :] < WIDTH))


@triton.jit
def _radius_vjp(T, R, PAIR, G, DR, E: tl.constexpr, WIDTH: tl.constexpr,
                K: tl.constexpr, LOWER: tl.constexpr, UPPER: tl.constexpr, COLS: tl.constexpr):
    edge = tl.program_id(0)
    channel = tl.arange(0, COLS)
    radius = tl.load(R+edge)
    lower = tl.full((), LOWER, tl.float64)
    upper = tl.full((), UPPER, tl.float64)
    scale = tl.full((), K/(UPPER-LOWER), tl.float64)
    active = (radius >= lower) & (radius <= upper)
    coordinate = tl.where(active, (radius-lower)*scale, 0.)
    segment = tl.minimum(tl.floor(coordinate).to(tl.int64), K-1)
    x = 2*(coordinate-segment)-1
    pair = tl.load(PAIR+edge)
    base = (pair*K+segment)*6*WIDTH+channel
    mask = active & (channel < WIDTH)
    value = tl.load(T+base+5*WIDTH, mask, 0.)
    slope = tl.full((COLS,), 0., tl.float64)
    for power in tl.static_range(4, -1, -1):
        slope = slope*x+value
        value = value*x+tl.load(T+base+power*WIDTH, mask, 0.)
    g = tl.load(G+edge*WIDTH+channel, channel < WIDTH, 0.).to(tl.float64)
    gradient = tl.sum(slope*g, 0)*(2*scale)
    tl.store(DR+edge, gradient)


class _FrozenValues(torch.autograd.Function):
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
        lower, upper, intervals = ctx.bounds
        if torch.is_grad_enabled():
            from .radial_polynomial import reference_values
            value = reference_values(radius, pair, table, lower, upper, intervals)
            dr, = torch.autograd.grad(value, radius, gradient, create_graph=True)
        else:
            dr = torch.empty_like(radius)
            if radius.numel():
                _radius_vjp[(len(radius),)](table, radius, pair, gradient.contiguous(), dr,
                                           len(radius), table.shape[-1], intervals, lower, upper,
                                           triton.next_power_of_2(table.shape[-1]), num_warps=8,
                                           enable_fp_fusion=False)
        return dr, None, None, None, None, None


def frozen_values(radius, pair, table, lower, upper, intervals):
    return _FrozenValues.apply(radius.contiguous(), pair.contiguous(), table, lower, upper, intervals)
