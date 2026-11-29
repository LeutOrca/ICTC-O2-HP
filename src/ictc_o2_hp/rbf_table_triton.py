"""FP32 table queries and recursive adjoints. No exp on in-range rows."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gaussian(r, center, coeff, ORDER: tl.constexpr):
    delta = r - center
    previous = libdevice.exp(coeff * (delta * delta))
    if ORDER == 0:
        return previous
    current = (2.0 * coeff) * delta * previous
    for n in tl.static_range(1, ORDER):
        following = (2.0 * coeff) * delta * current + (2.0 * coeff * n) * previous
        previous, current = current, following
    return current


@triton.jit
def _polynomial(TABLE, cell, columns, mask, t, CHANNELS: tl.constexpr,
                INV_STEP: tl.constexpr, ORDER: tl.constexpr, BLOCK: tl.constexpr):
    result = tl.full((BLOCK,), 0.0, tl.float32)
    for power in tl.static_range(5, ORDER - 1, -1):
        factor = 1
        for n in tl.static_range(power - ORDER + 1, power + 1):
            factor *= n
        coefficient = tl.load(TABLE + (cell * CHANNELS + columns) * 6 + power, mask, 0)
        result = result * t + coefficient * factor
    for n in tl.static_range(ORDER):
        result *= INV_STEP
    return result


@triton.jit
def _query(DIST, TABLE, OFFSET, COTANGENT, OUT, CHANNELS: tl.constexpr,
           INTERVALS: tl.constexpr, COEFF: tl.constexpr, LOWER: tl.constexpr,
           UPPER: tl.constexpr, STEP: tl.constexpr, INV_STEP: tl.constexpr,
           ORDER: tl.constexpr, REDUCE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < CHANNELS
    r = tl.load(DIST + row)
    # r is a scalar for this program. An outside edge does not switch other
    # programs/batches to online evaluation, and in-range rows do not run exp.
    if (r >= LOWER) & (r <= UPPER):
        cell = tl.minimum(tl.maximum(tl.floor((r - LOWER) * INV_STEP).to(tl.int64), 0), INTERVALS - 1)
        t = (r - (LOWER + cell * STEP)) * INV_STEP
        value = _polynomial(TABLE, cell, columns, valid, t, CHANNELS, INV_STEP, ORDER, BLOCK)
    else:
        center = tl.load(OFFSET + columns, valid, 0)
        value = _gaussian(r, center, COEFF, ORDER)
    if REDUCE:
        cotangent = tl.load(COTANGENT + row * CHANNELS + columns, valid, 0)
        result = tl.sum(tl.where(valid, value * cotangent, 0.0), 0)
        tl.store(OUT + row, result)
    else:
        tl.store(OUT + row * CHANNELS + columns, value, valid)


def _launch(dist, table, offset, coeff, lower, upper, step, order, cotangent=None):
    channels = offset.numel()
    reduce = cotangent is not None
    result = torch.empty(dist.shape if reduce else (dist.numel(), channels), device=dist.device, dtype=torch.float32)
    if dist.numel():
        source = cotangent.contiguous() if reduce else dist
        _query[(dist.numel(),)](
            dist, table, offset, source, result, channels, table.shape[0], coeff,
            lower, upper, step, 1.0 / step, order, reduce, triton.next_power_of_2(channels),
            num_warps=4, enable_fp_fusion=False,
        )
    return result


def evaluate(dist, table, offset, coeff, lower, upper, step, order):
    return _launch(dist, table, offset, coeff, lower, upper, step, order)


def contract(dist, cotangent, table, offset, coeff, lower, upper, step, order):
    return _launch(dist, table, offset, coeff, lower, upper, step, order, cotangent)
