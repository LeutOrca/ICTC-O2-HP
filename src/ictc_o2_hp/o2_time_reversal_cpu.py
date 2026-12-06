"""Balanced CPU shared-weight VJP accumulation without changing precision."""
from __future__ import annotations

import torch
from torch.func import functional_call


CPU_ROW_BLOCK = 128


class _WeightCopies(torch.autograd.Function):
    @staticmethod
    def forward(weight, count):
        # Separate graph edges let backward receive every block's partial
        # before accumulating it into the original, still-active parameter.
        return tuple(weight.view_as(weight) for _ in range(count))

    @staticmethod
    def setup_context(ctx, inputs, output):
        # The identity needs no saved tensors for its backward.
        pass

    @staticmethod
    def backward(ctx, *partials):
        values = [part for part in partials if part is not None]
        if not values:
            return None, None
        # Every add preserves the incoming dtype. This is FP32 when the
        # candidate is FP32; no double accumulator or parameter freezing.
        while len(values) > 1:
            values = [values[i] + values[i+1] if i+1 < len(values) else values[i]
                      for i in range(0, len(values), 2)]
        return values[0], None


def balanced_cpu_forward(module, left, right):
    """Run independent row blocks and combine shared-weight partials by tree."""
    rows = left[0].shape[0]
    count = (rows + CPU_ROW_BLOCK - 1) // CPU_ROW_BLOCK
    copies = {name: _WeightCopies.apply(parameter, count)
              for name, parameter in module.named_parameters()}
    first = [x.split(CPU_ROW_BLOCK, dim=0) for x in left]
    second = [x.split(CPU_ROW_BLOCK, dim=0) for x in right]
    pieces = []
    for index in range(count):
        parameters = {name: weights[index] for name, weights in copies.items()}
        inputs = (tuple(parts[index] for parts in first),
                  tuple(parts[index] for parts in second))
        pieces.append(functional_call(module, parameters, inputs))
    return tuple(torch.cat([piece[i] for piece in pieces], dim=0) for i in range(2))
