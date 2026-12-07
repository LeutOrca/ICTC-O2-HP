"""Integer real O(2) time grading, independent of spatial reflection parity.

The two sectors are ordered (time even, time odd). Each product returned by
the factory retains its spatial equation, normalization and channel routing.
This adapter adds neither half-integer carriers nor complex kernel support.
"""
from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


def coupled_time_parity(left: int, right: int) -> int:
    """Return the only allowed output time parity for a real bilinear map."""
    if any(type(value) is not int or value not in (-1, 1) for value in (left, right)):
        raise ValueError("time parity must be the integer +1 or -1")
    return left * right


class TimeReversal(nn.Module):
    """Discrete generator Theta x = tau x on a real integer tensor sector."""

    def __init__(self, tau: int):
        super().__init__()
        self.tau = coupled_time_parity(tau, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise TypeError("integer time reversal requires a real floating tensor")
        return self.tau * value

    def extra_repr(self) -> str:
        return f"tau={self.tau:+d}, square=+1"


class TimeParityTensorProduct(nn.Module):
    """Four independent spatial products with tau_out = tau_left * tau_right.

    ``product_factory`` constructs a fresh flat real O(2) product on each call.
    Inputs and output are pairs ``(even, odd)``. For example, use
    ``lambda: ictc_o2_hp.TensorProduct(C, M, parity='full')``. The four spatial
    modules have independent parameters; no weights are tied or frozen. CPU
    shared-weight partials use a balanced reduction, preserving their dtype.
    """

    def __init__(self, product_factory: Callable[[], nn.Module]):
        super().__init__()
        self.products = nn.ModuleDict({key: product_factory() for key in ("pp", "pm", "mp", "mm")})
        modules = list(self.products.values())
        if len({id(module) for module in modules}) != 4:
            raise ValueError("product_factory must construct four independent modules")
        parameters = [p for module in modules for p in module.parameters()]
        if len({id(p) for p in parameters}) != len(parameters):
            raise ValueError("time-sector products must not share parameters")
        if any(not p.is_floating_point() for p in parameters):
            raise TypeError("time-sector products require real floating parameters")

    def forward(
        self,
        left: tuple[torch.Tensor, torch.Tensor],
        right: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(left, (tuple, list)) or not isinstance(right, (tuple, list)):
            raise TypeError("inputs must be (time-even, time-odd) pairs")
        if len(left) != 2 or len(right) != 2:
            raise ValueError("each input must contain both time sectors")
        if any(not isinstance(x, torch.Tensor) or not x.is_floating_point() for x in (*left, *right)):
            raise TypeError("time-sector inputs must be real floating tensors")
        if left[0].shape != left[1].shape or right[0].shape != right[1].shape:
            raise ValueError("the two time sectors of each input must have the same shape")
        values = (*left, *right)
        if any(x.device != values[0].device or x.dtype != values[0].dtype for x in values):
            raise ValueError("all time-sector inputs must have the same device and dtype")
        if left[0].shape != right[0].shape:
            raise ValueError("left and right time-sector inputs must have the same shape")
        if values[0].device.type == "cpu" and values[0].ndim == 2 and values[0].shape[0] > 128:
            from .o2_time_reversal_cpu import balanced_cpu_forward
            return balanced_cpu_forward(self, left, right)
        even = self.products["pp"](left[0], right[0]) + self.products["mm"](left[1], right[1])
        odd = self.products["pm"](left[0], right[1]) + self.products["mp"](left[1], right[0])
        return even, odd


__all__ = ["TimeReversal", "TimeParityTensorProduct", "coupled_time_parity"]
