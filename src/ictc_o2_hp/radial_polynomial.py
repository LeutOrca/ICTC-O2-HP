"""Quintic complete-network interpolation with FP64 coefficients/intermediates."""
import torch


def fit_network(evaluate, *, lower, upper, intervals, device):
    """Match each endpoint's value, slope and curvature in local [-1, 1]."""
    radius = torch.linspace(lower, upper, intervals + 1, dtype=torch.float64, device=device)
    value, slope = torch.func.jvp(evaluate, (radius,), (torch.ones_like(radius),))

    def first(r):
        return torch.func.jvp(evaluate, (r,), (torch.ones_like(r),))[1]

    _, curve = torch.func.jvp(first, (radius,), (torch.ones_like(radius),))
    half_step = (upper-lower)/(2*intervals)
    slope, curve = slope*half_step, curve*half_step**2
    equations = radius.new_tensor([
        [1, -1, 1, -1, 1, -1], [1, 1, 1, 1, 1, 1],
        [0, 1, -2, 3, -4, 5], [0, 1, 2, 3, 4, 5],
        [0, 0, 2, -6, 12, -20], [0, 0, 2, 6, 12, 20],
    ])
    samples = torch.stack((value[:-1], value[1:], slope[:-1], slope[1:], curve[:-1], curve[1:]), 1)
    return (torch.linalg.inv(equations) @ samples).contiguous()


def reference_values(radius, pair, table, lower, upper, intervals):
    coordinate = (radius-lower)*(intervals/(upper-lower))
    segment = coordinate.detach().floor().long().clamp(0, intervals-1)
    x = (2*(coordinate-segment)-1)[:, None]
    coefficients = table.index_select(0, pair*intervals+segment)
    result = coefficients[:, 5]
    for power in range(4, -1, -1):
        result = result*x + coefficients[:, power]
    return torch.where(((radius >= lower) & (radius <= upper))[:, None], result, 0.).float()


def frozen_values(radius, pair, table, lower, upper, intervals):
    if table.requires_grad:
        raise ValueError("Frozen radial values cannot consume live coefficients")
    if radius.is_cuda:
        from .radial_polynomial_triton import frozen_values as cuda_values
        return cuda_values(radius, pair, table, lower, upper, intervals)
    return reference_values(radius, pair, table, lower, upper, intervals)
