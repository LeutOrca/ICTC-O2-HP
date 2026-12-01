"""FP64 half-bond geometry and frozen-force adjoints in Triton."""
import torch
import triton
import triton.language as tl


@triton.jit
def _bonds(P, CELL, ENDS, SHIFT, BATCH, V, R, U: tl.constexpr, BLOCK: tl.constexpr):
    u = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = u < U
    left, right = tl.load(ENDS + u, active, 0), tl.load(ENDS + U + u, active, 0)
    batch = tl.load(BATCH + u, active, 0)
    x = tl.load(P + left*3, active, 0.) - tl.load(P + right*3, active, 0.)
    y = tl.load(P + left*3+1, active, 0.) - tl.load(P + right*3+1, active, 0.)
    z = tl.load(P + left*3+2, active, 0.) - tl.load(P + right*3+2, active, 0.)
    for row in tl.static_range(3):
        shift = tl.load(SHIFT + u*3+row, active, 0).to(tl.float64)
        x += shift * tl.load(CELL + batch*9+row*3, active, 0.)
        y += shift * tl.load(CELL + batch*9+row*3+1, active, 0.)
        z += shift * tl.load(CELL + batch*9+row*3+2, active, 0.)
    tl.store(V + u*3, x, active)
    tl.store(V + u*3+1, y, active)
    tl.store(V + u*3+2, z, active)
    tl.store(R + u, tl.sqrt(x*x + y*y + z*z), active)


@triton.jit
def _expand(V, R, IDS, SIGNS, OUT_V, OUT_R, E: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = e < E
    bond, sign = tl.load(IDS+e, active, 0), tl.load(SIGNS+e, active, 0.)
    tl.store(OUT_R+e, tl.load(R+bond, active, 0.), active)
    for axis in tl.static_range(3):
        tl.store(OUT_V+e*3+axis, sign*tl.load(V+bond*3+axis, active, 0.), active)


@triton.jit
def _collect(V, R, IDS, SIGNS, GV, GR, DV, E: tl.constexpr,
             HAVE_V: tl.constexpr, HAVE_R: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = e < E
    bond, sign = tl.load(IDS+e, active, 0), tl.load(SIGNS+e, active, 0.)
    for axis in tl.static_range(3):
        gradient = tl.full((BLOCK,), 0., tl.float64)
        if HAVE_V:
            gradient += sign*tl.load(GV+e*3+axis, active, 0.)
        if HAVE_R:
            gradient += (tl.load(GR+e, active, 0.) * tl.load(V+bond*3+axis, active, 0.)
                         / tl.load(R+bond, active, 1.))
        tl.atomic_add(DV+bond*3+axis, gradient, active)


@triton.jit
def _scatter(DV, ENDS, SHIFT, BATCH, DP, DC, U: tl.constexpr,
             NEED_P: tl.constexpr, NEED_C: tl.constexpr, BLOCK: tl.constexpr):
    u = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = u < U
    left, right = tl.load(ENDS+u, active, 0), tl.load(ENDS+U+u, active, 0)
    batch = tl.load(BATCH+u, active, 0)
    for axis in tl.static_range(3):
        gradient = tl.load(DV+u*3+axis, active, 0.)
        if NEED_P:
            tl.atomic_add(DP+left*3+axis, gradient, active)
            tl.atomic_add(DP+right*3+axis, -gradient, active)
        if NEED_C:
            for row in tl.static_range(3):
                shift = tl.load(SHIFT+u*3+row, active, 0).to(tl.float64)
                tl.atomic_add(DC+batch*9+row*3+axis, shift*gradient, active)


class _Geometry(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, cell, graph):
        bonds, edges = graph.bond_edges.shape[1], graph.gather.numel()
        vectors = positions.new_empty((bonds, 3))
        radii = positions.new_empty(bonds)
        directed_vectors = positions.new_empty((edges, 3))
        directed_radii = positions.new_empty(edges)
        if bonds:
            _bonds[(triton.cdiv(bonds, 128),)](positions, cell, graph.bond_edges, graph.bond_shifts,
                                             graph.bond_batch, vectors, radii, bonds, 128,
                                             enable_fp_fusion=False)
            _expand[(triton.cdiv(edges, 128),)](vectors, radii, graph.gather, graph.signs,
                                              directed_vectors, directed_radii, edges, 128)
        ctx.save_for_backward(positions, cell, vectors, radii)
        ctx.graph = graph
        ctx.set_materialize_grads(False)
        return directed_radii, directed_vectors

    @staticmethod
    def backward(ctx, grad_radii, grad_vectors):
        positions, cell, vectors, radii = ctx.saved_tensors
        graph = ctx.graph
        need_p, need_c = ctx.needs_input_grad[:2]
        if torch.is_grad_enabled():
            # Higher derivatives retain the live geometry expression. The
            # frozen first adjoint below does not build this autograd graph.
            inputs = tuple(value for value, need in ((positions, need_p), (cell, need_c)) if need)
            outputs = graph._torch_geometry(positions, cell)
            selected = [(value, grad) for value, grad in zip(outputs, (grad_radii, grad_vectors))
                        if grad is not None]
            gradients = torch.autograd.grad(tuple(value for value, _ in selected), inputs,
                                            tuple(grad for _, grad in selected), create_graph=True,
                                            allow_unused=True)
            gradients = iter(gradients)
            return next(gradients) if need_p else None, next(gradients) if need_c else None, None
        dp = torch.zeros_like(positions) if need_p else positions.new_empty(0)
        dc = torch.zeros_like(cell) if need_c else cell.new_empty(0)
        bonds, edges = graph.bond_edges.shape[1], graph.gather.numel()
        if bonds:
            dv = torch.zeros_like(vectors)
            _collect[(triton.cdiv(edges, 128),)](
                vectors, radii, graph.gather, graph.signs,
                grad_vectors.contiguous() if grad_vectors is not None else vectors,
                grad_radii.contiguous() if grad_radii is not None else radii,
                dv, edges, grad_vectors is not None, grad_radii is not None, 128,
                enable_fp_fusion=False)
            _scatter[(triton.cdiv(bonds, 128),)](dv, graph.bond_edges, graph.bond_shifts,
                                               graph.bond_batch, dp, dc, bonds, need_p, need_c, 128,
                                               enable_fp_fusion=False)
        return dp if need_p else None, dc if need_c else None, None


def geometry(positions, cell, graph):
    return _Geometry.apply(positions.contiguous(), cell.contiguous(), graph)
