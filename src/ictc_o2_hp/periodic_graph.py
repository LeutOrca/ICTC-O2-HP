"""Prepared reciprocal topology, preserving directed order and multiplicity."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PeriodicGraph:
    atomic_numbers: torch.Tensor
    batch: torch.Tensor
    edge_index: torch.Tensor
    cell_offsets: torch.Tensor
    neighbors: torch.Tensor
    bond_edges: torch.Tensor
    bond_shifts: torch.Tensor
    bond_batch: torch.Tensor
    gather: torch.Tensor
    signs: torch.Tensor

    @classmethod
    def from_directed(cls, atomic_numbers, batch, edge_src, edge_dst, cell_offsets, *, device=None):
        """Pair reciprocal PBC edges without removing duplicate contributions.

        The vector convention is pos[src]-pos[dst]+shift@cell, as in V3.
        Reprepare after a neighbor rebuild, species change or batch change.
        Coordinates and cells remain live while this topology is valid.
        """
        arrays = [value.detach().cpu() for value in
                  (atomic_numbers, batch, edge_src, edge_dst, cell_offsets)]
        numbers, node_batch, src, dst, shifts = arrays
        if (numbers.ndim != 1 or not numbers.numel() or node_batch.shape != numbers.shape
                or src.ndim != 1 or dst.shape != src.shape or shifts.shape != (len(src), 3)):
            raise ValueError("Expected nonempty nodes, matching batch, and directed PBC edges")
        if any(value.dtype not in (torch.int32, torch.int64) for value in arrays[:4]):
            raise ValueError("Node identities, batch and edges must be integer tensors")
        if (node_batch < 0).any() or (numbers < 0).any():
            raise ValueError("Negative node identity or batch")
        if not torch.isfinite(shifts).all() or not torch.equal(shifts, shifts.round()):
            raise ValueError("Periodic shifts must be finite integers")
        if src.numel() and (min(int(src.min()), int(dst.min())) < 0
                             or max(int(src.max()), int(dst.max())) >= len(numbers)):
            raise ValueError("Edge outside the node list")
        if src.numel() and not torch.equal(node_batch[src], node_batch[dst]):
            raise ValueError("Periodic edges must stay within their batch graph")
        bonds, ids, incidence, signs, counts = [], {}, [], [], {}
        for left, right, shift in zip(src.tolist(), dst.tolist(), shifts.long().tolist(), strict=True):
            key = (left, right, *shift)
            reverse = (right, left, *(-value for value in shift))
            if key == reverse:
                raise ValueError("Zero-shift self edge has no physical half bond")
            canonical = min(key, reverse)
            if canonical not in ids:
                ids[canonical] = len(bonds)
                bonds.append(canonical)
                counts[canonical] = [0, 0]
            sign = 1 if key == canonical else -1
            incidence.append(ids[canonical])
            signs.append(sign)
            counts[canonical][sign < 0] += 1
        if any(forward != backward for forward, backward in counts.values()):
            raise ValueError("Each directed periodic edge needs a reciprocal edge with equal multiplicity")
        if device is None:
            device = atomic_numbers.device
        table = torch.tensor(bonds, dtype=torch.long, device=device).reshape(len(bonds), 5)
        numbers = numbers.to(device=device, dtype=torch.long).clone()
        node_batch = node_batch.to(device=device, dtype=torch.long).clone()
        edges = torch.stack((src, dst)).to(device=device, dtype=torch.long)
        return cls(numbers, node_batch, edges, shifts.to(device=device, dtype=torch.long),
                   torch.bincount(node_batch[edges[0]], minlength=int(node_batch.max()) + 1),
                   table[:, :2].T.contiguous(), table[:, 2:].contiguous(), node_batch[table[:, 0]],
                   torch.tensor(incidence, device=device, dtype=torch.long),
                   torch.tensor(signs, device=device, dtype=torch.float64))

    def _torch_geometry(self, positions, cell):
        left, right = self.bond_edges
        offsets = torch.bmm(self.bond_shifts.double().unsqueeze(1), cell[self.bond_batch]).squeeze(1)
        vectors = positions[left] - positions[right] + offsets
        radii = torch.linalg.vector_norm(vectors, dim=-1)
        return radii[self.gather], vectors[self.gather] * self.signs[:, None]

    def geometry(self, positions, cell, *, backend="auto"):
        if (positions.shape != (len(self.atomic_numbers), 3) or cell.ndim != 3 or cell.shape[1:] != (3, 3)
                or positions.device != self.atomic_numbers.device or cell.device != positions.device
                or cell.shape[0] <= int(self.batch.max())):
            raise ValueError("Positions/cells must match the prepared topology")
        if backend not in ("auto", "torch", "triton"):
            raise ValueError("Geometry backend must be auto, torch or triton")
        positions, cell = positions.double(), cell.double()
        if backend == "torch" or backend == "auto" and not positions.is_cuda:
            return self._torch_geometry(positions, cell)
        if not positions.is_cuda:
            raise ValueError("Triton geometry requires CUDA tensors")
        from .periodic_geometry import geometry
        return geometry(positions, cell, self)
