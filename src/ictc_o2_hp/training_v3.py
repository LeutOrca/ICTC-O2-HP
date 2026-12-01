"""Original EquiformerV3 training with live complete radial-network tables."""
import math

import torch

from .periodic import PeriodicPlan
from .radial_polynomial import fit_network, live_values, radial_network_fp64


class TrainingV3Plan(PeriodicPlan):
    def __init__(self, model, data, *, lower, intervals, page_edges, geometry_backend):
        cutoff = float(model.cutoff)
        if not math.isfinite(lower) or not 0 < lower < cutoff or type(intervals) is not int or intervals < 4:
            raise ValueError("Expected positive interpolation domain and >=4 intervals")
        super().__init__(model, data, page_edges=page_edges, geometry_backend=geometry_backend)
        self.lower, self.cutoff, self.intervals = lower, cutoff, intervals
        self._radii = None
        species = self.graph.atomic_numbers
        source, target = self.graph.edge_index
        elements = int(species.max())+1
        keys, self._pair = (species[source]*elements+species[target]).unique(sorted=True, return_inverse=True)
        self._pairs = tuple((int(key)//elements, int(key)%elements) for key in keys.cpu())
        names = {id(module): name for name, module in model.named_modules()}
        self._parents = {id(module): model.get_submodule(names[id(module)].rsplit(".", 1)[0])
                         for module, _ in self._radial_methods}

    def _generate_graph(self, data):
        if self._radii is not None:
            raise ValueError("Call plan.release() after backward before starting another live forward")
        result = super()._generate_graph(data)
        self._radii = result[1]
        return result

    def _radial(self, module, inputs):
        if self._radii is None or len(inputs) != len(self._radii):
            raise ValueError("Live radial execution requires the current complete model call")
        if not self._pairs:
            return super()._radial(module, inputs)
        parent = self._parents[id(module)]
        pieces = []
        for left_z, right_z in self._pairs:
            def evaluate(radius):
                features = self.model.distance_expansion(radius)
                if parent.use_atom_edge_embedding:
                    left = torch.full((len(radius),), left_z, dtype=torch.long, device=radius.device)
                    right = torch.full((len(radius),), right_z, dtype=torch.long, device=radius.device)
                    features = torch.cat((features, parent.source_embedding(left).double(),
                                          parent.target_embedding(right).double()), 1)
                return radial_network_fp64(module.net, features)

            pieces.append(fit_network(evaluate, lower=self.lower, upper=self.cutoff,
                                      intervals=self.intervals, device=inputs.device))
        table = torch.cat(pieces, 0).contiguous()
        values = live_values(self._radii, self._pair, table, self.lower, self.cutoff, self.intervals)
        outside = (self._radii < self.lower) | (self._radii > self.cutoff)
        if bool(outside.any()):
            indices = outside.nonzero().flatten()
            values = values.index_copy(0, indices, self._radial_values(module, inputs.index_select(0, indices)))
        return self._expand_radial(module, values)

    def release(self):
        """Release this completed forward after its full loss backward.

        Checkpoint recomputation can need radii during backward, so callers
        release only after the original trainer has consumed the force graph.
        No coefficients or detached parameters are cached across forwards.
        """
        self._radii = None

    def close(self):
        super().close()
        self.release()


def prepare_v3_training(model, data, *, lower=.5, intervals=768, page_edges=32768, geometry_backend="auto"):
    """Keep the original trainer/optimizer and explicitly release after backward."""
    return TrainingV3Plan(model, data, lower=lower, intervals=intervals,
                          page_edges=page_edges, geometry_backend=geometry_backend)
