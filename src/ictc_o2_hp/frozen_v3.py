"""Frozen EquiformerV3 whole-network radial plans, not a MACE adapter."""
import math

import torch

from .periodic import PeriodicPlan
from .radial_polynomial import fit_network, frozen_values


class FrozenV3Plan(PeriodicPlan):
    def __init__(self, model, data, *, lower, intervals, cache_bytes, page_edges, geometry_backend):
        if model.training or any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("Frozen V3 inference requires eval mode and explicitly frozen parameters")
        cutoff = float(model.cutoff)
        if (not math.isfinite(lower) or not 0 < lower < cutoff or type(intervals) is not int
                or intervals < 4 or type(cache_bytes) is not int or cache_bytes < 0):
            raise ValueError("Expected positive interpolation domain, >=4 intervals and nonnegative cache budget")
        super().__init__(model, data, page_edges=page_edges, geometry_backend=geometry_backend)
        self.lower, self.cutoff, self.intervals = lower, cutoff, intervals
        self._tables, self._radii, self.routes = {}, None, []
        self._signature = self._versions()
        elements = int(self.graph.atomic_numbers.max()) + 1
        species = self.graph.atomic_numbers
        source, target = self.graph.edge_index
        pair_keys, self._pair = (species[source]*elements+species[target]).unique(sorted=True, return_inverse=True)
        self._pairs = tuple((int(key)//elements, int(key)%elements) for key in pair_keys.cpu())
        try:
            used = 0
            names = {id(module): name for name, module in model.named_modules()}
            with torch.no_grad():
                for module, _ in self._radial_methods:
                    name = names[id(module)]
                    parent = model.get_submodule(name.rsplit(".", 1)[0])
                    width = module.net[-1].out_features
                    size = len(self._pairs)*intervals*6*width*8
                    if not self._pairs or used+size > cache_bytes:
                        self.routes.append(dict(name=name, route="direct", table_bytes=0))
                        continue
                    pieces = []
                    for pair in self._pairs:
                        parameters = {key: value.double() for key, value in module.net.named_parameters()}
                        parameters.update({key: value.double() if value.is_floating_point() else value
                                           for key, value in module.net.named_buffers()})

                        def evaluate(radius):
                            features = model.distance_expansion(radius)
                            if parent.use_atom_edge_embedding:
                                left = torch.full((len(radius),), pair[0], dtype=torch.long, device=radius.device)
                                right = torch.full((len(radius),), pair[1], dtype=torch.long, device=radius.device)
                                features = torch.cat((features, parent.source_embedding(left).double(),
                                                      parent.target_embedding(right).double()), 1)
                            return torch.func.functional_call(module.net, parameters, (features,), strict=True)

                        pieces.append(fit_network(evaluate, lower=lower, upper=cutoff,
                                                  intervals=intervals, device=species.device))
                    table = torch.cat(pieces, 0).contiguous()
                    self._tables[id(module)] = table
                    used += table.numel()*table.element_size()
                    self.routes.append(dict(name=name, route="quintic-complete-MLP", table_bytes=size))
        except Exception:
            self.close()
            raise

    def _versions(self):
        return tuple((name, id(value), value._version, value.data_ptr(), value.shape,
                      value.dtype, value.device, value.requires_grad)
                     for name, value in (*self.model.named_parameters(), *self.model.named_buffers()))

    def _validate(self, data):
        super()._validate(data)
        if self.model.training or self._versions() != self._signature:
            raise ValueError("Prepare a new frozen V3 plan after changing mode, parameters or buffers")

    def _generate_graph(self, data):
        result = super()._generate_graph(data)
        self._radii = result[1]
        return result

    def _radial(self, module, inputs):
        table = self._tables.get(id(module))
        if table is None:
            return super()._radial(module, inputs)
        if self._radii is None or len(inputs) != len(self._radii):
            raise ValueError("Use a frozen V3 plan only within its complete model call")
        values = frozen_values(self._radii, self._pair, table, self.lower, self.cutoff, self.intervals)
        outside = (self._radii < self.lower) | (self._radii > self.cutoff)
        if bool(outside.any()):
            indices = outside.nonzero().flatten()
            values = values.index_copy(0, indices, self._radial_values(module, inputs.index_select(0, indices)))
        return self._expand_radial(module, values)

    @torch.inference_mode(False)
    @torch.enable_grad()
    def __call__(self, data, **kwargs):
        try:
            if data.pos.is_inference():
                data = data.clone()
            outputs = super().__call__(data, **kwargs)
            return {name: value.detach() if torch.is_tensor(value) else value
                    for name, value in outputs.items()}
        finally:
            self._radii = None

    def table_info(self):
        return dict(degree=5, intervals=self.intervals, lower=self.lower, upper=self.cutoff,
                    coefficient_dtype="float64", message_dtype="float32", species_pairs=len(self._pairs),
                    table_bytes=sum(value.numel()*value.element_size() for value in self._tables.values()),
                    routes=self.routes)

    def close(self):
        super().close()
        self._tables.clear()
        self._radii = None


@torch.inference_mode(False)
@torch.no_grad()
def prepare_v3_inference(model, data, *, lower=0.5, intervals=768,
                         cache_bytes=256*2**20, page_edges=32768, geometry_backend="auto"):
    """Prepare full V3 radial-network tables; rebuild after weight/topology changes."""
    return FrozenV3Plan(model, data, lower=lower, intervals=intervals, cache_bytes=cache_bytes,
                         page_edges=page_edges, geometry_backend=geometry_backend)
