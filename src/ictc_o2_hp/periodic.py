"""Periodic EquiformerV3 execution with live FP64 geometry/radial intermediates."""
from types import MethodType

import torch

from .periodic_graph import PeriodicGraph


class PeriodicPlan:
    """Own a prepared topology and the original model's execution patches.

    The model, parameters, checkpoint and all layers stay authoritative.
    The plan is not a replacement neural network. Close it to restore the
    original methods; prepare again after changing topology or model device.
    """
    def __init__(self, model, data, *, page_edges, geometry_backend):
        if getattr(model, "_ictc_periodic_plan", None) is not None:
            raise ValueError("Close the existing periodic plan before preparing another")
        if (type(page_edges) is not int or page_edges < 1
                or geometry_backend not in ("auto", "torch", "triton")):
            raise ValueError("Expected positive page_edges and a supported geometry backend")
        if not all(hasattr(model, name) for name in ("generate_graph", "_forward_edge", "so3_rotation",
                                                     "distance_expansion", "edge_degree_embedding", "blocks")):
            raise TypeError("prepare_periodic expects an EquiformerV3 model")
        sample = next(model.parameters())
        if sample.dtype != torch.float32:
            raise ValueError("V3 message parameters must be FP32; HPX intermediates are promoted separately")
        edges, _, _, shifts, _, _ = model.generate_graph(data)
        self.graph = PeriodicGraph.from_directed(data.atomic_numbers.long(), data.batch.long(),
                                                 edges[0], edges[1], shifts, device=sample.device)
        self.model, self.page_edges, self.geometry_backend = model, page_edges, geometry_backend
        self._identity = tuple((name, id(value), value.device, value.dtype)
                               for name, value in model.named_parameters())
        self._original_graph, self._original_edge = model.generate_graph, model._forward_edge
        self._radial_methods = []
        for module in model.modules():
            if type(module).__name__ == "RadialFunction":
                if not isinstance(module.net, torch.nn.Sequential) or not isinstance(module.net[-1], torch.nn.Linear):
                    raise TypeError("Unsupported V3 radial network")
                self._radial_methods.append((module, module.forward))
        if not self._radial_methods:
            raise ValueError("No complete V3 radial networks found")
        self.closed = False
        model.generate_graph = MethodType(lambda owner, batch, *a, **kw: self._generate_graph(batch), model)
        model._forward_edge = MethodType(lambda owner, radius, vector: self._forward_edge(radius, vector), model)
        for module, _ in self._radial_methods:
            module.forward = MethodType(lambda owner, inputs: self._radial(owner, inputs), module)
        object.__setattr__(model, "_ictc_periodic_plan", self)

    def _validate(self, data):
        identity = tuple((name, id(value), value.device, value.dtype)
                         for name, value in self.model.named_parameters())
        if self.closed or identity != self._identity:
            raise ValueError("Prepare a new periodic plan after replacing/moving model parameters")
        if (not torch.equal(data.atomic_numbers.long(), self.graph.atomic_numbers)
                or not torch.equal(data.batch.long(), self.graph.batch)):
            raise ValueError("Prepare a new periodic plan after changing species or batch")
        if torch.is_autocast_enabled():
            raise ValueError("Periodic HPX execution requires autocast disabled")

    def _generate_graph(self, data):
        self._validate(data)
        radius, vector = self.graph.geometry(data.pos, data.cell, backend=self.geometry_backend)
        offsets = torch.bmm(self.graph.cell_offsets.double().unsqueeze(1),
                            data.cell.double()[self.graph.batch[self.graph.edge_index[0]]]).squeeze(1)
        return (self.graph.edge_index, radius, vector, self.graph.cell_offsets,
                offsets, self.graph.neighbors)

    def _forward_edge(self, radius, vector):
        rotation = self.model._init_edge_rot_mat(vector.double())
        self.model.so3_rotation.set_wigner(rotation.float())
        envelope = (self.model.envelope_func(radius.double()).float()
                    if self.model.envelope_func is not None else None)
        basis = self.model.distance_expansion(radius.double())
        return basis, envelope

    def _radial_values(self, module, inputs):
        parameters = {name: value.double() for name, value in module.net.named_parameters()}
        parameters.update({name: value.double() if value.is_floating_point() else value
                           for name, value in module.net.named_buffers()})
        pages = inputs.split(self.page_edges, dim=0) if len(inputs) else (inputs,)
        return torch.cat([torch.func.functional_call(module.net, parameters, (page.double(),), strict=True)
                          for page in pages], dim=0).float()

    @staticmethod
    def _expand_radial(module, outputs):
        if module.use_expand:
            components = module.lmax + 1 if module.use_rad_l_parametrization else module.num_m_components
            outputs = outputs.reshape(len(outputs), components, module.net[-1].out_features // components)
            outputs = outputs.index_select(1, module.expand_index)
        return outputs

    def _radial(self, module, inputs):
        return self._expand_radial(module, self._radial_values(module, inputs))

    def __call__(self, data, **kwargs):
        self._validate(data)
        return self.model(data, **kwargs)

    def close(self):
        if self.closed:
            return
        self.model.generate_graph, self.model._forward_edge = self._original_graph, self._original_edge
        for module, forward in self._radial_methods:
            module.forward = forward
        object.__delattr__(self.model, "_ictc_periodic_plan")
        self.closed = True


def prepare_periodic(model, data, *, page_edges=32768, geometry_backend="auto"):
    """Prepare the current complete reciprocal V3 graph, preserving all edges."""
    return PeriodicPlan(model, data, page_edges=page_edges, geometry_backend=geometry_backend)
