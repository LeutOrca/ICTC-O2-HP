"""Reuse the registered model, losses and optimizer without changing the oracle."""
import os
import types
from pathlib import Path
from support import ROOT, CONTROL, read, save, sha

os.environ['O2_BASE_ROOT'] = str(ROOT.parent / 'o2-paired-backends-a100-20261128-r1')
os.environ['O2_SWEEP_ROOT'] = str(ROOT)
from legacy_common import *
import legacy_common as original
from support import ROOT, CONTROL, save, sha
from memory_reduce import install as install_reduce

BASE = original.ROOT


def network(order, backend='table', copies=1):
    if backend not in ('native', 'native-repeat', 'online', 'table'):
        raise ValueError(backend)
    obj = original.network(order, 'native' if backend.startswith('native') else 'candidate', copies)
    obj.identity['reduction_memory_policy'] = install_reduce(obj.model)
    obj.identity.update(execution_backend=backend, rbf_lower_Angstrom=0.05,
                        rbf_intervals=1024, original_parameter_ids_preserved=True)
    if backend == 'table':
        from ictc_o2_hp import install_v3_rbf_table
        before = {n: id(p) for n, p in obj.model.named_parameters()}
        keys = set(obj.model.state_dict())
        table = install_v3_rbf_table(obj.model, lower=0.05, intervals=1024, backend='triton')
        assert before == {n: id(p) for n, p in obj.model.named_parameters()}
        assert keys == set(obj.model.state_dict())
        obj.identity['rbf_table'] = table.table_info()
    return obj


def energy_call(obj, vjp=False, capture=False):
    """Energy diagnostic with forces enabled; this is not an energy-only timing."""
    batch = obj.batch('ef')
    batch.pos.requires_grad_(vjp)
    model = obj.model
    flags = model.regress_forces, model.regress_stress
    training = model.training
    try:
        model.regress_forces = True
        # Force evaluation consumes the energy graph in eval mode. A VJP
        # requires the native create_graph=True training path to retain it.
        model.train(vjp)
        with torch.set_grad_enabled(vjp):
            output = obj.trainer._forward(batch)
            assert {'energy', 'forces'} <= set(output), set(output)
            energy = output['energy']
            assert energy.dtype == torch.float64
            assert output['forces'].dtype == torch.float32
            if not vjp:
                return output if capture else energy
            named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            cotangent = torch.ones_like(energy, dtype=torch.float32) / max(1, energy.numel()) ** 0.5
            gradients = torch.autograd.grad(energy, (batch.pos,) + tuple(p for _, p in named),
                                            cotangent, allow_unused=True)
            result = {'energy': energy, 'vjp': dict(zip(['coordinates'] + [n for n, _ in named], gradients))}
            if capture:
                result['cotangent'] = cotangent
                result['output'] = output
            return result
    finally:
        model.regress_forces, model.regress_stress = flags
        model.train(training)


def table_stats(obj):
    rbf = obj.model.distance_expansion
    return rbf.table_info() if hasattr(rbf, 'table_info') else {'builds': 0, 'table_bytes': 0, 'backend': 'online'}


def prime_table(obj):
    rbf = obj.model.distance_expansion
    if hasattr(rbf, '_get_table'):
        rbf._get_table()


def geometry(obj):
    batch = obj.batch('train')
    with torch.no_grad():
        graph = obj.model.generate_graph(batch,
            enforce_max_neighbors_strictly=obj.model.enforce_max_neighbors_strictly,
            use_pbc_single=obj.model.use_pbc_single)
    source, target = graph[0]
    assert source.numel() == 5252 * obj.copies
    assert bool((batch.batch[source] == batch.batch[target]).all())
    distance = graph[1]
    info = dict(atoms=int(batch.pos.shape[0]), edges=int(source.numel()),
                distance_min=float(distance.min()), distance_max=float(distance.max()),
                below_table=int((distance < 0.05).sum()), above_table=int((distance > obj.model.cutoff).sum()),
                in_table=int(((distance >= 0.05) & (distance <= obj.model.cutoff)).sum()))
    return info, distance.detach().clone()


def radial_function(obj, family):
    batch = obj.batch('train')
    with torch.no_grad():
        graph = obj.model.generate_graph(batch,
            enforce_max_neighbors_strictly=obj.model.enforce_max_neighbors_strictly,
            use_pbc_single=obj.model.use_pbc_single)
    distance = graph[1].detach().clone()
    rbf = obj.model.distance_expansion
    if family == 'rbf':
        return rbf, distance, (), {'scope': 'fixed Gaussian RBF; geometry excluded'}
    modules = [m for m in obj.model.modules() if type(m).__name__ == 'EdgeDegreeEmbedding']
    module, = modules
    source, target = (batch.atomic_numbers[graph[0][i]].long() for i in (0, 1))
    parts = [module.rad_func]
    if module.source_embedding is not None:
        parts += [module.source_embedding, module.target_embedding]
    parameters = tuple(p for part in parts for p in part.parameters() if p.requires_grad)
    assert len({id(p) for p in parameters}) == len(parameters)
    def call(r):
        features = rbf(r)
        if module.source_embedding is not None:
            features = torch.cat((features, module.source_embedding(source), module.target_embedding(target)), dim=1)
        return module.rad_func(features)
    return call, distance, parameters, {'scope': 'E00 RBF + original element embeddings + complete radial MLP; geometry excluded'}


def radial_evaluate(function, distance, parameters, mode):
    r = distance.detach().requires_grad_(mode != 'forward')
    with torch.set_grad_enabled(mode != 'forward'):
        output = function(r)
        if mode == 'forward': return output
        cotangent = (torch.ones_like(output) / max(1, output.numel()) ** 0.5).requires_grad_(mode == 'mixed')
        active = (r,) + parameters
        first = torch.autograd.grad(output, active, cotangent, create_graph=mode == 'mixed', allow_unused=True)
        values = {'output': output, 'vjp': first}
        if mode == 'mixed':
            scalar = sum(v.sum() / max(1, v.numel()) ** 0.5 for v in first if v is not None)
            values['mixed'] = torch.autograd.grad(scalar, active + (cotangent,), allow_unused=True)
        return values
