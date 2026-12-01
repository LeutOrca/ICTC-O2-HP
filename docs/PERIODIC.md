# HPX periodic EquiformerV3 execution

```python
from ictc_o2_hp import prepare_periodic
plan = prepare_periodic(model, batch, page_edges=32768)
output = plan(batch)  # original complete V3 energy/force/stress forward
plan.close()         # restore the original methods
```

Preparation uses V3's original neighbor builder once and preserves its complete
directed edge order, PBC shifts and duplicate-edge multiplicities. Reciprocal
edges share a unique physical bond's geometry; both directional contributions
remain in the original message graph. A nonreciprocal graph is rejected.
Coordinates and cells are live. Reprepare after a neighbor rebuild, species,
batch or model dtype/device/storage replacement.

CUDA execution uses Triton FP64 bond geometry, directed expansion and frozen
force adjoints. Cell derivatives include the PBC shifts. CPU execution and
`geometry_backend="torch"` use a differentiable Torch expression. Geometry
mixed derivatives currently retain that expression; the plan does not claim
an accelerated geometry second adjoint.

Distances, vectors, Gaussian basis and each complete radial MLP are evaluated
in FP64. All original Linear, LayerNorm, SiLU, bias, species embeddings and
radial expansion semantics are retained. Only live casts of original weights
are used; parameter identities and checkpoint keys do not change. Radial
outputs and envelopes return to FP32 at the message boundary. V3's original
Wigner/message/attention/normalization/aggregation/energy head remain in place;
energy output/reduction is FP64. TF32, AMP and half execution are not enabled.

The direct radial route evaluates pages of the full network rather than
substituting an affine. It is distinct from the later frozen-table and live
training-coefficient routes. Paging bounds an individual radial call's
temporary workload; no peak-memory or speed qualification is implied.
