# Complete-network radial tables for frozen EquiformerV3

```python
from ictc_o2_hp import prepare_v3_inference
model.eval().requires_grad_(False)  # explicit caller decision
plan = prepare_v3_inference(model, batch)
output = plan(batch)              # energy, forces and configured stress
info = plan.table_info()
plan.close()
```

The original V3 model and its parameters/checkpoint remain authoritative.
This plan requires explicitly frozen weights; it does not freeze them itself.
The returned inference outputs are detached, as in HPX frozen inference; forces
are still computed internally as the energy gradient. Both no_grad and
inference_mode callers are supported by re-entering ordinary force evaluation.

For every actual ordered species pair and each original radial network, the
plan evaluates Gaussian features, both endpoint embeddings and the complete
Linear/LayerNorm/SiLU network at uniform knots. Values, slopes and curvatures
define six quintic coefficients per interval. The HPX foundation-style scheme
is retained, with lower=0.5 and the original cutoff. The O2/V3 candidate grid
is 768 intervals. Both the initial 192-interval candidate and its 768-interval
successor failed the unchanged value gate. Diagnosis found incorrect curvature
from nested forward AD through native LayerNorm; this is not evidence that
192 intervals are inherently insufficient. Following HPX's _table_modules,
fitting now expands LayerNorm as centered mean/variance/rsqrt and SiLU as
x*sigmoid(x), using every original parameter and epsilon. Its curvature is
checked against independent reverse-over-reverse AD through the native model.
Grid density is separate from polynomial degree.
This candidate resolution still requires full derivative/network validation;
it is not a claim that 768 is a universally optimal grid.

Geometry, fitting, coefficients and polynomial arithmetic use FP64. This O2
variant retains FP64 coefficient storage as part of the authorized intermediate
precision; the audited HPX MH-1 snapshot stores its fitted coefficients in FP32.
Outputs return to FP32 before the unchanged V3 message backbone. CUDA uses
Triton value/radius-adjoint kernels. Short or over-cutoff rows evaluate the
complete original FP64 radial network directly instead of extrapolating.

The 256 MiB default table budget is global across the model. A site that would
exceed the remaining budget retains the direct paged network. table_info()
reports all routes and resident bytes; a fallback is not counted as table
acceleration. Coordinates/cells remain live, and no geometric result is cached
across calls. New topology/species requires preparation again. Changes to a
parameter/buffer version, storage, dtype/device or model mode reject the stale
plan. Close/reprepare after loading or updating weights.

The five-degree polynomial is an approximation of the complete network; it
does not assert exact equality inside each interval. Complete E/F/stress gates
must be checked on the requested model/graph. This frozen API is separate from
live coefficient training and from final speed/capacity qualification.
