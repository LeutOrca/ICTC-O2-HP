# Gaussian RBF table candidate

This branch adds a fixed-basis table to the V3 radial input. It starts from
`7233ab549c886aaada7f4fa4123ccea57d873ba3`, whose existing numerical source is
the qualified `13c9328` / author-corrected `c61fd33` tree. The new table is
**UNTESTED**. The old numerical and performance qualifications do not qualify
this candidate.

The change replaces only the online GaussianSmearing evaluation. The radial
MLPs, element embeddings, final radial affine layers, all original Parameters,
losses, optimizer, EMA, scheduler, graph/PBC semantics and O(2) paths remain.
An input below 0.05 is not removed, clamped or assigned a zero contribution.

## Configuration and installation

```python
from ictc_o2_hp import install_v3_rbf_table

# Use the copied branch source and an already constructed/loaded V3 model.
# Continue using the same original trainer, optimizer and Parameter objects.
rbf = install_v3_rbf_table(model, lower=0.05, intervals=1024)
```

`GaussianRBFTable(original_gaussian, lower=0.05, upper=6.0,
intervals=1024, backend="auto")` is the corresponding standalone interface.
The V3 installer takes the upper bound from `model.cutoff`; the current models
use 6 Angstrom. 1024 intervals are a candidate choice, not an accuracy claim.
For 64 Gaussians, six FP32 coefficients per interval occupy 1,572,864 bytes.
This is derived storage, not a measured allocated-memory reduction.

The table is built lazily from the original `offset` buffer and fixed `coeff`
scalar, in FP32. It stores normalized quintic Hermite polynomials. Endpoint
residuals use an analytic Gaussian expression and an exponential remainder
to avoid subtracting nearly equal FP32 samples when forming coefficients for
second derivatives. The mathematical interpolation is C2 at shared nodes;
actual FP32 boundary errors remain subject to the original gates.

`auto` uses a Triton CUDA query and a differentiable torch CPU reference.
`backend="torch"` explicitly selects the reference, including on CUDA. The
torch reference computes both polynomial and Gaussian expressions for checks;
its timings are not the Triton table path. The Triton implementation branches
per edge: an in-range row loads coefficients without running exp, while an
out-of-range row evaluates the analytic Gaussian formula. There is no
data-dependent whole-batch fallback for one short distance.

`rbf.enabled = False` selects the original online formula for matched controls.
`rbf.online(dist)` also evaluates it explicitly. Other dtypes, differentiable
offsets, and inference-created offset buffers preserve the online formula.
The current CUDA implementation targets the registered NVIDIA A100 runtime.

## Derivatives and state

The CUDA forward, input VJP and recursive mixed derivatives evaluate the same
piecewise polynomial. The input-adjoint operation also differentiates its
incoming cotangent. That path carries force-loss gradients into the unchanged
downstream radial MLP and element embeddings. No once_differentiable, shared
true-loss cotangent or native higher-order replay is used in the CUDA table
query. Outside the table, derivative values follow the Gaussian recurrence.

The Gaussian basis has no trainable Parameters in the registered V3 model.
Its table may therefore be reused across optimizer updates to the MLP. This
does not apply to a future table of the trainable MLP itself, which would need
to retain its parameter construction graph and rebuild after updates.

Checkpoint keys remain `distance_expansion.offset`. Cached coefficients do
not enter `state_dict`. Offset tensor versions/identity/device/dtype, the
Gaussian scalar and table configuration invalidate the cache. Device/dtype
moves discard it. Normal strict state reloads increment the buffer version
and rebuild on the next call. For manual `.data` writes that bypass tensor
version tracking, call `rbf.invalidate()` explicitly. Cache construction in an
inference context produces ordinary constant tensors usable by later training.

## Qualification boundary

No CPU/GPU preparation, compilation, numerical test or performance job was
submitted for this snapshot. Only text/source review and Git whitespace
checks were performed. The following remain pending, on authorized compute
nodes:

- Full-array Gaussian values, distance VJP and mixed derivatives, including
  every grid node and its adjacent FP32 values, 0.05/0.5/6.0, outside values,
  noncontiguous cotangents, tails, empty input and cache reloads.
- The original checkpoint anchor and L1-L8 full E/F/stress, joint VJP, own-loss
  force-only mixed derivatives and continuous native three-step updates.
- Per-order 20-step/repeated-inference checks if requested for promotion.
- Fresh-process timing, allocated/reserved memory, capacity and cold-build
  cost. State reloads that invalidate the table must include the resulting
  rebuild in the declared timing boundary.

Energy outputs/sums remain FP64. Other arithmetic, accumulation, derivatives
and statistics remain FP32, with TF32, AMP, half and CUDA Graph disabled.
Keep the original local epsilon and per-object network gates and every
historical FAIL/OOM/HOLD. No benefit or training qualification is claimed.

`tests/test_rbf_table.py` contains deferred compute-node graph and cache checks.
Its small force-loss fixture is not the registered V3 loss or its acceptance
receipt. `development/20261129-rbf-table/variant.py` wraps the existing V3
network factory without changing that factory or the active measurement run.
