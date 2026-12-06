# Integer real time-reversal extension

Review branch: `time-reversal-support`, created directly from upstream
`main@96815838`, independently of the O2-HPX optimization branches.
Qualification receipts retain their validation-time branch and Git/publication
state; those historical fields do not describe the live pull request.

## CPU review fixes, requalified on job 127996

The balanced shared-weight autograd identity now supports first-order
`torch.func.vjp` and `torch.func.grad` through a separate `setup_context`.
The 128-row blocks, FP32 arithmetic and backward binary reduction tree are
unchanged. Eight regressions cover all four inputs and all four parameter
leaves at 128/129 rows in canonical/full layouts.

With the optional packed-operator dependency installed, ordinary
`pytest tests` runs 20 small public API tests. Without it, the generator and
coupling unit tests remain available and packed-operator tests skip cleanly.
The full cluster
campaign is opt-in and is skipped cleanly when it has not been selected;
the allocation and GPU restrictions remain enforced by its launcher.
On the allocated CPU node, normal collection and tests also pass with all
Slurm and campaign variables removed. The intended full-campaign skip in
that mode is distinct from the formal qualification's zero-skip requirement.

The new source passed the original 354 tests and 35,044 comparisons with
zero failures/errors/skips, including 156 continuous three-step AdamW
trajectories. The FP32 elementwise gate remains `atol=1e-5, rtol=1e-4`.
Source seal: `7b3a8a57a2fee810d33ce137b9fff4e0ad91541a422c9c63c3611edc9d130677`.
See [current acceptance](qualification/time-reversal-review-fixes-r1/ACCEPTANCE.json).
The current CPU helper has 50 lines; the 84-line grading module is unchanged.
GPU/Triton and higher-derivative qualification remain excluded; GPU HOLD
continues. The records below describe the retained initial campaign.

This development candidate starts from upstream `main@96815838` on
`codex/integer-time-reversal`. The original spatial arithmetic modules are
unchanged. The package initializer exports the new interfaces and identifies
the unpublished development version as `0.1.6.dev1`.

```python
from ictc_o2_hp import TensorProduct, TimeReversal, TimeParityTensorProduct

theta_odd = TimeReversal(-1)
tp = TimeParityTensorProduct(lambda: TensorProduct(32, 3, parity="full"))
z_even, z_odd = tp((x_even, x_odd), (y_even, y_odd))
```

Inputs and outputs are pairs of flat real tensors, ordered `(time even, time
odd)`. Spatial reflection parity is independent of time parity. The generator
is `Theta(x_tau) = tau*x_tau`, with `Theta**2 = +I`. The four ordered products
have independent trainable real weights:

```
z_even = B_pp(x_even, y_even) + B_mm(x_odd, y_odd)
z_odd  = B_pm(x_even, y_odd)  + B_mp(x_odd, y_even)
```

Each `B` retains the original angular coefficients, component normalization,
and cyclic channel routing. On CPU, large inputs use independent 128-row
blocks. A custom identity on shared weights collects the block gradients and
adds them with an explicit binary tree in their original dtype. FP32
candidates therefore keep FP32 arithmetic, including gradient accumulation;
no parameters are frozen or converted to FP64. This reduction helper is in
`o2_time_reversal_cpu.py` and introduces no checkpoint tensors.

CPU-AMD job 127967 completed the numerical qualification: 354/354 tests and
35,044 numerical comparisons passed, with zero failures, errors or skips.
This includes 180 forward/all-active-input-and-parameter VJP cases and 156
continuous three-step AdamW trajectories (468 candidate updates). The loss
is the sum of the MSEs of the two output time sectors. CUDA remained
uninitialized. Source seal:
`8c11f8a1f72b7b812da5de3e49ffb0930a3bea9b8d06e6fda7e30285c51b0d8a`.
The source manifest and receipts are under the Hamiltonian workspace's
`runs/o2-time-reversal-main-public-api-20261206-r5/`; compact acceptance
receipts are copied to `qualification/time-reversal-cpu-r1/` in this checkout.
The tested scope is flat,
real, integer, component-normalized `uuu`, canonical/full layouts, and all
four time-sector weights. It does not grant GPU/Triton, half-integer spinor,
higher-derivative, material-accuracy or full-network qualification.

The unchanged FP32 elementwise gate is
`abs(actual-reference) <= 1e-5 + 1e-4*abs(reference)`. Independent mathematical
references use dense angular contraction: FP32 local arithmetic in 128-row
blocks with FP64 aggregation of shared-weight gradient partials, and a
separate full FP64 oracle. The FP32 local reference is itself checked against
the FP64 oracle. Generator diagnostics use `atol=rtol=1e-10` in FP64. All
earlier failed comparisons remain in the campaign record.

The grading/generator module has 84 lines. The balanced CPU reduction
helper originally added 45 lines; tests and provenance are separate. A relative L2
residual is recorded for diagnostics only and is not an additional
acceptance criterion. The original elementwise thresholds were retained
throughout the campaign.

The passing results were added to a separate arXiv manuscript revision,
compiled on CPU-AMD job 127971, including an independent source-package
compile. The original manuscript and performance data are unchanged. This
development branch has not been committed, pushed or merged into main, and
the revised manuscript has not been submitted to arXiv.

For the current cluster qualification, run the exact test file inside a
CPU-AMD allocation using the registered `o2h` interpreter. Set
`O2_TR_SNAPSHOT` to this repository, `O2_TR_OUTPUT` to a fresh result
directory, `O2_TR_STAGE=qualification`, `CUDA_VISIBLE_DEVICES` to an empty
string, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, and the source `src/` on
`PYTHONPATH`. Use Python `-B` to prevent bytecode writes. The frozen campaign
driver records all environment settings and performs the same tests from an
isolated source snapshot; it is included in the revision's reproducibility
bundle.

Checkpoint support is through the original four products' `state_dict`.
Changing the time-sector convention or spatial layout requires a new model
configuration. Complex amplitudes and the Kramers relation `Theta**2=-I` are
outside this extension.
