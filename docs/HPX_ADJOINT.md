# HPX step 1: requested force adjoints

The forward formula, coefficients, parameters, normalization and full-parity
copy routing are unchanged. The first VJP now uses the gradients actually
requested by autograd. Frozen force inference no longer computes path-weight
gradients or allocates their edge partials; a single-input adjoint also avoids
the other input's output and arithmetic. An active weight still receives its
complete gradient. All-three-input training retains the original schedule.

`O2_FORCE_ADJOINT_POLICY=legacy` restores the preceding all-role calculation.
The default `auto` prunes unrequested roles. `O2_FORCE_ADJOINT_BLOCK=0` retains
the original input block; 64/128/256 are explicit experimental block choices
for the pruned route, with no automatic device/shape promotion. They change
launch geometry only. No performance qualification is implied by an override.

The role-aware VJP has a double-backward rule. It preserves the differentiable
reference expression used by the original higher-derivative route; this step
does not claim an accelerated mixed derivative. No active parameter is frozen,
and no tensor is detached to enable the pruning.

CPU and other dtype fallbacks remain the original algebra. CUDA FP32 VJPs
remain FP32. In an HPX mixed-precision model, FP64 geometry/radial calculations
surround these message operations, and energy output/reduction is FP64.
TF32, AMP and CUDA Graphs are not enabled.
