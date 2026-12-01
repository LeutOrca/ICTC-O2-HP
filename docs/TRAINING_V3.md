# Live complete radial networks for EquiformerV3

```python
plan = prepare_v3_training(model, batch)
output = plan(batch)          # original energy gradient produces forces/stress
loss = original_loss(output, batch)
original_trainer._backward(loss)  # original clip, AdamW and EMA
plan.release()               # after the complete force-loss backward
original_scheduler.step()
plan.close()
```

All parameters remain owned by the original model. Each radial invocation
rebuilds FP64 value/slope/curvature coefficients through the full original
Linear/LayerNorm/SiLU network and both endpoint embeddings. Parameter casts
remain differentiable. Recomputing checkpointed blocks runs this same code;
there is no detached coefficient cache or training surrogate.

CUDA lookup, the full coefficient/radius VJP and their mixed adjoint use Triton.
The mixed adjoint includes derivatives with respect to the output cotangent,
which are required to train through F=-grad(E). Derivatives beyond that route
retain a differentiable Torch fallback. Complete native FP64 radial evaluation
handles rows outside the table domain. Message outputs and original parameters
are FP32; geometry, fitting, coefficients and polynomial intermediates are FP64.

The plan keeps one outstanding geometry graph because native checkpoint
recomputation needs it during backward. Call release() after each complete
backward, then start the next forward. Calling forward twice without releasing
raises an error. A fresh graph/topology needs a new plan; parameter updates
need no special invalidation because coefficients are always rebuilt.

This API does not create a loss or optimizer and does not change the native
clip/EMA/scheduler/RNG policy. Numerical training qualification and final
speed/allocated/reserved measurements require their separate recorded checks.
