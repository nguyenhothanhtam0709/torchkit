# 03: Fit models with D2L's training options

**What to build:** A developer can fit a `Module` with lazy layers, an optional per-batch scheduler, gradient clipping, and D2L's CPU or CUDA device behavior through the existing `Trainer.fit` workflow.

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] A `Module` with lazy parameters can fit. The `Trainer` initializes the model on a prepared batch before calling `configure_optimizers`.
- [ ] A `Module` can configure an optimizer alone or an optimizer and scheduler. A configured scheduler steps once per training batch after the optimizer.
- [ ] When gradient clipping is enabled, the `Trainer` clips gradients before the optimizer update.
- [ ] Fitting uses CPU by default and follows D2L's device selection when CUDA is requested, including CPU fallback when CUDA is unavailable.
- [ ] Verify the options through the public fit workflow. Exercise the CUDA path where hardware is available.
