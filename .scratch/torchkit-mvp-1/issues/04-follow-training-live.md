# 04: Follow training live with ProgressBoard

**What to build:** A notebook user can see training and validation curves update during fitting. A script or test can disable live display and still collect epoch history.

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] `ProgressBoard` is importable from `torchkit`, and the package declares the runtime dependencies needed for live display.
- [ ] `Trainer.fit` resets the board for a new run and updates it as epoch metrics arrive, including validation when it is configured.
- [ ] With display disabled, the dedicated CPU regression test completes headlessly and still verifies the recorded history.
- [ ] Verify the visible updates in a notebook or through the public display behavior, without asserting plot rendering details.
