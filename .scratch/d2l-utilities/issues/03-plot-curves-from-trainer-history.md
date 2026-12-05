# 03: Plot repeated runs with plot_curves

Type: implementation
Blocked by: None
Status: resolved

## What to build

Summarize the per-epoch numbers from one or more `Trainer.history` runs on the current Matplotlib axes.

## Acceptance criteria

- [x] `plot_curves` is available from `torchkit` and included in `__all__`, with the pinned D2L signature and defaults.
- [x] Preserve the median, the default min–max band, the optional interquartile band, moving-average alignment, x positions, reference line, and axis options. A single run has no band. The function draws on the current axes and returns `None`.
- [x] A public plotting test uses known per-run values to verify the median line and both min–max bounds on the current axes. Isolate and clean up Matplotlib state.
- The adaptation credits the pinned D2L revision and uses direct dependency APIs, with the underlying library named in the docstring where applicable.

## Answer

Commit `28dbd7b` added and exported `plot_curves`. Three public plotting tests verify the median, min–max and interquartile bands, smoothing alignment, and axis options. The ticket suite reported 24 passed and 3 MPS skips in the sandbox.

[Parent spec](../spec.md)
