# 01: Remove the pyplot export

Type: implementation
Blocked by: None (can start immediately)
Status: resolved

## What to build

Users import `pyplot` directly from Matplotlib and continue to use TorchKit's plotting helpers and `ProgressBoard` through the package.

## Acceptance criteria

- [x] `torchkit` exposes no `plt` attribute and `plt` is absent from `__all__`. The README and any current examples point users to Matplotlib for `pyplot`.
- [x] The implementation module uses `tk` as its self-reference. Update the remaining `d2l`-qualified call sites as part of the rename, including those outside plotting. `pyplot` stays available internally for direct access to Matplotlib's `rcParams` and current axes.
- [x] The public plotting helpers remain usable. Docstrings of the plotting wrappers touched by this ticket name the libraries they wrap.
- [x] The explicit-axes test uses Matplotlib's `pyplot` and checks `figure.figsize`. A separate test verifies that `plot` draws the expected data on the current Matplotlib axes when `axes` is omitted.
- [x] A `ProgressBoard.show` test checks a major tick label on a logarithmic y-axis. Existing live, `D2L_NB_CAPTURE`, and headless tests continue to pass.
- [x] The README retains the pinned D2L source revision and attribution, and the upstream license stays intact.

## Answer

Commit `b9448ff` removed the package-level `plt` export, updated the README to import pyplot from Matplotlib, and renamed the implementation's self-reference to `tk`. Plotting tests cover explicit and current axes, logarithmic tick labels, and live, capture, and headless display. The README retains the pinned D2L attribution and the license is intact.

The plotting and classifier suites reported 9 passed and 1 skipped on integration commit `5cadb5f`.

[Parent spec](../spec.md)
