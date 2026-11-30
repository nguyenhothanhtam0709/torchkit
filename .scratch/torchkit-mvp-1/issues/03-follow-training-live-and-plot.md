# 03: Follow training live and plot results

Type: implementation
Blocked by: 01

Status: resolved

A notebook user can follow metrics as `Trainer` fits a model and use the upstream plotting helpers to make a standalone plot. A script author can disable display while keeping metric history.

- [x] Verify that `ProgressBoard`, `plt`, `plot`, `use_svg_display`, `set_log_ticks`, `set_figsize`, and `set_axes` are importable from the installed `torchkit` package.
- [x] Exercise a training run with display enabled and verify that the notebook figure is published and updated with recorded metrics. Check visible figure behavior through the display and Matplotlib interfaces.
- [x] Verify that public `plot` draws data on Matplotlib axes and applies the requested labels or scale. Document the upstream board display flag for headless runs and the existing D2L notebook capture behavior.
- [x] The copied visualization definitions match the pinned D2L source verbatim, including the `plt` alias for `matplotlib.pyplot`.

[MVP 1 spec](../spec.md)

## Answer

Verified live SVG publication and updates, D2L capture mode, headless history, and standalone Matplotlib plotting through the public API. The plotting definitions and pyplot import matched the pinned source.
