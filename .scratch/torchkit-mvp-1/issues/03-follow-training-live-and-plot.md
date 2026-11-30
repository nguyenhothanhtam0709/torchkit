# 03: Follow training live and plot results

Type: implementation
Blocked by: 01

Status: ready-for-agent

A notebook user can follow metrics as `Trainer` fits a model and use the upstream plotting helpers to make a standalone plot. A script author can disable display while keeping metric history.

- [ ] Verify that `ProgressBoard`, `plt`, `plot`, `use_svg_display`, `set_log_ticks`, `set_figsize`, and `set_axes` are importable from the installed `torchkit` package.
- [ ] Exercise a training run with display enabled and verify that the notebook figure is published and updated with recorded metrics. Check visible figure behavior through the display and Matplotlib interfaces.
- [ ] Verify that public `plot` draws data on Matplotlib axes and applies the requested labels or scale. Document the upstream board display flag for headless runs and the existing D2L notebook capture behavior.
- [ ] The copied visualization definitions match the pinned D2L source verbatim, including the `plt` alias for `matplotlib.pyplot`.

[MVP 1 spec](../spec.md)
