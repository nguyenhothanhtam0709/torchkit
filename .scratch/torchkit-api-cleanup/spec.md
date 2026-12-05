# TorchKit API cleanup

Status: resolved

See the [decision log](map.md#decisions-so-far) for the final test results and ticket resolutions.

## Problem Statement

When I use TorchKit alongside PyTorch and Matplotlib, I want to know which library owns each API I call. TorchKit currently exposes Matplotlib's `pyplot` as `torchkit.plt`, and its implementation routes PyTorch operations through aliases inherited from D2L. I want to use the dependency APIs directly and keep TorchKit's training, device, and plotting utilities available through the package.

## Solution

Remove `torchkit.plt` and document direct imports from `matplotlib.pyplot`. Replace the internal tensor aliases with direct PyTorch calls. Use `tk` for the internal module reference at call sites that previously used `d2l` for TorchKit helpers. Expose TorchKit's `num_gpus()` helper alongside the existing device availability API. Preserve the behavior of `Classifier`, `Trainer`, `ProgressBoard`, and the plotting utilities.

## User Stories

1. As a TorchKit user, I want to import `pyplot` from Matplotlib, so that I can tell where the API is defined and documented.
2. As a TorchKit user, I want the package's public exports to consist of TorchKit utilities, so that I can identify what the package supports.
3. As a TorchKit contributor, I want internal tensor operations to use PyTorch directly, so that I can read their behavior at each call site.
4. As a TorchKit contributor, I want docstrings for wrappers touched by this cleanup to name the underlying library, so that I can find its documentation.
5. As a TorchKit contributor, I want the internal module reference to use the TorchKit name, so that I can identify calls to TorchKit helpers.
6. As a `Classifier` author working with multidimensional logits, I want the last dimension to remain the class axis, so that I can score predictions across all preceding dimensions.
7. As a `Classifier` author, I want averaged or flattened per-element accuracy and loss, so that I can choose between summary metrics and individual results.
8. As a `Classifier` author, I want accuracy to remain a `torch.float32` tensor, so that I can continue consuming it with the same dtype in either averaging mode.
9. As a `Classifier` author, I want `layer_summary` to continue reporting layer output shapes, so that I can inspect a network with a sample input.
10. As a PyTorch user, I want to call `tk.num_gpus()`, so that I can see how many devices are available on the backend that `Trainer` will select.
11. As a `Trainer` user, I want to keep using the `num_gpus` keyword, so that I can request GPU placement in existing training code.
12. As a `Trainer` user, I want both inputs and targets moved to the selected device, so that my `Module` can score each batch on that device.
13. As a `Trainer` user, I want training and validation to keep aggregating batch metrics by example count, so that epoch history remains comparable.
14. As a plotting user, I want `plot` to accept explicit axes and to use the current Matplotlib axes by default, so that I can compose plots with `pyplot`.
15. As a notebook user, I want TorchKit's figure sizing, SVG display, and log tick formatting to remain available, so that I can keep my current plotting workflow.
16. As a notebook user, I want `ProgressBoard` to redraw during training and keep its log tick labels, so that I can follow metrics on a logarithmic scale.
17. As a D2L notebook maintainer, I want `D2L_NB_CAPTURE=1` to continue publishing only the final figure, so that the notebook build captures the expected output.
18. As a headless training user, I want to disable `ProgressBoard` display while retaining metric history, so that I can inspect results from scripts.
19. As a maintainer, I want the new API decision linked from the resolved MVP spec, so that I can trace the change while retaining the original acceptance record.
20. As a contributor, I want the upstream revision, attribution, and license retained, so that I can trace code adapted from D2L.

## Implementation Decisions

- Remove `plt` from both the package namespace and `__all__`. Keep `pyplot` as `plt` inside the implementation module. Update the README and any current examples that import `plt` from TorchKit.
- Rename the implementation module's `sys.modules` self-reference from `d2l` to `tk`. Use `tk` where those call sites still refer to TorchKit helpers, including `Averager`, `as_metrics`, `gpu`, `num_gpus`, `ProgressBoard`, `use_svg_display`, and `set_log_ticks`.
- Remove the seven tensor aliases `randn`, `float32`, `reshape`, `to`, `argmax`, `astype`, and `reduce_mean`. Use PyTorch APIs and tensor methods directly. Name the underlying library in the docstrings of wrappers touched by the cleanup.
- Keep the `Classifier` method signatures. Flatten all dimensions before the class axis and flatten the targets in the same order. Cast predicted class indices to the target dtype before comparison and cast the result to `torch.float32`. Return a flattened vector or its mean according to `averaged`. Keep the existing PyTorch cross-entropy reductions and the layer summary output.
- Export `num_gpus` from the package and keep the `Trainer` constructor keyword of the same name. Count CUDA devices when CUDA is available, otherwise count Apple MPS devices when available, and return zero when neither is available. Keep the current device selection policy. When the `Trainer` selects a device, call each batch tensor's `to` method with the first selected device. Preserve caller-managed placement when the `Trainer` selects no device.
- Preserve training and validation metric normalization and example-weighted aggregation as the `Trainer` switches to the renamed reference. Preserve `ProgressBoard` creation in the `Trainer` constructor.
- Call Matplotlib directly for `pyplot.rcParams` and current axes. Keep `plot`, `use_svg_display`, `set_figsize`, `set_axes`, and `set_log_ticks` available from TorchKit. Preserve log tick formatting, SVG display, and `D2L_NB_CAPTURE` behavior.
- Retain the D2L attribution, pinned source revision, and license. Link the resolved MVP spec to a follow-up decision in its map, preserving original acceptance criteria and issue records.

## Testing Decisions

- Check observable outputs at existing entry points. Use package imports for export checks, the plotting functions and `ProgressBoard.show` for figure behavior, public `Classifier` methods for metric behavior, and `Trainer` for device selection and batch preparation.
- Check that `torchkit` has no `plt` attribute and `plt` is absent from `__all__`. In the existing explicit-axes plotting test, import `pyplot` from Matplotlib and keep the `figure.figsize` check.
- Add a `plot` case with omitted `axes` and check the plotted data on the current Matplotlib axes. Isolate and clean up the pyplot state used by the test.
- Add a `ProgressBoard.show` case with a logarithmic y-axis and verify a rendered major tick label, such as `2` for a suitable positive range. Reuse the notebook display test setup. Retain the existing live, capture, and headless checks.
- Add a `Classifier` case with three-dimensional logits and integer targets with both correct and incorrect predictions. Check the flattened accuracy values and `torch.float32` dtype, the flattened cross-entropy values, and the mean results in the default mode. Review the prediction cast to the target dtype in the implementation diff.
- Extend the existing mocked CUDA, MPS, and CPU device selection cases to assert the public `tk.num_gpus()` result. Add a `Trainer.prepare_batch` case with CPU features and targets and `meta` as the selected device. Check that both returned tensors are on `meta`. Keep the existing CPU and caller-managed MPS fit coverage.
- Run the full pytest suite after implementation. The reported baseline is 15 passed and 3 skipped with MPS unavailable. Real accelerator coverage depends on available hardware.

## Out of Scope

- Changes to device selection policy, multi-device training, or the caller-managed placement contract.
- New training, plotting, or checkpoint features and refactors unrelated to the API cleanup.
- Dependency, license, or packaging changes beyond the package exports described above.
- Edits to downstream projects or publication of a package release.

## Further Notes

- The dependency API rule is recorded in [AGENTS.md](../../AGENTS.md).
- The [MVP decision log](../torchkit-mvp-1/map.md#api-cleanup-follow-up) records which extraction decisions this work supersedes.
