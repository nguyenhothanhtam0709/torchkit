# D2L utilities for TorchKit

Status: resolved

The [decision log](map.md#decisions-so-far) records all nine ticket resolutions and final verification.

## Problem Statement

I want to reuse a small set of D2L utilities in PyTorch projects on CPU and Apple MPS. TorchKit can already train a `Module` and record its metrics, but I still need to assemble synthetic regression data, summarize repeated runs, display images, and select an accelerator in standalone code. Checkpoints restore model and optimizer state on MPS, but they cannot reproduce the next MPS random draw. A `Classifier` already on MPS also needs a way to generate its layer-summary input there.

## Solution

Expose `synthetic_data`, `SyntheticRegressionData`, `plot_curves`, `plot_intervals`, `show_images`, and `try_gpu` from the `torchkit` package. Preserve their pinned D2L signatures, defaults, and algorithms, with the specified device adaptations and single-image grid fix. Add MPS RNG state to existing checkpoint helpers, and let callers choose the input device for `Classifier.layer_summary`.

## User Stories

1. As a PyTorch developer, I want to generate linear regression features and targets from weights and a bias, so that I can test a model on data with a known relationship.
2. As a regression experiment author, I want to control the noise level, so that I can test both exact targets and noisy observations.
3. As a D2L user, I want seeded CPU calls to draw features and noise in upstream order, so that I can reproduce D2L results.
4. As an MPS user, I want features and targets generated on the weights' device, so that I can use MPS weights directly.
5. As a `Trainer` user, I want a ready-to-use regression `DataModule`, so that I can fit a `Module` with minimal setup.
6. As a regression experiment author, I want configurable training and validation sizes and batch size, so that I can choose how many examples each stage sees.
7. As a regression experiment author, I want disjoint split slices, shuffled training batches, and ordered validation batches, so that I can train and evaluate on the intended examples.
8. As an `ArrayData` user, I want both loaders to continue reading the arrays I supplied, so that existing callers keep their data contract.
9. As a `Trainer` user, I want to pass histories from repeated runs to `plot_curves`, so that I can compare typical loss and its spread at each epoch.
10. As a plotting user, I want a median and a min–max or interquartile band, so that I can choose how to show variation across runs.
11. As a plotting user, I want D2L's moving average, optional x coordinates, scales, and reference line, so that I can keep the same plotting calls.
12. As a researcher, I want to plot estimates with bounds I already computed, so that I can present them as error bars or a band.
13. As a notebook author, I want `plot_intervals` to accept and return Matplotlib axes, so that I can compose it with other panels.
14. As a notebook author, I want to show a grid of images and get the axes back, so that I can customize the rendered figure.
15. As a notebook author, I want a one-image grid to work, so that I can use the same API for a single example.
16. As an MPS user, I want to pass an image tensor directly to `show_images`, so that I can inspect it without a separate conversion call.
17. As a PyTorch developer working outside `Trainer`, I want to select a device by accelerator index, so that I can place my own model and tensors.
18. As a developer running on different machines, I want `try_gpu` to prefer CUDA, then MPS, with a CPU fallback for unavailable indices, so that one script can run across those environments.
19. As a `Classifier` author, I want to choose the layer-summary input device, so that I can inspect a model already on MPS.
20. As an existing `Classifier` user, I want the same summary call and output, so that my current code still works.
21. As an MPS training user, I want a checkpoint load to reproduce the next MPS random draw, so that I can restore the saved random stream along with the model and optimizer.
22. As an existing checkpoint user, I want files without MPS RNG state to remain readable, so that I can restore older runs.
23. As a checkpoint user switching devices, I want the documented CPU deserialization workflow, so that I can load state onto a model and optimizer on the destination device.
24. As a `Trainer` user configuring a scheduler, I want its stepping frequency documented, so that I can pick a schedule that matches minibatch updates.
25. As a TorchKit contributor, I want direct dependency calls and source attribution, so that I can trace each behavior to PyTorch, NumPy, Matplotlib, or the pinned D2L revision.

## Implementation Decisions

- Export the six new TorchKit names through the package namespace and `__all__`. Use PyTorch, NumPy, and Matplotlib APIs directly for dependency operations. Reuse existing TorchKit helpers where applicable. Name the underlying library in wrapper docstrings and retain D2L attribution.
- Keep `synthetic_data(w, b, noise, n)`. Draw standard-normal features of shape `(n, len(w))`, then draw noise of shape `(n, 1)` and scale it by `noise`, including when `noise=0`. Return the features and the product with `w` reshaped into a column, plus `b` and the scaled noise. Use `w.device` for both draws, preserving PyTorch's default dtype behavior and upstream RNG semantics.
- Keep `SyntheticRegressionData(w, b, noise=0.01, num_train=1000, num_val=1000, batch_size=32)` as a `DataModule`. Generate `num_train + num_val` examples once and expose the resulting `X` and `y`. Use the first `num_train` examples for training and the remainder for validation. Reuse `get_tensorloader` for both slices. Training shuffles and validation preserves order. `ArrayData` retains its shared-array loader behavior.
- Keep `plot_curves(curves, xlabel, ylabel, smooth=1, reference=None, ylim=None, x=None, xscale='linear', yscale='linear', band='range')`. Each named series accepts one run or a rectangular set of runs. Smooth each run before aggregation when requested, positioning a full window at its last step. Plot the median and, for multiple runs, the min–max or interquartile band. Draw on the current Matplotlib axes and return `None`. Histories supply per-epoch numbers directly. Callers with raw MPS tensors can convert them to CPU NumPy arrays before calling the statistical plotting helpers.
- Keep `plot_intervals(x, series, xlabel, ylabel, *, kind='errorbar', reference=None, xscale='linear', axes=None, marks=None)`. Accept each named series as `(mean, lo, hi)` and preserve D2L's input validation, categorical and logarithmic axes, series offsets, marks, and reference line. Use the supplied axes or the current Matplotlib axes and return the axes.
- Keep `show_images(imgs, num_rows, num_cols, titles=None, scale=1.5, cmap=None, vmin=None, vmax=None)`. Preserve D2L's grid order, titles, color options, and image layouts accepted by Matplotlib. Translate the D2L tensor alias to PyTorch's `detach().cpu().numpy()` and preserve Matplotlib-compatible inputs. Set `squeeze=False` when creating the subplots, then flatten the axes as upstream does, so that a `1×1` grid also returns a flat axes array.
- Keep `try_gpu(i=0)` and use the existing `num_gpus()` and `gpu(i)` helpers. CUDA takes precedence over MPS. An index beyond the available devices on the selected backend yields `torch.device('cpu')`. Document `i` as a nonnegative integer and retain the upstream branch for negative values.
- Extend the existing method to `Classifier.layer_summary(X_shape, *, device=None)`. Pass `device` to `torch.randn` and preserve the per-layer names and shapes printed by the method. The omitted argument uses PyTorch's default device as before.
- Preserve both checkpoint signatures and existing keys. On save, include `mps_rng` when MPS is available, following the `cuda_rng` pattern. On load, restore it only when the backend is available and the key exists. A missing key leaves the MPS RNG unchanged. Continue to return the checkpoint dictionary. For cross-device restores, retain the documented flow of loading through CPU with PyTorch and applying the saved state to the destination model and optimizer.
- In the README, document that `Trainer` calls `scheduler.step()` after each minibatch's `optimizer.step()` when an optimizer and scheduler are configured.

## Testing Decisions

- Exercise the package exports and existing public entry points. Assert returned tensors, emitted batches, Matplotlib artists, printed layer shapes, public device values, and checkpoint replay. Reuse the existing CPU/MPS fixture, notebook plotting setup, mocked device-selection cases, and checkpoint integration pattern. Clean up plot and RNG state after tests.
- Call public `synthetic_data` with `noise=0` on CPU and MPS. Verify feature and target shapes, both output devices, and the expected regression formula. Add a separate CPU case with `noise > 0`. Isolate the CPU RNG, seed it to compute expected features followed by expected noise, reset it to the same seed, and compare both returned tensors.
- Use public `SyntheticRegressionData` in the regression fit test with zero noise, a 96/32 split, and batch size 16. Retain deterministic setup through test-controlled seeding and check the effective device, finite epoch losses, and loss improvement. Check the loaders against their expected slices, including train shuffling and validation order. Keep separate `ArrayData` coverage for both loaders using the same supplied arrays, with validation retaining the original order.
- Call `plot_curves` with known per-run values. Assert the median line and both min–max bounds on the current axes. Call `plot_intervals` with known estimates and bounds for `errorbar` and `band`, and verify the plotted values and returned axes. Call `show_images` with a CPU or MPS tensor in a `1×1` grid and check the sole axes and image. Use a `1×2` grid to verify image order.
- Check `try_gpu` with mocked CUDA and MPS availability and counts. Cover simultaneous availability, MPS alone, CPU fallback, and an index beyond the count, including when a lower-priority backend is available.
- Check the original `layer_summary(X_shape)` call on CPU. With an explicit device on CPU and MPS, observe the input device at the first layer and capture the printed layer names and shapes.
- Retain the existing CPU checkpoint round trip. On MPS, save and restore a model with SGD momentum and check model state, optimizer state, the saved step, and the exact next MPS random draw. Load an old-format checkpoint without `mps_rng` on MPS and check that saved state is restored and the MPS RNG state is untouched.
- Run the full test suite after implementation. Use the existing availability skip for tests requiring real MPS hardware.

## Out of Scope

- A `map_location` option on `load_checkpoint` and automatic continuation of `Trainer.fit()` from a checkpoint, including scheduler state and loader position.
- Changes to `Trainer` or `Benchmark` behavior, automatic device inference in `layer_summary`, and new scheduler stepping modes.
- `peak_memory`, whose upstream implementation measures peak CUDA allocator usage.
- General upstream fixes beyond `show_images` for `1×1`, including handling a smoothing window longer than the series in `plot_curves` and changing the behavior of negative `try_gpu` indices.
- Other D2L utilities, dependency changes, and support for other ML frameworks.

## Further Notes

- The extraction reference is [D2L's PyTorch implementation at `64265ece85966d3ace14b889cbb42cc9c0ab0cca`](https://github.com/smolix/d2l-neu/blob/64265ece85966d3ace14b889cbb42cc9c0ab0cca/d2l/torch.py). Credit this revision for the new adaptations and retain the existing attribution for earlier extracts.
- The device and checkpoint experiments are recorded in the [TorchKit–D2L comparison](../../docs/research/d2l-utilities.md). Direct deserialization of all checkpoint tensors onto MPS also moves `cpu_rng`, which the CPU RNG setter cannot restore from there.
