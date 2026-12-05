# TorchKit MVP 1 extraction

## Notes

Scope and release checks approved.

## Decisions-so-far

- Copy selected D2L definitions verbatim, including their names, signatures, and behavior. Remove unrelated upstream code and adjust imports and package dependencies as needed. Add packaging metadata, documentation, and tests outside the copied definitions. Document upstream bugs and limitations.
- Set the minimum supported Python version to `>=3.13`. Use the latest stable releases of PyTorch, NumPy, and Matplotlib compatible with the supported environment when preparing MVP 1.
- Include the upstream `save_checkpoint` and `load_checkpoint` helpers. Verify a checkpoint round-trip as part of MVP 1 acceptance.
- Defer `Benchmark` and `peak_memory` until a concrete profiling use case arises.
- Defer `ArrayData`. Use `DataModule.get_tensorloader` with separate training and validation indices in acceptance tests.
- Keep the upstream `matplotlib.pyplot` import under the name `plt`.
- Include `ProgressBoard` and `plot`, with their upstream helpers `use_svg_display`, `set_log_ticks`, `set_figsize`, and `set_axes`.
- Keep copied definitions together in `src/torchkit/core.py` with the original `d2l = sys.modules[__name__]` assignment. Re-export the public API from `src/torchkit/__init__.py`.
- Retain `to`, `reshape`, `astype`, `argmax`, `float32`, `reduce_mean`, and `randn` in `core.py` for `Trainer` and `Classifier`. Omit tensor aliases from the package exports.
- Export `HyperParameters`, `add_to_class`, `Module`, `Classifier`, `DataModule`, `Trainer`, `ProgressBoard`, `plt`, `plot`, `use_svg_display`, `set_log_ticks`, `set_figsize`, `set_axes`, `save_checkpoint`, and `load_checkpoint` from `torchkit`.
- Keep `Averager`, `as_metrics`, `gpu`, and `num_gpus` in `core.py` for `Trainer`. Defer `cpu`, `try_gpu`, and `try_all_gpus`.
- Retain the upstream `import numpy as np`. Declare `torch`, `numpy`, `matplotlib`, `ipython`, and `matplotlib-inline` as direct runtime dependencies.
- Use D2L's `smolix/d2l-neu` revision `33a4ee1cf0441e10e7750ffbfda07981943ba5e0` as the source baseline. Upstream assigns sample and reference code to `LICENSE-SAMPLECODE` (MIT-0). Copy it verbatim as `LICENSE`, retain copyright notices, and link to the source revision in the README.
- Preserve the upstream CPU default, CUDA and cuDNN behavior in `Trainer`, CUDA RNG handling in checkpoints, and `D2L_NB_CAPTURE` handling in `ProgressBoard`. Document these behaviors against the pinned source.
- Require CPU and Apple MPS training verification. For MPS, callers place the model and both training and validation batches on `mps` and use the unchanged `Trainer` with `num_gpus=0`.
- [01 Install TorchKit and fit CPU regression](issues/01-fit-synthetic-regression.md) — Shipped the Python 3.13 source-layout package and verified CPU regression through the editable installation.
- [02 Fit and validate a Classifier](issues/02-fit-and-validate-classifier.md) — Verified CPU classification with decreasing training loss and finite training loss, held-out loss, and held-out accuracy for all five epochs.
- [03 Follow training live and plot results](issues/03-follow-training-live-and-plot.md) — Verified live SVG publication and updates, D2L capture mode, headless history, and standalone Matplotlib plotting through the public API.
- [04 Save and restore a training checkpoint](issues/04-save-and-restore-checkpoint.md) — Verified CPU checkpoint restoration of model weights, optimizer state, saved step, and both CPU and caller-supplied generator sequences.
- [05 Verify training on Apple MPS](issues/05-verify-training-on-apple-mps.md) — Verified both training workflows on CPU and Apple MPS on an Apple M4 Pro with Python 3.13.2 and PyTorch 2.15.0.

## Release checks

- Run `pip install -e .` on Python 3.13 and smoke-test every agreed top-level export from outside the checkout.
- Fit fixed-seed synthetic regression and classification tasks with held-out validation on CPU and on real MPS hardware. Check training and validation history, finite metrics, and that training loss decreases. Run a CUDA smoke test when hardware is available.
- Check `ProgressBoard` updates and standalone `plot` behavior with Matplotlib. Use `trainer.board.display = False` for headless training tests.
- Round-trip a checkpoint on CPU and verify model, optimizer, step, and RNG state. Document that the upstream helpers save CPU and optional CUDA RNG state.
- Compare every copied definition and required tensor alias against the pinned D2L source. Verify the README attribution, upstream copyright notices, and the verbatim `LICENSE-SAMPLECODE` in the distribution.

## Fog

CUDA hardware was unavailable for the smoke test in this environment.

## API cleanup follow-up

The [TorchKit API cleanup spec](../torchkit-api-cleanup/spec.md) supersedes the MVP decisions to export `plt`, retain the `d2l` self-reference and seven tensor aliases, and keep `num_gpus` internal. The follow-up removes the `plt` export and tensor aliases, uses `tk` for the implementation module self-reference, and exports TorchKit's `num_gpus` helper. D2L attribution and `D2L_NB_CAPTURE` remain part of the project.
