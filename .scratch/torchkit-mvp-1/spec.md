# TorchKit MVP 1

Status: resolved

See the [API cleanup follow-up](map.md#api-cleanup-follow-up) for the decisions that supersede parts of this extraction spec.

## Problem Statement

I want to reuse the D2L training utilities I rely on in my PyTorch projects, including future projects within `learn-ml`. I need a small installable package that keeps the upstream API and behavior and gives me a specific D2L revision to consult when I encounter a limitation.

## Solution

Ship `torchkit` as a standalone PyTorch library. A user installs it, imports it as `tk`, defines a `Module` or `Classifier` and a `DataModule`, and calls `Trainer.fit` to train, validate, and record metrics. Users can follow training live, plot results separately, and save and restore checkpoints. Verify training on CPU and Apple MPS, with MPS placement handled by the caller.

## User Stories

1. As a PyTorch developer, I want an installable TorchKit package, so that I can share training utilities across projects.
2. As a downstream developer, I want to pin a Git commit with `pip`, so that I can choose when my project upgrades TorchKit.
3. As a downstream developer, I want to install a local TorchKit checkout in editable mode, so that I can develop both projects together.
4. As a Python 3.13 user, I want to install TorchKit in my project environment, so that I can use the same Python version for development and training.
5. As a TorchKit contributor, I want a committed dependency lockfile, so that I can reproduce the development environment used for verification.
6. As a TorchKit user, I want the supported names available from `torchkit`, so that I can access them through a single import.
7. As a model author, I want `HyperParameters` to save constructor arguments, so that later hooks can read the model configuration.
8. As a D2L user, I want `add_to_class` available, so that I can register methods using the same decorator as upstream.
9. As a regression model author, I want a PyTorch `Module` with overridable training hooks, so that I can define my own network and loss.
10. As a classification model author, I want `Classifier` to report validation loss and accuracy, so that I can assess predictions on held-out examples.
11. As a data author, I want `DataModule` to supply training and validation loaders, so that I can control which examples each split contains.
12. As a data author with in-memory tensors, I want `DataModule.get_tensorloader` to accept indices, so that I can create separate loaders from aligned tensors.
13. As a model author, I want a step to return a loss or named batch metrics, so that I can report quantities beyond the training loss.
14. As a model author, I want the model to configure its optimizer and optional scheduler, so that I can control optimization through the upstream hooks.
15. As a user of lazy PyTorch layers, I want the upstream dry pass before optimizer setup, so that fitting can initialize their parameters.
16. As a PyTorch user, I want to train with optional validation, so that I can fit a model with training data alone when needed.
17. As a PyTorch user, I want to evaluate a model on a chosen split, so that I can obtain its aggregate metrics outside the fitting loop.
18. As a PyTorch user, I want epoch metrics weighted by example count, so that a short final batch contributes in proportion to its size.
19. As a PyTorch user, I want `Trainer.history` to retain training and validation metrics, so that I can inspect results after fitting.
20. As a notebook user, I want `ProgressBoard` to redraw while training proceeds, so that I can follow loss and accuracy as they change.
21. As a script author, I want to disable board display, so that I can collect metrics in a headless run.
22. As a notebook user, I want `plt` and the upstream plotting helpers, so that I can make standalone plots with familiar axes, figure, and SVG controls.
23. As a CPU user, I want training to work with the default device settings, so that I can run TorchKit on a machine with no accelerator.
24. As an Apple MPS user, I want to pass an MPS model and batches to the upstream `Trainer`, so that I can train on Apple hardware using caller-managed device placement.
25. As a CUDA user, I want the existing D2L device behavior, so that selected training utilities keep their upstream CUDA semantics.
26. As a PyTorch user, I want to save and load a checkpoint with model, optimizer, step, and RNG state, so that I can resume workflows supported by the upstream helpers.
27. As a TorchKit user, I want known upstream limitations documented, so that I can choose an appropriate device or checkpoint workflow.
28. As a contributor, I want the exact upstream revision, license, and copyright notices recorded, so that I can verify the extraction and its provenance.

## Implementation Decisions

- Keep selected D2L class and function definitions and retained alias assignments verbatim. Preserve upstream naming, signatures, style, and behavior. Limit surrounding changes to removing out-of-scope code, adjusting imports and dependencies, and adding package metadata, documentation, and tests.
- Keep the copied definitions in one implementation module named `core` with the original `d2l` self-reference to that module. The package initializer re-exports the supported API. The extracted package runs independently of the upstream `d2l` distribution.
- Export `HyperParameters`, `add_to_class`, `Module`, `Classifier`, `DataModule`, `Trainer`, `ProgressBoard`, `plt`, `plot`, `use_svg_display`, `set_log_ticks`, `set_figsize`, `set_axes`, `save_checkpoint`, and `load_checkpoint`.
- Retain `Averager`, `as_metrics`, `gpu`, `num_gpus`, and the tensor aliases `to`, `reshape`, `astype`, `argmax`, `float32`, `reduce_mean`, and `randn` as implementation dependencies for `Trainer` and `Classifier`.
- Use a source-layout package with Python `>=3.13`. Use setuptools as the build backend and `uv` with a committed lockfile for development. Support downstream installation with `pip`, including a pinned Git revision and a local editable checkout.
- Retain upstream NumPy and Matplotlib imports. Declare PyTorch, NumPy, Matplotlib, IPython, and `matplotlib-inline` as direct runtime dependencies. Resolve the latest compatible stable releases of PyTorch, NumPy, and Matplotlib for development and verification.
- Preserve the upstream batch convention of placing targets last. A training or validation step returns a scalar loss tensor or a dictionary of batch-mean metrics containing `loss`. Preserve example-weighted metrics, optional validation, and the scheduler, lazy initialization, gradient clipping, and evaluation behavior of the copied `Trainer`.
- Use the upstream CPU default. An MPS caller places the model and both training and validation batches on MPS and uses `Trainer` with `num_gpus=0`. Preserve upstream CUDA placement and cuDNN behavior.
- Preserve the `ProgressBoard` display flag and D2L notebook capture behavior. Document how to disable the board display for headless runs.
- Preserve checkpoint behavior, including CPU RNG state, optional CUDA RNG state, and the caller-supplied generator state. Document the scope of that behavior, including the upstream helpers' lack of automatic MPS RNG capture and device remapping.
- Copy the upstream MIT-0 sample-code license verbatim as the package license, preserve copyright notices, and record the D2L revision and attribution in the README. Retain the README's self-service install instructions for downstream projects.

## Testing Decisions

- Use the package entry point and `Trainer.fit` as the main integration seam. Run `pip install -e .` with Python 3.13 and check all top-level exports from outside the source checkout.
- Fit fixed-seed synthetic regression and classification models against separate training and validation examples. Run both workflows on CPU and real Apple MPS hardware, with the MPS caller supplying device-placed models and batches. Assert decreasing training loss, finite public metrics, and per-epoch history for both splits, including validation accuracy for `Classifier`. Smoke-test CUDA when hardware is available.
- Assert public outputs and visible figure behavior. Verify `ProgressBoard` display updates and standalone `plot` results with Matplotlib. Disable display through the upstream board flag for headless training tests.
- Exercise checkpointing through the exported save and load functions on CPU. Confirm a round-trip restores model and optimizer state, returns the saved step, and restores RNG state.
- Verify extraction provenance by comparing each copied definition and required alias assignment against the pinned source. Verify README attribution and confirm the distribution contains the verbatim sample-code license with upstream copyright notices.
- Use the earlier MVP branch's synthetic regression, metric history, and notebook display tests as prior art for observable assertions. The pinned D2L source defines the expected API and semantics for these tests.

## Out of Scope

- `ArrayData`, `Benchmark`, `peak_memory`, and the standalone device utilities `cpu`, `try_gpu`, and `try_all_gpus`.
- Concrete textbook models and datasets, dataset downloading and extraction, educational scratch implementations, and NLP and attention utilities.
- Additional ML frameworks, automatic MPS device placement, and new training, visualization, or checkpoint features.
- Upstream refactoring, optimizations, and bug fixes.
- Changes or test runs in downstream repositories, including adoption in `learn-ml`, and publication to a package index.

## Further Notes

- The source baseline is `smolix/d2l-neu` at `33a4ee1cf0441e10e7750ffbfda07981943ba5e0`. D2L applies its sample-code license to sample and reference code. [Pinned source](https://github.com/smolix/d2l-neu/blob/33a4ee1cf0441e10e7750ffbfda07981943ba5e0/d2l/torch.py) · [Upstream license declaration](https://github.com/smolix/d2l-neu/blob/33a4ee1cf0441e10e7750ffbfda07981943ba5e0/index.md#L533) · [MIT-0 sample-code license](https://github.com/smolix/d2l-neu/blob/33a4ee1cf0441e10e7750ffbfda07981943ba5e0/LICENSE-SAMPLECODE)
- [MVP 1 decision log](map.md)
