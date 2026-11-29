# TorchKit MVP 1

Status: ready-for-agent

## Problem Statement

I want to reuse the training utilities I rely on in D2L across my PyTorch projects. TorchKit currently contains documentation, so I have no installable package that lets me reuse D2L's model, data, and training workflow in a project such as `learn-ml`.

## Solution

Ship an installable `torchkit` package with the selected D2L training core. A user defines a `Module` and a `DataModule`, then calls `Trainer.fit(model, data)` to train, optionally validate, and track progress. A dedicated synthetic regression test verifies the workflow on CPU, and an installation smoke test verifies that the built wheel exposes the API.

## User Stories

1. As a PyTorch developer, I want to install TorchKit as a dependency, so that I can reuse the same training utilities across projects.
2. As a `learn-ml` maintainer, I want to pin a TorchKit Git revision or release tag, so that I can choose when to upgrade.
3. As a developer working on both repos, I want to install a local TorchKit checkout in editable mode, so that edits are available in the consuming project.
4. As a Python 3.12 user, I want to install and run TorchKit on my existing Python version, so that adding it fits my current projects.
5. As a TorchKit contributor, I want a default Python version and a committed development lockfile, so that I can reproduce the test environment.
6. As a TorchKit contributor, I want to build a standard wheel, so that I can verify the package that users will install.
7. As a PyTorch developer, I want `Module` to be a PyTorch `nn.Module`, so that I can use PyTorch layers and parameters directly.
8. As a model author, I want to save constructor hyperparameters with `save_hyperparameters()`, so that my model and training hooks can use their configuration.
9. As a model author, I want overridable training and validation steps, so that I can define how batches are scored.
10. As a model author, I want to return a batch loss or named batch metrics, so that I can report the quantities my model needs.
11. As a model author, I want the model to configure its optimizer and optionally its scheduler, so that training uses the model's chosen optimization policy.
12. As a model author using lazy PyTorch layers, I want the trainer to initialize them from a batch before configuring the optimizer, so that I can use the D2L setup workflow.
13. As a data author, I want `DataModule` to supply standard PyTorch data loaders for training and validation, so that I can reuse PyTorch datasets and samplers.
14. As a developer with in-memory tensors, I want the `DataModule` tensor-loader helper, so that I can construct batches with the same interface.
15. As a PyTorch developer, I want one `Trainer.fit(model, data)` call, so that I can run my model and data through the familiar D2L workflow.
16. As a PyTorch developer, I want validation to be optional, so that I can also fit a model with training data alone.
17. As a PyTorch developer, I want epoch metrics weighted by batch size, so that a short final batch contributes in proportion to its example count.
18. As a PyTorch developer, I want per-epoch metrics available in `trainer.history`, so that I can inspect training and validation after a run.
19. As a notebook user, I want `ProgressBoard` to update as training proceeds, so that I can follow the learning curves live.
20. As a script or test author, I want to disable live display, so that I can run the same training workflow headlessly.
21. As a TorchKit contributor, I want a dedicated synthetic regression integration test, so that I can confirm loss decreases and history is populated on CPU without a dataset download.
22. As a TorchKit contributor, I want attribution alongside adapted code, so that I can trace behavior back to the D2L source.

## Implementation Decisions

- Package TorchKit as `torchkit` with a source layout and the setuptools build backend. Use Python 3.12 as the minimum and default development interpreter, and use uv to manage the environment and commit the development lockfile.
- Declare PyTorch and the dependencies needed for the live `ProgressBoard` as runtime dependencies. Declare pytest as a development dependency. Set any minimum PyTorch version based on the versions verified during implementation.
- Expose `HyperParameters`, `Module`, `DataModule`, `Trainer`, and `ProgressBoard` from `torchkit`. Adapt the selected implementations so TorchKit runs independently of the `d2l` package. Preserve source attribution. [D2L PyTorch training core](https://github.com/smolix/d2l-neu/blob/main/d2l/torch.py#L21-L331)
- Preserve D2L's division of responsibilities. `Module` supplies `training_step`, `validation_step`, and `configure_optimizers`. `DataModule` exposes `train_dataloader` and `val_dataloader`, and provides `get_tensorloader` for tensors. `Trainer.fit(model, data)` uses those hooks. The default batch convention places the target last.
- Preserve the step output contract. A step returns a scalar loss tensor or a dictionary of batch-mean metrics containing `loss`. The trainer uses the training loss for backpropagation and records example-weighted epoch metrics under training and validation keys in `trainer.history`.
- Retain the trainer behaviors within the selected D2L core, including optional validation, evaluation, lazy model initialization before optimizer setup, optional gradient clipping, and per-batch stepping of a configured scheduler. Preserve the CPU and CUDA workflow of the source Trainer.
- Keep `ProgressBoard` integrated with `Trainer`. Live display is available during fitting, and disabling display preserves history collection for headless runs.
- Document downstream installation from a pinned Git revision or release tag and from an editable local checkout.

## Testing Decisions

- Use the public `Trainer.fit(model, data)` workflow as the main integration test seam. Import TorchKit's public API, define a small `Module` and `DataModule`, use CPU and fixed-seed synthetic regression data, and disable live display. Put the check in `tests/test_training_integration.py`.
- Assert observable behavior. The regression loss decreases across training, and `trainer.history` contains training and validation loss entries for the configured epochs. Avoid assertions on private helpers, plot rendering, or exact floating-point trajectories.
- Run the test suite on Python 3.12. Build the wheel, install it in a clean environment outside the source checkout, and smoke-test imports of the five public components. This verifies the distribution through the same installation boundary a downstream project uses.
- There is no existing TorchKit test suite. D2L's synthetic regression workflow is the reference for the integration test. [D2L synthetic regression data](https://github.com/smolix/d2l-neu/blob/main/d2l/torch.py#L174-L185)

## Out of Scope

- A drop-in replacement for the full `d2l` package, including its textbook models, dataset catalog, and chapter-specific utilities.
- Support for ML frameworks other than PyTorch.
- Publishing to a package index or creating a remote release tag as part of this spec. The downstream documentation can show how to use a tag once one exists.

## Further Notes

- Treat the upstream PyTorch source as the behavioral reference for the selected training components. The dedicated test contains the synthetic regression workflow. [D2L PyTorch source](https://github.com/smolix/d2l-neu/blob/main/d2l/torch.py)
