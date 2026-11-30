# 01: Install TorchKit and fit CPU regression

Type: implementation
Blocked by: None (can start immediately)

Status: resolved

A developer can install TorchKit, define a `Module` and a `DataModule`, and call `Trainer.fit` on synthetic CPU data to collect training and held-out validation metrics.

- [x] A Python 3.13 environment can install TorchKit with `pip install -e .`. Verify from outside the checkout that `HyperParameters`, `add_to_class`, `Module`, `DataModule`, and `Trainer` are importable from `torchkit` without installing D2L.
- [x] Setuptools builds the source-layout package with Python `>=3.13`. A committed uv lockfile resolves the latest compatible stable PyTorch, NumPy, and Matplotlib releases for development and verification. The declared runtime dependencies also include IPython and `matplotlib-inline`.
- [x] A fixed-seed CPU regression test uses the installed public API, a `Module`, and a `DataModule` with distinct training and validation indices. Verify finite metrics, decreasing training loss, and one history entry per epoch for each split with board display disabled.
- [x] `Trainer` uses the upstream `ProgressBoard` and its required helpers and preserves the upstream step contract, example weighting, evaluation, optional validation, scheduler, lazy initialization, gradient clipping, and device behavior.
- [x] The upstream `add_to_class` decorator is usable from the package API. The copied definitions, internal helpers, and aliases match the pinned D2L source verbatim and retain its module self-reference.
- [x] The distribution contains the verbatim MIT-0 sample-code license and upstream copyright notices. The README identifies the pinned D2L revision and retains pinned Git and editable install instructions for downstream users.

[MVP 1 spec](../spec.md)

## Answer

Shipped the Python 3.13 source-layout package and verified CPU regression through the editable installation. The selected D2L definitions and aliases matched the pinned source, and the wheel and source distribution contained the verbatim MIT-0 license.
