# 02: Fit a Module with SyntheticRegressionData

Type: implementation
Blocked by: 01
Status: ready-for-agent

## What to build

Fit a linear regression `Module` through `Trainer` using a public `DataModule` that creates distinct training and validation splits.

## Acceptance criteria

- [ ] `SyntheticRegressionData(w, b, noise=0.01, num_train=1000, num_val=1000, batch_size=32)` is available from `torchkit` and included in `__all__`.
- [ ] The `DataModule` generates `X` and `y` once with `synthetic_data`, then uses the existing tensor loader to serve the first `num_train` examples as shuffled training batches and the remaining examples as ordered validation batches.
- [ ] The CPU/MPS `Trainer` integration uses the public class with zero noise, a 96/32 split, batch size 16, and test-controlled seeding. Check placement, finite per-epoch losses, and loss improvement.
- [ ] Loader coverage checks both split slices, training shuffle, and validation order. Separate `ArrayData` coverage verifies that both of its loaders use the same supplied arrays and that validation retains their order. Preserve existing `ProgressBoard` integration coverage.
- The adaptation credits the pinned D2L revision and uses direct dependency APIs, with the underlying library named in the docstring where applicable.

[Parent spec](../spec.md) · [Blocker 01](01-generate-synthetic-regression-data.md)
