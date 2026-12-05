# TorchKit API cleanup

## Notes

- [Spec](spec.md)
- [01 Remove the pyplot export](issues/01-remove-pyplot-export.md)
- [02 Use PyTorch directly in Classifier](issues/02-use-pytorch-directly-in-classifier.md)
- [03 Expose GPU count and verify Trainer batch placement](issues/03-expose-gpu-count-and-verify-batch-placement.md), unblocked.

## Decisions-so-far

- Ticket 01 owns the shared self-reference rename. Ticket 02 can remove the `Classifier` aliases independently. Ticket 03 uses the renamed reference to expose the device count while retaining the `Trainer` keyword.
- Run the full pytest suite after all three tickets are implemented. The reported baseline is 15 passed and 3 skipped with MPS unavailable.
- The package-level pyplot export is removed and the implementation uses `tk` as its self-reference. The plotting tests pass. [Ticket 01](issues/01-remove-pyplot-export.md)

## Fog

Real accelerator coverage depends on the available hardware.
