# TorchKit API cleanup

## Notes

- [Spec](spec.md)
- [01 Remove the pyplot export](issues/01-remove-pyplot-export.md)
- [02 Use PyTorch directly in Classifier](issues/02-use-pytorch-directly-in-classifier.md)
- [03 Expose GPU count and verify Trainer batch placement](issues/03-expose-gpu-count-and-verify-batch-placement.md)

## Decisions-so-far

- Ticket 01 owns the shared self-reference rename. Ticket 02 can remove the `Classifier` aliases independently. Ticket 03 uses the renamed reference to expose the device count while retaining the `Trainer` keyword.
- Run the full pytest suite after all three tickets are implemented. The reported baseline is 15 passed and 3 skipped with MPS unavailable.
- The package-level pyplot export is removed and the implementation uses `tk` as its self-reference. The plotting tests pass. [Ticket 01](issues/01-remove-pyplot-export.md)
- Classifier accuracy, loss, and layer summaries use PyTorch directly. The three-dimensional logits test verifies flattened and averaged scores. [Ticket 02](issues/02-use-pytorch-directly-in-classifier.md)
- TorchKit exposes `num_gpus()`, and the Trainer transfers each tensor to its first selected device with PyTorch. [Ticket 03](issues/03-expose-gpu-count-and-verify-batch-placement.md)
- The full pytest suite at integration commit `97917ab` passed all 24 tests with no skips. Apple MPS ran on hardware, and CUDA device selection and counts were tested with mocks.

## Fog

Training on CUDA hardware remains unverified.
