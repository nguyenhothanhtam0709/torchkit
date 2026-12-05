# D2L utilities for TorchKit

## Notes

- [Spec](spec.md)

## Decisions-so-far

- Synthetic regression data follows the pinned D2L draw order on the weights’ device. [01 Generate regression data with synthetic_data](issues/01-generate-synthetic-regression-data.md)
- SyntheticRegressionData supplies shuffled training batches and ordered validation batches. [02 Fit a Module with SyntheticRegressionData](issues/02-fit-with-synthetic-regression-data.md)
- Repeated runs can be summarized on the current Matplotlib axes. [03 Plot repeated runs with plot_curves](issues/03-plot-curves-from-trainer-history.md)
- Precomputed intervals support bands and error bars with the pinned D2L axis behavior. [04 Plot precomputed bounds with plot_intervals](issues/04-plot-precomputed-intervals.md)
- Image grids accept PyTorch tensors on CPU and MPS and return flat Matplotlib axes. [05 Show image grids on CPU and MPS](issues/05-show-images-on-cpu-and-mps.md)
- Checkpoints restore the MPS random stream when a saved state is present. [06 Restore MPS RNG from a checkpoint](issues/06-restore-mps-rng-from-checkpoints.md)
- Standalone device selection reuses TorchKit’s CUDA, MPS, and CPU policy. [07 Select a device outside Trainer with try_gpu](issues/07-select-device-with-try-gpu.md)
- Classifier layer summaries support caller-specified input devices. [08 Choose the Classifier layer summary input device](issues/08-choose-layer-summary-input-device.md)
- The README documents the Trainer’s existing minibatch scheduler cadence and credits the pinned D2L revision. [09 Document Trainer scheduler stepping per minibatch](issues/09-document-scheduler-minibatch-stepping.md)

- The spec review found no gaps. Commit `9528247` addressed three code clarity findings from the standards review.
- At `9528247`, all 57 tests passed, including CPU and real Apple MPS coverage.

## Fog

CUDA device selection was verified with mocks. CUDA hardware was unavailable.
