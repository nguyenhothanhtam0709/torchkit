# 05: Verify training on Apple MPS

Type: implementation
Blocked by: 02

Status: resolved

An Apple MPS user can place a model and batches on MPS and fit and validate using the same public TorchKit workflow exercised on CPU.

- [x] Run the fixed-seed regression and classification workflows on real Apple MPS hardware. Place each model and its training and validation batches on MPS in the caller and use the unchanged `Trainer` with `num_gpus=0`.
- [x] Verify decreasing training loss, finite metrics, and per-epoch training and held-out validation history, including validation accuracy for `Classifier`. Keep the CPU runs as the baseline.
- [x] Document caller-managed placement for MPS and the upstream CPU and CUDA behavior. Run a CUDA smoke test when suitable hardware is available and record whether it ran.

[MVP 1 spec](../spec.md)

## Answer

Verified both training workflows on CPU and Apple MPS on an Apple M4 Pro with Python 3.13.2 and PyTorch 2.15.0. The full suite passed all nine tests, including decreasing training loss, finite metrics, and complete held-out history on both devices. The CUDA smoke test was skipped because this host reported zero CUDA devices.
