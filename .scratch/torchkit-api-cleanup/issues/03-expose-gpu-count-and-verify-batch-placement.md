# 03: Expose GPU count and verify Trainer batch placement

Type: implementation
Blocked by: 01
Status: resolved

## What to build

Users can query the available GPU count from TorchKit and continue to use `Trainer(num_gpus=...)` to place their model and batches on the selected device.

## Acceptance criteria

- [x] `num_gpus` is available in the package namespace and `__all__`. The README documents that it counts devices on the available backend with CUDA preferred over Apple MPS and returns zero when neither is available. The helper docstring names PyTorch.
- [x] `Trainer` uses the `tk` self-reference from ticket 01 to call the helper while retaining the `num_gpus` constructor keyword. Existing device selection, `ProgressBoard` creation, and example-weighted training and validation metrics are preserved.
- [x] `Trainer.prepare_batch` uses each tensor's PyTorch `to` method to move inputs and targets to the first selected device. Remove the `to` alias. With no selected device, caller-managed placement continues to work.
- [x] The existing mocked CUDA, MPS, and CPU device cases also verify `tk.num_gpus()`. A `prepare_batch` case starts with CPU features and targets and verifies that both returned tensors are on the selected `meta` device.
- [x] Existing CPU and caller-managed MPS fit checks continue to pass on the available devices.

## Answer

Commit `a9fffe8` exported `tk.num_gpus()` and switched batch placement to PyTorch's tensor method. The tests verify backend counts with mocked devices and movement of CPU features and targets to the first selected device using `meta`. Commit `97917ab` documented the PyTorch batch placement. The final suite passed the CPU and caller-managed Apple MPS fit checks.

[Parent spec](../spec.md) · [Blocker 01](01-remove-pyplot-export.md)
