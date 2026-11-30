# 05: Verify training on Apple MPS

Type: implementation
Blocked by: 02

Status: ready-for-agent

An Apple MPS user can place a model and batches on MPS and fit and validate using the same public TorchKit workflow exercised on CPU.

- [ ] Run the fixed-seed regression and classification workflows on real Apple MPS hardware. Place each model and its training and validation batches on MPS in the caller and use the unchanged `Trainer` with `num_gpus=0`.
- [ ] Verify decreasing training loss, finite metrics, and per-epoch training and held-out validation history, including validation accuracy for `Classifier`. Keep the CPU runs as the baseline.
- [ ] Document caller-managed placement for MPS and the upstream CPU and CUDA behavior. Run a CUDA smoke test when suitable hardware is available and record whether it ran.

[MVP 1 spec](../spec.md)
