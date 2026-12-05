# 07: Select a device outside Trainer with try_gpu

Type: implementation
Blocked by: None
Status: ready-for-agent

## What to build

Choose an accelerator by index for standalone PyTorch code and fall back to CPU when the requested index is unavailable on the selected backend.

## Acceptance criteria

- [ ] `try_gpu(i=0)` is available from `torchkit` and included in `__all__`. It uses the existing `num_gpus()` and `gpu(i)` helpers so that CUDA takes precedence over MPS.
- [ ] An index beyond the count on the selected backend returns `torch.device('cpu')`. Document `i` as a nonnegative integer and preserve D2L's branch for negative indices.
- [ ] Mocked device-selection tests cover CUDA and MPS together, MPS alone, CPU fallback, and out-of-range indices, including when a lower-priority backend is available.
- The adaptation credits the pinned D2L revision and uses direct dependency APIs, with the underlying library named in the docstring where applicable.

[Parent spec](../spec.md)
