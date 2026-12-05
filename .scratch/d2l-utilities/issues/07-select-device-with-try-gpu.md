# 07: Select a device outside Trainer with try_gpu

Type: implementation
Blocked by: None
Status: resolved

## What to build

Choose an accelerator by index for standalone PyTorch code and fall back to CPU when the requested index is unavailable on the selected backend.

## Acceptance criteria

- [x] `try_gpu(i=0)` is available from `torchkit` and included in `__all__`. It uses the existing `num_gpus()` and `gpu(i)` helpers so that CUDA takes precedence over MPS.
- [x] An index beyond the count on the selected backend returns `torch.device('cpu')`. Document `i` as a nonnegative integer and preserve D2L's branch for negative indices.
- [x] Mocked device-selection tests cover CUDA and MPS together, MPS alone, CPU fallback, and out-of-range indices, including when a lower-priority backend is available.
- The adaptation credits the pinned D2L revision and uses direct dependency APIs, with the underlying library named in the docstring where applicable.

## Answer

Commit `91f6b45` added and exported `try_gpu`. Mocked device tests verify CUDA priority, MPS selection, and CPU fallback. The ticket worktree passed all 52 tests with Apple MPS available.

[Parent spec](../spec.md)
