# 01: Generate regression data with synthetic_data

Type: implementation
Blocked by: None
Status: resolved

## What to build

Generate reproducible linear regression examples from PyTorch weights and a bias, including when the weights are on Apple MPS.

## Acceptance criteria

- [x] `synthetic_data(w, b, noise, n)` is available from `torchkit` and included in `__all__`, with the pinned D2L signature and formula.
- [x] Draw standard-normal features of shape `(n, len(w))` first, then standard-normal noise of shape `(n, 1)`, even when `noise=0`. Use `w.device` for both draws and retain PyTorch's default dtype behavior.
- [x] Public CPU/MPS tests with `noise=0` verify both shapes, both devices, and the target formula.
- [x] A CPU test isolates the RNG, uses a fixed seed to compute features then noise, resets the seed, and verifies both outputs with nonzero noise.
- The adaptation credits the pinned D2L revision and uses direct dependency APIs, with the underlying library named in the docstring where applicable.

## Answer

Commit `c26b3e4` added and exported `synthetic_data`. Both draws use the weights’ device and follow the pinned D2L order, including a noise draw at zero noise. All 4 targeted tests and all 28 tests in the ticket worktree passed with Apple MPS available.

[Parent spec](../spec.md)
