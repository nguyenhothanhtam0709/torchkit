# 01: Generate regression data with synthetic_data

Type: implementation
Blocked by: None
Status: ready-for-agent

## What to build

Generate reproducible linear regression examples from PyTorch weights and a bias, including when the weights are on Apple MPS.

## Acceptance criteria

- [ ] `synthetic_data(w, b, noise, n)` is available from `torchkit` and included in `__all__`, with the pinned D2L signature and formula.
- [ ] Draw standard-normal features of shape `(n, len(w))` first, then standard-normal noise of shape `(n, 1)`, even when `noise=0`. Use `w.device` for both draws and retain PyTorch's default dtype behavior.
- [ ] Public CPU/MPS tests with `noise=0` verify both shapes, both devices, and the target formula.
- [ ] A CPU test isolates the RNG, uses a fixed seed to compute features then noise, resets the seed, and verifies both outputs with nonzero noise.
- The adaptation credits the pinned D2L revision and uses direct dependency APIs, with the underlying library named in the docstring where applicable.

[Parent spec](../spec.md)
