# 04: Plot precomputed bounds with plot_intervals

Type: implementation
Blocked by: None
Status: resolved

## What to build

Display estimates and precomputed bounds as error bars or a band, with the option to supply Matplotlib axes.

## Acceptance criteria

- [x] `plot_intervals` is available from `torchkit` and included in `__all__`, with the pinned D2L signature and defaults. Each labelled series accepts `(mean, lo, hi)`.
- [x] Preserve D2L validation, categorical and logarithmic axes, series offsets, marks, and reference lines. Draw on the supplied axes or the current axes and return the axes.
- [x] Public plotting tests verify known estimates and both bounds in `errorbar` and `band` modes and verify the returned axes.
- The adaptation credits the pinned D2L revision and uses direct dependency APIs, with the underlying library named in the docstring where applicable.

## Answer

Commit `f576963` added and exported `plot_intervals`. Nine public tests cover estimates and both bounds in each mode, axes, offsets, marks, reference lines, scales, and invalid inputs. The merged ticket worktree passed all 40 tests with Apple MPS available.

[Parent spec](../spec.md)
