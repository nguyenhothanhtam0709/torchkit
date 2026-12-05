# 05: Show image grids on CPU and MPS

Type: implementation
Blocked by: None
Status: resolved

## What to build

Display a single image or a grid from CPU or MPS tensors and get back flat Matplotlib axes for further customization.

## Acceptance criteria

- [x] `show_images` is available from `torchkit` and included in `__all__`, with the pinned D2L signature and defaults. Preserve image order, titles, color options, and Matplotlib-compatible inputs.
- [x] Convert PyTorch images with `detach().cpu().numpy()`. Use `squeeze=False` when creating the grid so that flattening also works for `1×1`.
- [x] Public CPU/MPS tests verify that a `1×1` grid returns one axes with the expected image. A `1×2` case verifies image order.
- The adaptation credits the pinned D2L revision and uses direct dependency APIs, with the underlying library named in the docstring where applicable.

## Answer

Commit `065aa27` added and exported `show_images`. It converts PyTorch tensors for Matplotlib and returns a flat axes array, including for a single image. The ticket worktree passed all 34 tests with Apple MPS available.

[Parent spec](../spec.md)
