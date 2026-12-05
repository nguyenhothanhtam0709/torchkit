# 08: Choose the Classifier layer summary input device

Type: implementation
Blocked by: None
Status: resolved

## What to build

Print layer names and output shapes for a `Classifier` already on MPS by choosing the device for its sample input.

## Acceptance criteria

- [x] `Classifier.layer_summary(X_shape, *, device=None)` passes the requested device to `torch.randn`. The original call continues to use the default PyTorch device and retains the existing output format.
- [x] Tests exercise the original CPU call, then pass an explicit device on CPU and MPS and verify the first layer's input device and the printed layer names and shapes.

## Answer

Commit `1b2c58c` allowed callers to specify the `layer_summary` input device. Tests verify the original CPU call and explicit CPU and MPS input placement and printed shapes. The ticket worktree passed all 47 tests with Apple MPS available.

[Parent spec](../spec.md)
