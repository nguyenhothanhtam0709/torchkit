# 08: Choose the Classifier layer summary input device

Type: implementation
Blocked by: None
Status: ready-for-agent

## What to build

Print layer names and output shapes for a `Classifier` already on MPS by choosing the device for its sample input.

## Acceptance criteria

- [ ] `Classifier.layer_summary(X_shape, *, device=None)` passes the requested device to `torch.randn`. The original call continues to use the default PyTorch device and retains the existing output format.
- [ ] Tests exercise the original CPU call, then pass an explicit device on CPU and MPS and verify the first layer's input device and the printed layer names and shapes.

[Parent spec](../spec.md)
