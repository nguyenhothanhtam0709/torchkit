# 02: Use PyTorch directly in Classifier

Type: implementation
Blocked by: None (can start immediately)
Status: resolved

## What to build

Authors of a `Classifier` get the same accuracy, loss, and layer output shapes while the methods use PyTorch directly.

## Acceptance criteria

- [x] `accuracy`, `loss`, and `layer_summary` call PyTorch directly and keep their current signatures. Remove the aliases `randn`, `float32`, `reshape`, `argmax`, `astype`, and `reduce_mean`. Docstrings of wrappers touched by the change name PyTorch.
- [x] `accuracy` casts predicted indices to the target dtype before comparing them and returns `torch.float32` in both averaging modes. The class axis remains the last logits dimension. `loss` keeps the existing cross-entropy reductions, and `layer_summary` keeps reporting layer output shapes.
- [x] A case with three-dimensional logits and integer targets containing both correct and incorrect predictions verifies flattened accuracy and loss with `averaged=False` and their means with the default mode. The test checks the accuracy dtype, and implementation review verifies the prediction cast.
- [x] The existing classifier fit test continues to pass on the available devices.

## Answer

Commit `74dcdeb` replaced the classifier aliases with direct PyTorch calls. The implementation casts predictions to the target dtype before comparison and returns `torch.float32` accuracy. The three-dimensional logits test verifies flattened and averaged accuracy and loss. Classifier fit passed on CPU and Apple MPS in the final suite.

[Parent spec](../spec.md)
