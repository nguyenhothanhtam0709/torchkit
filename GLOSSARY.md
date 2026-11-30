# TorchKit

TorchKit provides reusable building blocks for training PyTorch models.

## Language

**Module**:
A model that defines how a training or validation batch is scored and how its parameters are optimized.

**Classifier**:
A **Module** for classification that reports loss and accuracy during validation.

**DataModule**:
The source of training and validation batches for a **Trainer**.

**Trainer**:
TorchKit's coordinator for fitting a **Module** on batches supplied by a **DataModule**.

**ProgressBoard**:
The live view of training and validation metrics recorded by a **Trainer**.
