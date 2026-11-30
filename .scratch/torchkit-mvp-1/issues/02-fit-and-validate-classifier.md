# 02: Fit and validate a Classifier

Type: implementation
Blocked by: 01

Status: ready-for-agent

A developer can extend `Classifier`, train it with `Trainer.fit`, and read loss and accuracy for held-out examples from the resulting history.

- [ ] `Classifier` is available from the installed `torchkit` package.
- [ ] A fixed-seed synthetic classification run on CPU uses a `DataModule` with separate training and validation examples. Check decreasing training loss, finite loss and accuracy, and per-epoch history for training loss, validation loss, and validation accuracy.
- [ ] `Classifier` and its required tensor aliases match the pinned D2L source verbatim. Keep the aliases internal to the implementation module.

[MVP 1 spec](../spec.md)
