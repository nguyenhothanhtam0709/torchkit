# 01: Fit synthetic regression with an installable TorchKit

**What to build:** A developer can install TorchKit on Python 3.12, define a PyTorch `Module` and a `DataModule`, and fit a synthetic regression model with `Trainer.fit(model, data)`.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] TorchKit uses a setuptools source layout and builds with uv. Python 3.12 is the minimum and the development default, and the uv lockfile is committed.
- [ ] Developers can import `HyperParameters`, `Module`, `DataModule`, and `Trainer` from `torchkit`. The adapted training core works independently of `d2l` and retains upstream attribution.
- [ ] `save_hyperparameters()` captures configuration, `Module` supplies training and validation hooks and configures the optimizer, and `DataModule` supplies standard PyTorch data loaders, including via its tensor-loader helper.
- [ ] A dedicated fixed-seed synthetic regression test on CPU uses the public API and verifies that loss decreases and that training and validation loss history contains one entry per epoch.

Upstream reference [D2L training core](https://github.com/smolix/d2l-neu/blob/main/d2l/torch.py#L21-L299).
