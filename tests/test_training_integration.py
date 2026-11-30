import math

import pytest
import torch
from torch import nn
from torch.nn.functional import mse_loss

import torchkit as tk


class LinearRegression(tk.Module):
    def __init__(self, lr=0.1):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Linear(2, 1)


@tk.add_to_class(LinearRegression)
def loss(self, prediction, target):
    return mse_loss(prediction, target)


class SyntheticRegression(tk.DataModule):
    def __init__(self, batch_size=16, device="cpu"):
        super().__init__()
        self.save_hyperparameters()
        generator = torch.Generator().manual_seed(42)
        features = torch.randn(128, 2, generator=generator)
        targets = features @ torch.tensor([[2.0], [-3.0]]) + 0.5
        self.tensors = features.to(device), targets.to(device)

    def get_dataloader(self, train):
        indices = slice(96) if train else slice(96, None)
        return self.get_tensorloader(self.tensors, train, indices)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="Apple MPS is unavailable"
            ),
        ),
    ],
)
def test_fit_synthetic_regression(device):
    torch.manual_seed(42)
    model = LinearRegression().to(device)
    trainer = tk.Trainer(max_epochs=5, num_gpus=0)
    trainer.board.display = False

    trainer.fit(model, SyntheticRegression(device=device))

    assert model.net.weight.device.type == device
    for split in ("train", "val"):
        losses = trainer.history[f"{split}_loss"]
        assert len(losses) == 5
        assert all(math.isfinite(loss) for loss in losses)
        assert losses[-1] < losses[0]
