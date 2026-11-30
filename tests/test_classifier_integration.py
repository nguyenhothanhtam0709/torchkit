import math

import pytest
import torch
from torch import nn

import torchkit as tk


class LinearClassifier(tk.Classifier):
    def __init__(self, lr=0.3):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Linear(2, 2)


class SyntheticClassification(tk.DataModule):
    def __init__(self, batch_size=16, device="cpu"):
        super().__init__()
        self.save_hyperparameters()
        generator = torch.Generator().manual_seed(42)
        features = torch.randn(128, 2, generator=generator)
        targets = (features[:, 0] > features[:, 1]).long()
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
def test_fit_synthetic_classifier(device):
    epochs = 5
    torch.manual_seed(42)
    model = LinearClassifier().to(device)
    trainer = tk.Trainer(max_epochs=epochs, num_gpus=0)
    trainer.board.display = False

    trainer.fit(model, SyntheticClassification(device=device))

    assert model.net.weight.device.type == device
    for metric in ("train_loss", "val_loss", "val_acc"):
        values = trainer.history[metric]
        assert len(values) == epochs
        assert all(math.isfinite(value) for value in values)
    assert trainer.history["train_loss"][-1] < trainer.history["train_loss"][0]
    assert trainer.history["val_acc"][-1] >= 0.9
