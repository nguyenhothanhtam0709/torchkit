import math
import warnings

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


def test_fit_array_data():
    X, y = SyntheticRegression().tensors
    data = tk.ArrayData(X.numpy(), y.numpy(), batch_size=16)
    trainer = tk.Trainer(max_epochs=1)
    trainer.board.display = False

    trainer.fit(LinearRegression(), data)

    assert len(trainer.history["train_loss"]) == 1
    assert len(trainer.history["val_loss"]) == 1
    train_targets = torch.cat([targets for _, targets in data.train_dataloader()])
    val_targets = torch.cat([targets for _, targets in data.val_dataloader()])
    assert torch.equal(train_targets.flatten().sort().values, y.flatten().sort().values)
    assert torch.equal(val_targets, y)


@pytest.mark.parametrize(
    ("cuda_count", "mps_count", "requested", "expected_count", "expected_devices"),
    [
        (2, 1, 2, 2, ["cuda:0", "cuda:1"]),
        (0, 1, 2, 1, ["mps:0"]),
        (0, 0, 2, 0, []),
        (0, 0, 0, 0, []),
    ],
)
def test_trainer_selects_available_gpus(
    monkeypatch, cuda_count, mps_count, requested, expected_count, expected_devices
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_count > 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: cuda_count)
    monkeypatch.setattr(torch.mps, "is_available", lambda: mps_count > 0)
    monkeypatch.setattr(torch.mps, "device_count", lambda: mps_count)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        assert tk.is_gpu_available() is (cuda_count > 0 or mps_count > 0)
        assert tk.num_gpus() == expected_count
        trainer = tk.Trainer(max_epochs=1, num_gpus=requested)

    assert [str(device) for device in trainer.gpus] == expected_devices
    assert not recorded


def test_num_gpus_is_exported():
    assert "num_gpus" in tk.__all__


def test_prepare_batch_moves_features_and_targets_to_first_device():
    trainer = tk.Trainer(max_epochs=1)
    trainer.gpus = [torch.device("meta"), torch.device("cpu")]
    features = torch.ones(2, 3, device="cpu")
    targets = torch.tensor([0, 1], device="cpu")

    prepared_features, prepared_targets = trainer.prepare_batch((features, targets))

    assert prepared_features.device.type == "meta"
    assert prepared_targets.device.type == "meta"
