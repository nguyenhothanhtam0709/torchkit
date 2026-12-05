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


def test_fit_synthetic_regression(device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = LinearRegression()
        data = tk.SyntheticRegressionData(
            torch.tensor([2.0, -3.0]), 0.5, noise=0,
            num_train=96, num_val=32, batch_size=16,
        )
        trainer = tk.Trainer(max_epochs=5, num_gpus=int(device == "mps"))
        trainer.board.display = False

        trainer.fit(model, data)

    assert model.net.weight.device.type == device
    for split in ("train", "val"):
        losses = trainer.history[f"{split}_loss"]
        assert len(losses) == 5
        assert all(math.isfinite(loss) for loss in losses)
        assert losses[-1] < losses[0]


def test_synthetic_regression_data_loaders():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        data = tk.SyntheticRegressionData(
            torch.tensor([2.0, -3.0]), 0.5, num_train=12, num_val=6, batch_size=4,
        )
        train_batches = list(data.train_dataloader())
        val_batches = list(data.val_dataloader())

    assert "SyntheticRegressionData" in tk.__all__
    assert [len(features) for features, _ in train_batches] == [4, 4, 4]
    assert [len(features) for features, _ in val_batches] == [4, 2]

    train_features = torch.cat([X for X, _ in train_batches])
    train_targets = torch.cat([y for _, y in train_batches])
    expected_features, expected_targets = data.X[:12], data.y[:12]
    actual_order = train_features[:, 0].argsort()
    expected_order = expected_features[:, 0].argsort()
    torch.testing.assert_close(
        train_features[actual_order], expected_features[expected_order]
    )
    torch.testing.assert_close(
        train_targets[actual_order], expected_targets[expected_order]
    )
    assert not torch.equal(train_features, expected_features)

    val_features = torch.cat([X for X, _ in val_batches])
    val_targets = torch.cat([y for _, y in val_batches])
    torch.testing.assert_close(val_features, data.X[12:])
    torch.testing.assert_close(val_targets, data.y[12:])


def test_array_data_loaders_use_the_same_arrays():
    features = torch.tensor([[2.0, 0.0], [0.0, 1.0], [3.0, 2.0], [1.0, 3.0]])
    targets = torch.tensor([[8.0], [4.0], [7.0], [5.0]])
    data = tk.ArrayData(features.numpy(), targets.numpy(), batch_size=2)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        trainer = tk.Trainer(max_epochs=1)
        trainer.board.display = False
        trainer.fit(LinearRegression(), data)
        train_batches = list(data.train_dataloader())
        val_batches = list(data.val_dataloader())

    assert len(trainer.history["train_loss"]) == 1
    assert len(trainer.history["val_loss"]) == 1
    train_features = torch.cat([X for X, _ in train_batches])
    train_targets = torch.cat([y for _, y in train_batches])
    actual_order = train_features[:, 0].argsort()
    expected_order = features[:, 0].argsort()
    torch.testing.assert_close(train_features[actual_order], features[expected_order])
    torch.testing.assert_close(train_targets[actual_order], targets[expected_order])

    val_features = torch.cat([X for X, _ in val_batches])
    val_targets = torch.cat([y for _, y in val_batches])
    torch.testing.assert_close(val_features, features)
    torch.testing.assert_close(val_targets, targets)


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
