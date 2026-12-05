import math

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


def test_classifier_scores_logits_over_the_last_axis():
    classifier = tk.Classifier()
    weights = torch.tensor(
        [[[3, 1, 1], [1, 3, 1]], [[1, 1, 4], [2, 1, 5]]], dtype=torch.float64
    )
    logits = weights.log()
    targets = torch.tensor([[0, 0], [2, 0]])

    expected_accuracy = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    expected_loss = torch.tensor(
        [math.log(5 / 3), math.log(5), math.log(6 / 4), math.log(4)], dtype=logits.dtype
    )

    torch.testing.assert_close(
        classifier.accuracy(logits, targets, averaged=False), expected_accuracy
    )
    torch.testing.assert_close(classifier.accuracy(logits, targets), expected_accuracy.mean())
    torch.testing.assert_close(
        classifier.loss(logits, targets, averaged=False), expected_loss
    )
    torch.testing.assert_close(classifier.loss(logits, targets), expected_loss.mean())


def test_layer_summary_prints_layer_shapes_with_default_cpu_input(capsys):
    classifier = tk.Classifier()
    with torch.random.fork_rng(devices=[]):
        classifier.net = nn.Sequential(nn.Flatten(), nn.Linear(6, 4))
        classifier.layer_summary((2, 2, 3))

    assert capsys.readouterr().out == (
        "Flatten                (2, 6)\n"
        "Linear                 (2, 4)\n"
    )


def test_layer_summary_uses_module_device(device, capsys):
    classifier = tk.Classifier()
    with torch.random.fork_rng(
        devices=[0] if device == "mps" else [], device_type=device
    ):
        classifier.net = nn.Sequential(nn.Linear(3, 4), nn.ReLU()).to(device)
        input_devices = []
        first_layer = classifier.net[0]
        with first_layer.register_forward_pre_hook(
            lambda layer, inputs: input_devices.append(inputs[0].device)
        ):
            classifier.layer_summary((2, 3))

    assert input_devices == [first_layer.weight.device]
    assert capsys.readouterr().out == (
        "Linear                 (2, 4)\n"
        "ReLU                   (2, 4)\n"
    )


def test_layer_summary_uses_module_buffer_device_without_parameters(device):
    classifier = tk.Classifier()
    classifier.register_buffer("reference", torch.empty(0, device=device))
    classifier.net = nn.Sequential(nn.Identity())
    input_devices = []
    with classifier.net[0].register_forward_pre_hook(
        lambda layer, inputs: input_devices.append(inputs[0].device)
    ):
        classifier.layer_summary((2, 3))

    assert input_devices == [classifier.reference.device]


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
