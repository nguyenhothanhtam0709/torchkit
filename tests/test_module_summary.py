import pytest
import torch
from torch import nn

import torchkit as tk


def test_summary_without_input_prints_layers_and_parameter_counts(capsys):
    model = tk.Module()
    model.net = nn.Sequential(nn.Linear(3, 4), nn.ReLU())
    with model.register_forward_pre_hook(
        lambda *_: pytest.fail("summary() should not run forward")
    ):
        assert model.summary() is None

    output = capsys.readouterr().out
    assert "Linear" in output
    assert "ReLU" in output
    assert "Total params: 16" in output
    assert "Output Shape" not in output


@pytest.mark.parametrize("valid_input", [True, False], ids=["success", "error"])
def test_summary_uses_model_device_and_restores_training_modes(device, valid_input, capsys):
    model = tk.Classifier()
    model.net = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4)).to(device)
    model.net[0].eval()
    model_device = model.net[0].weight.device
    sample = torch.zeros(1, 3 if valid_input else 2, device="cpu")
    forward_states = []
    with model.register_forward_pre_hook(
        lambda module, args: forward_states.append(
            (args[0].device, module.training, module.net[1].training)
        )
    ):
        if valid_input:
            assert model.summary(sample) is None
        else:
            with pytest.raises(RuntimeError, match="Failed to run torchinfo"):
                model.summary(sample)

    assert forward_states == [(model_device, False, False)]
    assert model.net[0].weight.device == model_device
    assert sample.device.type == "cpu"
    assert model.training and model.net.training and model.net[1].training
    assert not model.net[0].training
    if valid_input:
        output = capsys.readouterr().out
        assert "Output Shape" in output
        assert "[1, 4]" in output


@pytest.mark.parametrize("container", [tuple, list, dict])
def test_summary_accepts_multiple_forward_arguments(container, capsys):
    class TwoInputModel(tk.Module):
        def forward(self, left, right):
            return torch.cat((left, right), dim=1)

    left, right = torch.zeros(2, 3), torch.zeros(2, 4)
    inputs = {"left": left, "right": right} if container is dict else container((left, right))
    TwoInputModel().summary(inputs)

    assert "[2, 7]" in capsys.readouterr().out


def test_summary_generates_input_from_shape_on_model_device(device, capsys):
    model = tk.Module()
    model.net = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 4)).to(device)
    model.net[0].eval()
    input_devices = []
    with model.register_forward_pre_hook(
        lambda module, args: input_devices.append(args[0].device)
    ):
        model.summary(input_size=(2, 1, 28, 28))

    assert input_devices == [model.net[1].weight.device]
    assert model.training and not model.net[0].training
    assert "[2, 4]" in capsys.readouterr().out


def test_summary_preserves_placement_when_model_spans_devices():
    model = tk.Module()
    model.net = nn.Linear(3, 4)
    model.register_buffer("reference", torch.empty(0, device="meta"))

    with pytest.raises(ValueError, match="Pass input_data"):
        model.summary(input_size=(2, 3))
    model.summary(torch.zeros(2, 3))

    assert model.net.weight.device.type == "cpu"
    assert model.reference.device.type == "meta"


def test_summary_requires_initialized_lazy_layers_for_output_shapes(capsys):
    model = tk.Module()
    model.net = nn.LazyLinear(4)
    sample = torch.zeros(2, 3)

    model.summary()
    output = capsys.readouterr().out
    assert "LazyLinear" in output
    assert "Parameter counts may be incomplete" in output
    with pytest.raises(ValueError, match="apply_init"):
        model.summary(sample)
    with pytest.raises(ValueError, match="apply_init"):
        model.summary(input_size=(2, 3))
    assert model.net.has_uninitialized_params()

    model.apply_init((sample,))
    model.summary(sample)
    output = capsys.readouterr().out
    assert "[2, 4]" in output
    assert "Total params: 16" in output
