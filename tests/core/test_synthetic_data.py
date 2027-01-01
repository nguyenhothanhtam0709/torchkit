import pytest
import torch

import torchkit as tk


def test_synthetic_data_generates_linear_targets_on_weights_device(device):
    weights = torch.tensor([2.0, -3.0], device=device)
    with torch.random.fork_rng(
        devices=[0] if device == "mps" else [], device_type=device
    ):
        features, targets = tk.synthetic_data(weights, 0.5, noise=0, n=8)

    assert "synthetic_data" in tk.__all__
    assert features.shape == (8, 2)
    assert targets.shape == (8, 1)
    assert features.device == weights.device
    assert targets.device == weights.device
    torch.testing.assert_close(targets[:, 0], 2 * features[:, 0] - 3 * features[:, 1] + 0.5)


@pytest.mark.parametrize("noise", [0, 0.25])
def test_synthetic_data_draws_seeded_features_then_noise(noise):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        expected_features = torch.randn(8, 2)
        expected_noise = torch.randn(8, 1)
        expected_next_draw = torch.randn(1)
        expected_targets = expected_features[:, :1] + 0.5 + expected_noise * noise

        torch.random.default_generator.manual_seed(42)
        features, targets = tk.synthetic_data(torch.tensor([1.0, 0.0]), 0.5, noise, 8)
        next_draw = torch.randn(1)

    torch.testing.assert_close(features, expected_features, rtol=0, atol=0)
    torch.testing.assert_close(targets, expected_targets, rtol=0, atol=0)
    torch.testing.assert_close(next_draw, expected_next_draw, rtol=0, atol=0)
