from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn.functional import mse_loss

import torchkit as tk


def test_checkpoint_restores_training_state(tmp_path, device):
    path = str(tmp_path / "training.pt")
    generator = torch.Generator().manual_seed(7)
    mps_devices = [0] if device == "mps" else []

    with torch.random.fork_rng(devices=mps_devices, device_type="mps"):
        torch.set_rng_state(torch.Generator().manual_seed(42).get_state())
        if device == "mps":
            torch.mps.manual_seed(17)
        model = nn.Linear(2, 1).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        features = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
        targets = torch.tensor([[1.0], [2.0]], device=device)

        for step in range(1, 4):
            optimizer.zero_grad()
            mse_loss(model(features), targets).backward()
            optimizer.step()

        trained_model = deepcopy(model.state_dict())
        trained_optimizer = deepcopy(optimizer.state_dict())
        tk.save_checkpoint(path, model, optimizer, step, rng=generator)
        expected_cpu_draw = torch.rand(4)
        expected_generator_draw = torch.rand(4, generator=generator)
        if device == "mps":
            expected_mps_draw = torch.rand(4, device=device)

        restored_model = nn.Linear(2, 1).to(device)
        restored_optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.01)
        checkpoint = tk.load_checkpoint(path, restored_model, restored_optimizer, rng=generator)

        assert checkpoint["step"] == 3
        torch.testing.assert_close(restored_model.state_dict(), trained_model, rtol=0, atol=0)
        torch.testing.assert_close(restored_optimizer.state_dict(), trained_optimizer, rtol=0, atol=0)
        torch.testing.assert_close(torch.rand(4), expected_cpu_draw, rtol=0, atol=0)
        torch.testing.assert_close(torch.rand(4, generator=generator), expected_generator_draw, rtol=0, atol=0)
        if device == "mps":
            assert "mps_rng" in checkpoint
            torch.testing.assert_close(torch.rand(4, device=device), expected_mps_draw, rtol=0, atol=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple MPS is unavailable")
def test_legacy_checkpoint_preserves_mps_rng_state(tmp_path):
    path = str(tmp_path / "legacy.pt")

    with torch.random.fork_rng(devices=[0], device_type="mps"):
        model = nn.Linear(2, 1, bias=False).to("mps")
        with torch.no_grad():
            model.weight.fill_(2)
        model.weight.grad = torch.full_like(model.weight, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.25, momentum=0.9)
        optimizer.step()
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": 1,
            "cpu_rng": torch.get_rng_state(),
        }, path)

        restored_model = nn.Linear(2, 1, bias=False).to("mps")
        restored_optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.01)
        expected_mps_state = torch.mps.get_rng_state()
        checkpoint = tk.load_checkpoint(path, restored_model, restored_optimizer)

        assert checkpoint["step"] == 1
        assert "mps_rng" not in checkpoint
        torch.testing.assert_close(restored_model.weight, model.weight, rtol=0, atol=0)
        torch.testing.assert_close(restored_optimizer.state_dict(), optimizer.state_dict(), rtol=0, atol=0)
        assert torch.equal(torch.mps.get_rng_state(), expected_mps_state)
