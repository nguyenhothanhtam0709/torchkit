from copy import deepcopy

import torch
from torch import nn
from torch.nn.functional import mse_loss

import torchkit as tk


def test_checkpoint_restores_cpu_training_state(tmp_path):
    path = str(tmp_path / "training.pt")
    generator = torch.Generator().manual_seed(7)

    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(42).get_state())
        model = nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        features = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        targets = torch.tensor([[1.0], [2.0]])

        for step in range(1, 4):
            optimizer.zero_grad()
            mse_loss(model(features), targets).backward()
            optimizer.step()

        trained_model = deepcopy(model.state_dict())
        trained_optimizer = deepcopy(optimizer.state_dict())
        tk.save_checkpoint(path, model, optimizer, step, rng=generator)
        expected_cpu_draw = torch.rand(4)
        expected_generator_draw = torch.rand(4, generator=generator)

        restored_model = nn.Linear(2, 1)
        restored_optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.01)
        checkpoint = tk.load_checkpoint(path, restored_model, restored_optimizer, rng=generator)

        assert checkpoint["step"] == 3
        torch.testing.assert_close(restored_model.state_dict(), trained_model, rtol=0, atol=0)
        torch.testing.assert_close(restored_optimizer.state_dict(), trained_optimizer, rtol=0, atol=0)
        torch.testing.assert_close(torch.rand(4), expected_cpu_draw, rtol=0, atol=0)
        torch.testing.assert_close(torch.rand(4, generator=generator), expected_generator_draw, rtol=0, atol=0)
