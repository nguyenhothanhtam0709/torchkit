from unittest.mock import Mock, call

import pytest
import torch

import torchkit as tk


def test_benchmark_measures_tensor_work(device):
    x = torch.ones(32, 32, device=device)

    result = tk.Benchmark(lambda: x @ x, devices=[x.device])

    assert result.time > 0


@pytest.mark.parametrize("device_name", ["cuda:1", "mps"])
def test_benchmark_synchronizes_at_timing_boundaries(monkeypatch, device_name):
    device = torch.device(device_name)
    events = Mock()
    monkeypatch.setattr(getattr(torch, device.type), "synchronize", events.synchronize)

    tk.Benchmark(events.work, warmup=1, repeats=2, devices=[device])

    synchronize = call.synchronize(device) if device.type == "cuda" else call.synchronize()
    assert events.mock_calls == [call.work(), synchronize, call.work(), call.work(), synchronize]
