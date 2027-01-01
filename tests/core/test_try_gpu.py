import pytest
import torch

import torchkit as tk


@pytest.mark.parametrize(
    ("cuda_count", "mps_count", "indices", "expected"),
    [
        pytest.param(2, 1, (), "cuda:0", id="default-prefers-cuda"),
        pytest.param(2, 1, (1,), "cuda:1", id="select-cuda-index"),
        pytest.param(0, 1, (0,), "mps:0", id="select-mps"),
        pytest.param(0, 0, (), "cpu", id="no-accelerators"),
        pytest.param(0, 1, (1,), "cpu", id="outside-mps-count"),
        pytest.param(1, 2, (1,), "cpu", id="outside-cuda-count-even-with-mps"),
    ],
)
def test_try_gpu_selects_device(monkeypatch, cuda_count, mps_count, indices, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_count > 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: cuda_count)
    monkeypatch.setattr(torch.mps, "is_available", lambda: mps_count > 0)
    monkeypatch.setattr(torch.mps, "device_count", lambda: mps_count)

    assert tk.try_gpu(*indices) == torch.device(expected)


def test_try_gpu_preserves_negative_index_branch_without_accelerators(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.mps, "is_available", lambda: False)

    with pytest.raises(ValueError, match="No GPU device found"):
        tk.try_gpu(-1)


def test_try_gpu_is_exported():
    assert "try_gpu" in tk.__all__
