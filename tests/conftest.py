import pytest
import torch
from torch import nn
from torch.nn.functional import mse_loss

import torchkit as tk


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="Apple MPS is unavailable"
            ),
        ),
    ],
)
def device(request):
    return request.param


class LinearRegression(tk.Module):
    def __init__(self, lr=0.1):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Linear(2, 1)


@tk.add_to_class(LinearRegression)
def loss(self, prediction, target):
    return mse_loss(prediction, target)


@pytest.fixture
def linear_regression():
    return LinearRegression
