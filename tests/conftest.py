import pytest
import torch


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
