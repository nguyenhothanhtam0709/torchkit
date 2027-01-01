import pytest
import torch

import torchkit as tk


def test_functional_exports():
    from torchkit import functional as F

    assert tk.functional is F
    assert "functional" in tk.__all__
    assert set(F.__all__) == {"masked_softmax", "causal_mask"}
    for name in F.__all__:
        assert name not in tk.__all__
        assert not hasattr(tk, name)


def test_masked_softmax_without_mask(device):
    scores = torch.tensor([[1., 2., 3.]], device=device)
    torch.testing.assert_close(tk.functional.masked_softmax(scores), scores.softmax(-1))


def test_masked_softmax_requires_same_device():
    scores = torch.zeros(2, device="cpu")
    mask = torch.ones(2, dtype=torch.bool, device="meta")

    with pytest.raises(AssertionError, match="same device, got cpu and meta"):
        tk.functional.masked_softmax(scores, mask)


def test_masked_softmax_broadcasts_mask_and_keeps_empty_rows_finite(device):
    scores = torch.randn(2, 3, 4, device=device, requires_grad=True)
    mask = torch.tensor(
        [[True, False, True, False], [False] * 4, [True] * 4], device=device
    )
    weights = tk.functional.masked_softmax(scores, mask)

    torch.testing.assert_close(weights.sum(-1), scores.new_tensor([[1., 0., 1.]] * 2))
    torch.testing.assert_close(weights.masked_select(~mask), scores.new_zeros(12))
    weights.square().sum().backward()
    assert scores.grad.isfinite().all()
    torch.testing.assert_close(scores.grad.masked_select(~mask), scores.new_zeros(12))


@pytest.mark.parametrize(
    ("num_queries", "num_keys", "expected"),
    [
        (2, None, [[True, False], [True, True]]),
        (2, 4, [[True, True, True, False], [True, True, True, True]]),
        (4, 2, [[False, False], [False, False], [True, False], [True, True]]),
    ],
)
def test_causal_mask_is_lower_right_aligned(device, num_queries, num_keys, expected):
    mask = tk.functional.causal_mask(num_queries, num_keys, device=device)
    torch.testing.assert_close(mask, torch.tensor(expected, dtype=torch.bool, device=device))
