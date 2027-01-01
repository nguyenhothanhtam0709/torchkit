"""Stateless PyTorch tensor operations."""

import torch

__all__ = ["masked_softmax", "causal_mask"]


def masked_softmax(
    scores: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply PyTorch softmax along the last dimension with a boolean mask.

    The mask must be on the same device as scores and broadcastable to scores,
    with True allowing an entry.
    Fully masked rows return zeros.
    """
    if mask is None:
        return scores.softmax(-1)

    assert scores.device == mask.device, (
        f"scores and mask must be on the same device, got {scores.device} and {mask.device}"
    )
    blocked = ~mask
    safe = scores.masked_fill(blocked, float("-inf"))
    safe = torch.where(mask.any(-1, keepdim=True), safe, 0.)
    return safe.softmax(-1).masked_fill(blocked, 0.)


def causal_mask(
    num_queries: int,
    num_keys: int | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Create a lower-right-aligned boolean causal mask using PyTorch.

    The shape is (num_queries, num_keys), with True allowing attention.
    num_keys defaults to num_queries.
    """
    num_keys = num_queries if num_keys is None else num_keys
    i = torch.arange(num_queries, device=device)[:, None]
    j = torch.arange(num_keys, device=device)[None, :]
    return j <= i + num_keys - num_queries
