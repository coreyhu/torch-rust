"""Flatten module."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cakelamp.nn.module import Module

if TYPE_CHECKING:
    from cakelamp.tensor import Tensor


class Flatten(Module):
    """Flattens a contiguous range of dims into a tensor.

    Mirrors torch.nn.Flatten.

    Args:
        start_dim: First dim to flatten. Default: 1 (preserves batch dim).
        end_dim: Last dim to flatten. Default: -1.
    """

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x: "Tensor") -> "Tensor":
        return x.flatten(self.start_dim, self.end_dim)

    def _extra_repr(self) -> str:
        return f"start_dim={self.start_dim}, end_dim={self.end_dim}"
