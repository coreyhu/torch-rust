"""Dropout module."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cakelamp.nn.module import Module

if TYPE_CHECKING:
    from cakelamp.tensor import Tensor


class Dropout(Module):
    """During training, randomly zeroes elements with probability p.

    Mirrors torch.nn.Dropout.

    Args:
        p: Probability of an element to be zeroed. Default: 0.5.
    """

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"dropout probability must be between 0 and 1, got {p}")
        self.p = p

    def forward(self, x: "Tensor") -> "Tensor":
        if not self.training or self.p == 0.0:
            return x
        return x.dropout(p=self.p, training=True)

    def _extra_repr(self) -> str:
        return f"p={self.p}"
