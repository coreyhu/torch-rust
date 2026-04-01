"""Parameter class - a Tensor subclass that registers as a module parameter."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cakelamp.tensor import Tensor


class Parameter:
    """A parameter is a tensor that is automatically registered when assigned
    as a Module attribute. Mirrors torch.nn.Parameter.

    Parameters always have requires_grad=True by default.
    """

    def __init__(self, data: "Tensor", requires_grad: bool = True) -> None:
        self.data = data
        if requires_grad:
            self.data.requires_grad = True
        self.grad = None

    def zero_grad(self) -> None:
        """Zero out the gradient."""
        self.grad = None
        if hasattr(self.data, "grad"):
            self.data.grad = None

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self) -> str:
        return f"Parameter(shape={self.data.shape}, requires_grad={self.data.requires_grad})"
