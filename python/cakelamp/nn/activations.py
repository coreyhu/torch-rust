"""Activation modules."""

from cakelamp.tensor import Tensor
from cakelamp.nn.module import Module
import cakelamp.functional as F


class ReLU(Module):
    """Applies ReLU activation."""

    def forward(self, input: Tensor) -> Tensor:
        return F.relu(input)

    def __repr__(self) -> str:
        return "ReLU()"


class Sigmoid(Module):
    """Applies sigmoid activation."""

    def forward(self, input: Tensor) -> Tensor:
        return F.sigmoid(input)

    def __repr__(self) -> str:
        return "Sigmoid()"


class Tanh(Module):
    """Applies tanh activation."""

    def forward(self, input: Tensor) -> Tensor:
        return F.tanh(input)

    def __repr__(self) -> str:
        return "Tanh()"
