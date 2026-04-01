"""Activation function modules."""

from cakelamp.autograd import AutogradTensor
from cakelamp.nn.module import Module


class ReLU(Module):
    """Applies ReLU activation element-wise."""

    def forward(self, input: AutogradTensor) -> AutogradTensor:
        return input.relu()

    def __repr__(self) -> str:
        return "ReLU()"


class Sigmoid(Module):
    """Applies sigmoid activation element-wise."""

    def forward(self, input: AutogradTensor) -> AutogradTensor:
        return input.sigmoid()

    def __repr__(self) -> str:
        return "Sigmoid()"


class Tanh(Module):
    """Applies tanh activation element-wise."""

    def forward(self, input: AutogradTensor) -> AutogradTensor:
        return input.tanh()

    def __repr__(self) -> str:
        return "Tanh()"
