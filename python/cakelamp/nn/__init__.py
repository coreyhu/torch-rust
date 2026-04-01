"""Neural network modules for CakeLamp, mirroring torch.nn."""

from cakelamp.nn.module import Module, Parameter
from cakelamp.nn.linear import Linear
from cakelamp.nn.activations import ReLU, Sigmoid, Tanh
from cakelamp.nn.loss import MSELoss, CrossEntropyLoss
from cakelamp.nn.container import Sequential

__all__ = [
    "Module",
    "Parameter",
    "Linear",
    "ReLU",
    "Sigmoid",
    "Tanh",
    "MSELoss",
    "CrossEntropyLoss",
    "Sequential",
]
