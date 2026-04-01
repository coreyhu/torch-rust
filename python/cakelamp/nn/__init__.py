"""Neural network modules for CakeLamp (mirrors torch.nn)."""

from cakelamp.nn.module import Module
from cakelamp.nn.parameter import Parameter
from cakelamp.nn.linear import Linear
from cakelamp.nn.activations import ReLU, Sigmoid, Tanh
from cakelamp.nn.sequential import Sequential
from cakelamp.nn.loss import CrossEntropyLoss, MSELoss, NLLLoss
from cakelamp.nn.flatten import Flatten

__all__ = [
    "Module",
    "Parameter",
    "Linear",
    "ReLU",
    "Sigmoid",
    "Tanh",
    "Sequential",
    "CrossEntropyLoss",
    "MSELoss",
    "NLLLoss",
    "Flatten",
]
