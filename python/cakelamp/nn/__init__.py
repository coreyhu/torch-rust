"""Neural network modules for CakeLamp, mirroring torch.nn."""

from cakelamp.nn.module import Module
from cakelamp.nn.parameter import Parameter
from cakelamp.nn.linear import Linear
from cakelamp.nn.activation import ReLU, Sigmoid, Tanh, Softmax, LogSoftmax
from cakelamp.nn.container import Sequential
from cakelamp.nn.loss import MSELoss, CrossEntropyLoss, NLLLoss
from cakelamp.nn.dropout import Dropout
from cakelamp.nn.flatten import Flatten

__all__ = [
    "Module",
    "Parameter",
    "Linear",
    "ReLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "LogSoftmax",
    "Sequential",
    "MSELoss",
    "CrossEntropyLoss",
    "NLLLoss",
    "Dropout",
    "Flatten",
]
