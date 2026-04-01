"""CakeLamp: A tiny deep learning framework built on a Rust backend."""

from cakelamp._cakelamp_core import (
    Tensor as _RawTensor,
    matmul as _raw_matmul,
    add as _raw_add,
    mul as _raw_mul,
    exp as _raw_exp,
    log as _raw_log,
    relu as _raw_relu,
    sigmoid as _raw_sigmoid,
    sum as _raw_sum,
    mean as _raw_mean,
    maximum as _raw_maximum,
)

from cakelamp.autograd import AutogradTensor, Function
from cakelamp import nn

# Re-export AutogradTensor as the primary Tensor
Tensor = AutogradTensor

# Module-level convenience that work on both raw and autograd tensors
def matmul(a, b):
    if isinstance(a, AutogradTensor):
        return a.matmul(b)
    return _raw_matmul(a, b)

def add(a, b):
    if isinstance(a, AutogradTensor):
        return a + b
    return _raw_add(a, b)

def mul(a, b):
    if isinstance(a, AutogradTensor):
        return a * b
    return _raw_mul(a, b)

def exp(a):
    if isinstance(a, AutogradTensor):
        return a.exp()
    return _raw_exp(a)

def log(a):
    if isinstance(a, AutogradTensor):
        return a.log()
    return _raw_log(a)

def relu(a):
    if isinstance(a, AutogradTensor):
        return a.relu()
    return _raw_relu(a)

def sigmoid(a):
    if isinstance(a, AutogradTensor):
        return a.sigmoid()
    return _raw_sigmoid(a)

def sum(a, dim=None, keepdim=False):
    if isinstance(a, AutogradTensor):
        return a.sum(dim=dim, keepdim=keepdim)
    return _raw_sum(a, dim=dim, keepdim=keepdim)

def mean(a, dim=None, keepdim=False):
    if isinstance(a, AutogradTensor):
        return a.mean(dim=dim, keepdim=keepdim)
    return _raw_mean(a, dim=dim, keepdim=keepdim)

def maximum(a, b):
    if isinstance(a, AutogradTensor) and isinstance(b, AutogradTensor):
        return AutogradTensor(_raw_maximum(a.data, b.data))
    return _raw_maximum(a, b)

# Submodules
from cakelamp import nn
from cakelamp import optim

# For raw tensor access
RawTensor = _RawTensor

__version__ = "0.1.0"

__all__ = [
    "Tensor",
    "AutogradTensor",
    "RawTensor",
    "Function",
    "nn",
    "matmul",
    "add",
    "mul",
    "exp",
    "log",
    "relu",
    "sigmoid",
    "sum",
    "mean",
    "maximum",
]
