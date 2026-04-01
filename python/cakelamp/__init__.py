"""CakeLamp: A tiny deep learning framework built on a Rust backend."""

from cakelamp._cakelamp_core import (
    Tensor,
    matmul,
    add,
    mul,
    exp,
    log,
    relu,
    sigmoid,
    sum,
    mean,
    maximum,
)

__all__ = [
    "Tensor",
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
