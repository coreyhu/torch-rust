"""Linear (fully connected) layer."""

from __future__ import annotations
import math

from cakelamp.tensor import Tensor
from cakelamp._cakelamp_core import RustTensor
from cakelamp.nn.module import Module, Parameter
import cakelamp.functional as F


class Linear(Module):
    """Fully connected linear layer: y = x @ W^T + b.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        bias: If True, adds a learnable bias. Default: True.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Kaiming uniform initialization
        k = 1.0 / in_features
        bound = math.sqrt(k)

        # Initialize weight: uniform(-bound, bound)
        w_data = RustTensor.rand([out_features, in_features])
        # Scale from [0,1) to [-bound, bound)
        w_data = w_data.mul_scalar(2.0 * bound).add_scalar(-bound)
        self.weight = Parameter(Tensor(_rust_tensor=w_data))

        if bias:
            b_data = RustTensor.rand([out_features])
            b_data = b_data.mul_scalar(2.0 * bound).add_scalar(-bound)
            self.bias = Parameter(Tensor(_rust_tensor=b_data))
        else:
            self.bias = None

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.weight, self.bias)

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None})"
        )
