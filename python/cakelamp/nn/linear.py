"""Linear (fully-connected) layer."""

from __future__ import annotations
import math
from cakelamp.autograd import AutogradTensor as Tensor
from cakelamp.nn.module import Module
from cakelamp.nn.parameter import Parameter
from cakelamp._cakelamp_core import Tensor as _Raw


class Linear(Module):
    """Linear transformation: y = x @ W^T + b.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        bias: If True, adds a learnable bias.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Kaiming uniform initialization: U(-k, k) where k = 1/sqrt(in_features)
        k = 1.0 / math.sqrt(in_features)
        w_data = _Raw.rand([out_features, in_features])
        # Scale to [-k, k]: w = w * 2k - k
        w_scaled = Tensor(w_data) * Tensor.full([1], 2.0 * k) - Tensor.full([1], k)
        self.weight = Parameter(w_scaled)

        if bias:
            b_data = _Raw.rand([out_features])
            b_scaled = Tensor(b_data) * Tensor.full([1], 2.0 * k) - Tensor.full([1], k)
            self.bias = Parameter(b_scaled)
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, in_features), weight: (out_features, in_features)
        # output = x @ weight^T + bias
        out = x.mm(self.weight.t())
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self):
        return (
            f"Linear(in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None})"
        )
