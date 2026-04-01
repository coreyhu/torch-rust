"""Linear (fully connected) layer."""

from __future__ import annotations
import math
from cakelamp.nn.module import Module, Parameter
from cakelamp._cakelamp_core import Tensor as _RawTensor


class Linear(Module):
    """Linear transformation: y = x @ W^T + b.

    Mirrors torch.nn.Linear.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        bias: If True, adds a learnable bias (default: True).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Kaiming uniform initialization
        k = 1.0 / math.sqrt(in_features)
        # Initialize weight as (out_features, in_features)
        w_data = _RawTensor.rand([out_features, in_features])
        # Scale to [-k, k]
        w_list = w_data.tolist()
        w_list = [x * 2 * k - k for x in w_list]
        self.weight = Parameter(
            _RawTensor(w_list, [out_features, in_features]),
            requires_grad=True
        )

        if bias:
            b_data = _RawTensor.rand([out_features])
            b_list = b_data.tolist()
            b_list = [x * 2 * k - k for x in b_list]
            self.bias = Parameter(
                _RawTensor(b_list, [out_features]),
                requires_grad=True
            )
        else:
            self.bias = None

    def forward(self, x):
        # x: (batch, in_features)
        # weight: (out_features, in_features)
        # output = x @ weight.T + bias
        out = x @ self.weight.t()
        if self.bias is not None:
            out = out + self.bias
        return out

    def _extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )
