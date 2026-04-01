"""Linear (fully connected) layer."""

from __future__ import annotations
import math

from cakelamp.autograd import AutogradTensor
from cakelamp._cakelamp_core import Tensor as _RawTensor
from cakelamp.nn.module import Module, Parameter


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

        # Kaiming uniform initialization: U(-sqrt(k), sqrt(k)) where k = 1/in_features
        k = 1.0 / in_features
        bound = math.sqrt(k)

        # Weight: (out_features, in_features)
        w_raw = _RawTensor.rand([out_features, in_features])
        w_scaled = _RawTensor(
            [v * 2.0 * bound - bound for v in w_raw.tolist()],
            [out_features, in_features]
        )
        self.weight = Parameter(AutogradTensor(w_scaled))

        if bias:
            b_raw = _RawTensor.rand([out_features])
            b_scaled = _RawTensor(
                [v * 2.0 * bound - bound for v in b_raw.tolist()],
                [out_features]
            )
            self.bias = Parameter(AutogradTensor(b_scaled))
        else:
            self.bias = None

    def forward(self, input: AutogradTensor) -> AutogradTensor:
        """Forward: output = input @ weight^T + bias."""
        # input: (*, in_features), weight: (out_features, in_features)
        output = input @ self.weight.t()
        if self.bias is not None:
            output = output + self.bias
        return output

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None})"
        )
