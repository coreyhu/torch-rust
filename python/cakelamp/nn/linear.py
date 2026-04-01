"""Linear (fully connected) layer."""

from __future__ import annotations

import math
from typing import Optional, TYPE_CHECKING

from cakelamp.nn.module import Module
from cakelamp.nn.parameter import Parameter


class Linear(Module):
    """Applies a linear transformation: y = x @ W^T + b

    Mirrors torch.nn.Linear.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        bias: If True, adds a learnable bias. Default: True.
    """

    def __init__(
        self, in_features: int, out_features: int, bias: bool = True
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Import Tensor at runtime to support both Rust-backed and stub tensors.
        from cakelamp import Tensor

        # Kaiming uniform initialization (same as PyTorch default for Linear)
        k = 1.0 / in_features
        bound = math.sqrt(k)

        # Use randn and scale, since the Rust Tensor may not have uniform()
        weight_data = Tensor.randn([out_features, in_features])
        # Scale to approximate uniform(-bound, bound)
        weight_data = weight_data * Tensor.full([out_features, in_features], bound)
        self.weight = Parameter(weight_data)

        if bias:
            bias_data = Tensor.randn([out_features])
            bias_data = bias_data * Tensor.full([out_features], bound)
            self.bias: Optional[Parameter] = Parameter(bias_data)
        else:
            self.bias = None

    def forward(self, x):
        """Forward pass: y = x @ W^T + b"""
        # x: (batch, in_features)  weight: (out_features, in_features)
        # output: (batch, out_features)
        out = x.matmul(self.weight.data.t())
        if self.bias is not None:
            out = out + self.bias.data
        return out

    def _extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )
