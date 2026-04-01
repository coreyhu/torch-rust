"""Activation function modules."""

from __future__ import annotations

from cakelamp.nn.module import Module


class ReLU(Module):
    """Applies the rectified linear unit function element-wise: ReLU(x) = max(0, x).

    Mirrors torch.nn.ReLU.
    """

    def forward(self, x):
        return x.relu()

    def _extra_repr(self) -> str:
        return ""


class Sigmoid(Module):
    """Applies the sigmoid function element-wise: Sigmoid(x) = 1 / (1 + exp(-x)).

    Mirrors torch.nn.Sigmoid.
    """

    def forward(self, x):
        return x.sigmoid()

    def _extra_repr(self) -> str:
        return ""


class Tanh(Module):
    """Applies the hyperbolic tangent function element-wise.

    Mirrors torch.nn.Tanh.
    """

    def forward(self, x):
        return x.tanh()

    def _extra_repr(self) -> str:
        return ""


class Softmax(Module):
    """Applies the softmax function along a dimension.

    Args:
        dim: Dimension along which to compute softmax. Default: -1 (last dim).
    """

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # Numerically stable softmax: exp(x - max(x)) / sum(exp(x - max(x)))
        return x.softmax(dim=self.dim)

    def _extra_repr(self) -> str:
        return f"dim={self.dim}"


class LogSoftmax(Module):
    """Applies log(softmax(x)) along a dimension.

    Args:
        dim: Dimension along which to compute log_softmax. Default: -1 (last dim).
    """

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return x.log_softmax(dim=self.dim)

    def _extra_repr(self) -> str:
        return f"dim={self.dim}"
