"""SGD optimizer for CakeLamp."""

from __future__ import annotations
from cakelamp._cakelamp_core import Tensor as _RawTensor
import cakelamp._cakelamp_core as _core


class SGD:
    """Stochastic Gradient Descent optimizer.

    Mirrors torch.optim.SGD (without momentum for simplicity).

    Args:
        params: Iterable of parameters to optimize.
        lr: Learning rate.
    """

    def __init__(self, params, lr=0.01):
        self.params = list(params)
        self.lr = lr

    def step(self):
        """Perform a single optimization step."""
        for p in self.params:
            if p.grad is None:
                continue
            # p.data -= lr * p.grad
            # We need to do this with raw tensor ops
            scaled_grad = _RawTensor(
                [g * self.lr for g in p.grad.tolist()],
                list(p.grad.shape)
            )
            p.data.sub_(scaled_grad)

    def zero_grad(self):
        """Zero all parameter gradients."""
        for p in self.params:
            p.zero_grad()
