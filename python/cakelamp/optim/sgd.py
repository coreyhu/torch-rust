"""Stochastic Gradient Descent optimizer."""

from __future__ import annotations
from typing import Iterator

from cakelamp.tensor import Tensor, _make_tensor


class SGD:
    """SGD optimizer with optional momentum.

    Args:
        params: Iterator of parameters to optimize.
        lr: Learning rate.
        momentum: Momentum factor (default: 0).
    """

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.0):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.velocities = [None] * len(self.params)

    def step(self):
        """Perform a single optimization step."""
        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            grad = param.grad

            if self.momentum != 0.0:
                if self.velocities[i] is None:
                    # First step: v = grad
                    self.velocities[i] = grad.clone()
                else:
                    # v = momentum * v + grad
                    v = self.velocities[i]
                    v_data = v._data.mul_scalar(self.momentum).add(grad._data)
                    self.velocities[i] = _make_tensor(v_data)

                update = self.velocities[i]
            else:
                update = grad

            # param.data = param.data - lr * update
            new_data = _make_tensor(
                param._data.sub(update._data.mul_scalar(self.lr))
            )
            param._data = new_data._data

    def zero_grad(self):
        """Zero out gradients for all parameters."""
        for param in self.params:
            param.grad = None
