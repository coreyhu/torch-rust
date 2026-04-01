"""SGD optimizer with optional momentum."""

from __future__ import annotations
from cakelamp._cakelamp_core import Tensor as _Raw
import cakelamp._cakelamp_core as _core


class SGD:
    """Stochastic Gradient Descent optimizer.

    Args:
        params: Iterable of parameters to optimize.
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

            grad = param.grad  # _RawTensor

            if self.momentum > 0:
                if self.velocities[i] is None:
                    self.velocities[i] = _Raw(grad.tolist(), list(grad.shape))
                else:
                    self.velocities[i].mul_scalar_(self.momentum)
                    self.velocities[i].add_(grad)
                grad = self.velocities[i]

            # param.data = param.data - lr * grad
            # Use: lr_tensor * grad via element-wise mul
            lr_tensor = _Raw.full(list(grad.shape), self.lr)
            update = _core.mul(lr_tensor, grad)
            param.data = param.data.__sub__(update)

    def zero_grad(self):
        """Zero out all parameter gradients."""
        for param in self.params:
            param.grad = None
