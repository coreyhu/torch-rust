"""Stochastic Gradient Descent optimizer."""

from __future__ import annotations
from cakelamp._cakelamp_core import Tensor as _RawTensor
import cakelamp._cakelamp_core as _core


class SGD:
    """SGD optimizer with optional momentum.

    Args:
        params: Iterable of parameters to optimize.
        lr: Learning rate.
        momentum: Momentum factor (default: 0).
        weight_decay: Weight decay (L2 penalty) (default: 0).
    """

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.0,
                 weight_decay: float = 0.0):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities = [None] * len(self.params)

    def step(self):
        """Perform a single optimization step."""
        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            grad = param.grad  # This is a _RawTensor

            # Weight decay
            if self.weight_decay != 0.0:
                grad = _core.add(grad, _core.mul(
                    param.data,
                    _RawTensor.full(list(param.data.shape), self.weight_decay)
                ))

            if self.momentum != 0.0:
                if self.velocities[i] is None:
                    # First step: v = grad
                    self.velocities[i] = _RawTensor(
                        grad.tolist(), list(grad.shape)
                    )
                else:
                    # v = momentum * v + grad
                    v_scaled = _core.mul(
                        self.velocities[i],
                        _RawTensor.full(list(self.velocities[i].shape), self.momentum)
                    )
                    self.velocities[i] = _core.add(v_scaled, grad)

                update = self.velocities[i]
            else:
                update = grad

            # param.data = param.data - lr * update
            lr_tensor = _RawTensor.full(list(update.shape), self.lr)
            scaled = _core.mul(update, lr_tensor)
            param.data = _core.add(param.data, scaled.neg())

    def zero_grad(self):
        """Zero out gradients for all parameters."""
        for param in self.params:
            param.grad = None
