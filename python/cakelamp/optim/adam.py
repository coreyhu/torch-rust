"""Adam optimizer."""

from __future__ import annotations
from typing import Iterator
import math

from cakelamp.tensor import Tensor, _make_tensor
from cakelamp._cakelamp_core import RustTensor


class Adam:
    """Adam optimizer.

    Args:
        params: Iterator of parameters to optimize.
        lr: Learning rate (default: 0.001).
        betas: Coefficients for computing running averages (default: (0.9, 0.999)).
        eps: Term added for numerical stability (default: 1e-8).
    """

    def __init__(
        self,
        params,
        lr: float = 0.001,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.step_count = 0

        # Moment buffers
        self.m = [None] * len(self.params)  # First moment
        self.v = [None] * len(self.params)  # Second moment

    def step(self):
        """Perform a single optimization step."""
        self.step_count += 1
        t = self.step_count

        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            grad_data = param.grad._data
            shape = list(param._data.shape)
            numel = param.numel()

            if self.m[i] is None:
                self.m[i] = RustTensor([0.0] * numel, shape)
                self.v[i] = RustTensor([0.0] * numel, shape)

            # m = beta1 * m + (1 - beta1) * grad
            self.m[i] = self.m[i].mul_scalar(self.beta1).add(
                grad_data.mul_scalar(1.0 - self.beta1)
            )

            # v = beta2 * v + (1 - beta2) * grad^2
            grad_sq = grad_data.mul(grad_data)
            self.v[i] = self.v[i].mul_scalar(self.beta2).add(
                grad_sq.mul_scalar(1.0 - self.beta2)
            )

            # Bias correction
            m_hat = self.m[i].mul_scalar(1.0 / (1.0 - self.beta1 ** t))
            v_hat = self.v[i].mul_scalar(1.0 / (1.0 - self.beta2 ** t))

            # param = param - lr * m_hat / (sqrt(v_hat) + eps)
            v_sqrt = v_hat.sqrt().add_scalar(self.eps)
            update = m_hat.div(v_sqrt).mul_scalar(self.lr)
            param._data = param._data.sub(update)

    def zero_grad(self):
        """Zero out gradients for all parameters."""
        for param in self.params:
            param.grad = None
