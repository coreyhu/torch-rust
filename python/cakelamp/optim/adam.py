"""Adam optimizer."""

from __future__ import annotations
import math

from cakelamp._cakelamp_core import Tensor as _RawTensor
import cakelamp._cakelamp_core as _core


class Adam:
    """Adam optimizer.

    Args:
        params: Iterable of parameters to optimize.
        lr: Learning rate (default: 0.001).
        betas: Coefficients for running averages (default: (0.9, 0.999)).
        eps: Term for numerical stability (default: 1e-8).
        weight_decay: Weight decay (L2 penalty) (default: 0).
    """

    def __init__(
        self,
        params,
        lr: float = 0.001,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0

        # First and second moment buffers
        self.m = [None] * len(self.params)
        self.v = [None] * len(self.params)

    def step(self):
        """Perform a single optimization step."""
        self.step_count += 1
        t = self.step_count

        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            grad = param.grad  # _RawTensor
            shape = list(param.data.shape)
            numel = param.data.numel

            # Weight decay
            if self.weight_decay != 0.0:
                grad = _core.add(grad, _core.mul(
                    param.data,
                    _RawTensor.full(shape, self.weight_decay)
                ))

            if self.m[i] is None:
                self.m[i] = _RawTensor.zeros(shape)
                self.v[i] = _RawTensor.zeros(shape)

            # m = beta1 * m + (1 - beta1) * grad
            m_scaled = _core.mul(self.m[i], _RawTensor.full(shape, self.beta1))
            g_scaled = _core.mul(grad, _RawTensor.full(shape, 1.0 - self.beta1))
            self.m[i] = _core.add(m_scaled, g_scaled)

            # v = beta2 * v + (1 - beta2) * grad^2
            v_scaled = _core.mul(self.v[i], _RawTensor.full(shape, self.beta2))
            grad_sq = _core.mul(grad, grad)
            g2_scaled = _core.mul(grad_sq, _RawTensor.full(shape, 1.0 - self.beta2))
            self.v[i] = _core.add(v_scaled, g2_scaled)

            # Bias correction
            bc1 = 1.0 / (1.0 - self.beta1 ** t)
            bc2 = 1.0 / (1.0 - self.beta2 ** t)
            m_hat = _core.mul(self.m[i], _RawTensor.full(shape, bc1))
            v_hat = _core.mul(self.v[i], _RawTensor.full(shape, bc2))

            # param = param - lr * m_hat / (sqrt(v_hat) + eps)
            v_sqrt = v_hat.sqrt()
            denom = _core.add(v_sqrt, _RawTensor.full(shape, self.eps))
            update = m_hat.__truediv__(denom)
            lr_update = _core.mul(update, _RawTensor.full(shape, self.lr))
            param.data = _core.add(param.data, lr_update.neg())

    def zero_grad(self):
        """Zero out gradients for all parameters."""
        for param in self.params:
            param.grad = None
