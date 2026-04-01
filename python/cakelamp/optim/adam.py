"""Adam optimizer."""

from __future__ import annotations
import math
from cakelamp._cakelamp_core import Tensor as _Raw
import cakelamp._cakelamp_core as _core


def _mul_scalar(t: _Raw, s: float) -> _Raw:
    """Multiply a raw tensor by a scalar."""
    return _core.mul(t, _Raw.full(list(t.shape), s))


class Adam:
    """Adam optimizer (Kingma & Ba, 2014).

    Args:
        params: Iterable of parameters to optimize.
        lr: Learning rate (default: 0.001).
        betas: Coefficients for running averages (default: (0.9, 0.999)).
        eps: Numerical stability term (default: 1e-8).
    """

    def __init__(self, params, lr: float = 0.001, betas=(0.9, 0.999), eps: float = 1e-8):
        self.params = list(params)
        self.lr = lr
        self.beta1 = betas[0]
        self.beta2 = betas[1]
        self.eps = eps
        self.t = 0
        self.m = [None] * len(self.params)
        self.v = [None] * len(self.params)

    def step(self):
        """Perform a single optimization step."""
        self.t += 1

        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            grad = param.grad
            shape = list(grad.shape)

            if self.m[i] is None:
                self.m[i] = _Raw.zeros(shape)
                self.v[i] = _Raw.zeros(shape)

            # m = beta1 * m + (1 - beta1) * grad
            self.m[i].mul_scalar_(self.beta1)
            scaled_grad = _mul_scalar(grad, 1.0 - self.beta1)
            self.m[i].add_(scaled_grad)

            # v = beta2 * v + (1 - beta2) * grad^2
            self.v[i].mul_scalar_(self.beta2)
            grad_sq = _core.mul(grad, grad)
            scaled_grad_sq = _mul_scalar(grad_sq, 1.0 - self.beta2)
            self.v[i].add_(scaled_grad_sq)

            # Bias correction
            m_hat = _mul_scalar(self.m[i], 1.0 / (1.0 - self.beta1 ** self.t))
            v_hat = _mul_scalar(self.v[i], 1.0 / (1.0 - self.beta2 ** self.t))

            # param = param - lr * m_hat / (sqrt(v_hat) + eps)
            v_sqrt = v_hat.sqrt()
            eps_tensor = _Raw.full(shape, self.eps)
            denom = _core.add(v_sqrt, eps_tensor)
            lr_m_hat = _mul_scalar(m_hat, self.lr)
            update = lr_m_hat.__truediv__(denom)
            param.data = param.data.__sub__(update)

    def zero_grad(self):
        """Zero out all parameter gradients."""
        for param in self.params:
            param.grad = None
