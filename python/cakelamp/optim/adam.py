"""Adam optimizer for CakeLamp."""

from __future__ import annotations
import math
from cakelamp._cakelamp_core import Tensor as _RawTensor
import cakelamp._cakelamp_core as _core


class Adam:
    """Adam optimizer (Kingma & Ba, 2014).

    Mirrors torch.optim.Adam.

    Args:
        params: Iterable of parameters to optimize.
        lr: Learning rate (default: 1e-3).
        betas: Coefficients for running averages (default: (0.9, 0.999)).
        eps: Numerical stability term (default: 1e-8).
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.t = 0  # step counter
        # State per parameter
        self.m = [None] * len(self.params)  # first moment
        self.v = [None] * len(self.params)  # second moment

    def step(self):
        """Perform a single Adam optimization step."""
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            grad = p.grad.tolist()
            shape = list(p.grad.shape)
            n = len(grad)

            # Initialize moments
            if self.m[i] is None:
                self.m[i] = [0.0] * n
                self.v[i] = [0.0] * n

            # Update moments
            for j in range(n):
                self.m[i][j] = self.beta1 * self.m[i][j] + (1 - self.beta1) * grad[j]
                self.v[i][j] = self.beta2 * self.v[i][j] + (1 - self.beta2) * grad[j] * grad[j]

            # Bias correction
            bc1 = 1.0 - self.beta1 ** self.t
            bc2 = 1.0 - self.beta2 ** self.t

            # Compute update
            update = [0.0] * n
            for j in range(n):
                m_hat = self.m[i][j] / bc1
                v_hat = self.v[i][j] / bc2
                update[j] = self.lr * m_hat / (math.sqrt(v_hat) + self.eps)

            update_tensor = _RawTensor(update, shape)
            p.data.sub_(update_tensor)

    def zero_grad(self):
        """Zero all parameter gradients."""
        for p in self.params:
            p.zero_grad()
