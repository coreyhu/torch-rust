"""Adam optimizer, mirroring torch.optim.Adam."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Tuple

from cakelamp.optim.optimizer import Optimizer


class Adam(Optimizer):
    r"""Adam optimizer (Kingma & Ba, 2014).

    Implements the update rule:
        m_t = beta1 * m_{t-1} + (1 - beta1) * grad
        v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2
        m_hat = m_t / (1 - beta1^t)
        v_hat = v_t / (1 - beta2^t)
        param = param - lr * m_hat / (sqrt(v_hat) + eps)

    Args:
        params: Iterable of parameters to optimize or dicts defining
            parameter groups.
        lr: Learning rate (default: 1e-3).
        betas: Coefficients for computing running averages of gradient
            and its square (default: (0.9, 0.999)).
        eps: Term added to denominator for numerical stability (default: 1e-8).
        weight_decay: Weight decay (L2 penalty) (default: 0).
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self) -> None:
        """Perform a single Adam optimization step.

        Updates each parameter in-place using its gradient and
        running moment estimates.
        """
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad

                # L2 weight decay
                if weight_decay != 0:
                    grad = grad + p.data * weight_decay

                # Get or initialize state for this parameter
                param_state = self.state.get(id(p))
                if param_state is None:
                    param_state = {
                        "step": 0,
                        "exp_avg": grad.zeros_like(),     # m_t (first moment)
                        "exp_avg_sq": grad.zeros_like(),  # v_t (second moment)
                    }
                    self.state[id(p)] = param_state

                exp_avg = param_state["exp_avg"]
                exp_avg_sq = param_state["exp_avg_sq"]
                param_state["step"] += 1
                step = param_state["step"]

                # Update biased first moment estimate
                # m_t = beta1 * m_{t-1} + (1 - beta1) * grad
                exp_avg.mul_(beta1)
                exp_avg.add_(grad * (1.0 - beta1))

                # Update biased second raw moment estimate
                # v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2
                exp_avg_sq.mul_(beta2)
                exp_avg_sq.add_((grad * grad) * (1.0 - beta2))

                # Bias correction
                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step

                # Corrected estimates
                step_size = lr / bias_correction1
                denom_correction = math.sqrt(bias_correction2)

                # param = param - step_size * m_t / (sqrt(v_t) / denom_correction + eps)
                # Equivalent to: param -= lr * m_hat / (sqrt(v_hat) + eps)
                denom = exp_avg_sq.sqrt() / denom_correction + eps
                p.data.add_((exp_avg / denom) * (-step_size))
