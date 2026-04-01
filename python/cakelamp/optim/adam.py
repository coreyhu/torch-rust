"""Adam optimizer, mirroring torch.optim.Adam.

Uses the CakeLamp raw tensor API for in-place parameter updates.
"""

from __future__ import annotations

import math
from typing import Any, Tuple

import cakelamp._cakelamp_core as _core
from cakelamp.optim.optimizer import Optimizer


def _scalar_mul(tensor, scalar: float):
    """Multiply a raw tensor by a scalar, returning new tensor."""
    s = _core.Tensor.full(list(tensor.shape), scalar)
    return _core.mul(tensor, s)


def _scalar_add(tensor, scalar: float):
    """Add a scalar to every element, returning new tensor."""
    s = _core.Tensor.full(list(tensor.shape), scalar)
    return _core.add(tensor, s)


class Adam(Optimizer):
    r"""Adam optimizer (Kingma & Ba, 2014).

    Args:
        params: Iterable of parameters to optimize.
        lr: Learning rate (default: 1e-3).
        betas: Coefficients for running averages (default: (0.9, 0.999)).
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
        """Perform a single Adam optimization step."""
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad  # Raw tensor

                # L2 weight decay
                if weight_decay != 0:
                    grad = _core.add(grad, _scalar_mul(p.data, weight_decay))

                # Get or initialize state
                param_state = self.state.get(id(p))
                if param_state is None:
                    param_state = {
                        "step": 0,
                        "exp_avg": _core.Tensor.zeros(list(p.data.shape)),
                        "exp_avg_sq": _core.Tensor.zeros(list(p.data.shape)),
                    }
                    self.state[id(p)] = param_state

                exp_avg = param_state["exp_avg"]
                exp_avg_sq = param_state["exp_avg_sq"]
                param_state["step"] += 1
                step = param_state["step"]

                # m_t = beta1 * m_{t-1} + (1 - beta1) * grad
                exp_avg.mul_scalar_(beta1)
                exp_avg.add_(_scalar_mul(grad, 1.0 - beta1))

                # v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2
                exp_avg_sq.mul_scalar_(beta2)
                exp_avg_sq.add_(_scalar_mul(_core.mul(grad, grad), 1.0 - beta2))

                # Bias correction
                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step

                step_size = lr / bias_correction1
                denom_correction = math.sqrt(bias_correction2)

                # denom = sqrt(v_t) / denom_correction + eps
                denom = _scalar_add(
                    _scalar_mul(exp_avg_sq.sqrt(), 1.0 / denom_correction),
                    eps,
                )

                # param -= step_size * m_t / denom
                update = _scalar_mul(exp_avg / denom, -step_size)
                p.data.add_(update)
