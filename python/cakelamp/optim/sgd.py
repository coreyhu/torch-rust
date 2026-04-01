"""Stochastic Gradient Descent optimizer, mirroring torch.optim.SGD."""

from __future__ import annotations

from typing import Any, Dict, Iterable

from cakelamp.optim.optimizer import Optimizer


class SGD(Optimizer):
    r"""Stochastic Gradient Descent optimizer with optional momentum and
    weight decay.

    Implements the update rule:
        v_t = momentum * v_{t-1} + grad + weight_decay * param
        param = param - lr * v_t

    With nesterov=True:
        param = param - lr * (grad + momentum * v_t)

    Args:
        params: Iterable of parameters to optimize or dicts defining
            parameter groups.
        lr: Learning rate (default: 1e-3).
        momentum: Momentum factor (default: 0).
        weight_decay: Weight decay (L2 penalty) (default: 0).
        dampening: Dampening for momentum (default: 0).
        nesterov: Enable Nesterov momentum (default: False).
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        dampening: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            dampening=dampening,
            nesterov=nesterov,
        )
        super().__init__(params, defaults)

    def step(self) -> None:
        """Perform a single SGD optimization step.

        Updates each parameter in-place using its gradient.
        Skips parameters without gradients.
        """
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            dampening = group["dampening"]
            nesterov = group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad

                # L2 weight decay: add weight_decay * param to gradient
                if weight_decay != 0:
                    grad = grad + p.data * weight_decay

                # Momentum
                if momentum != 0:
                    param_state = self.state.get(id(p))
                    if param_state is None:
                        param_state = {}
                        self.state[id(p)] = param_state
                        # First step: initialize momentum buffer with gradient
                        buf = grad.clone()
                        param_state["momentum_buffer"] = buf
                    else:
                        buf = param_state["momentum_buffer"]
                        # buf = momentum * buf + (1 - dampening) * grad
                        buf.mul_(momentum)
                        buf.add_(grad * (1.0 - dampening))

                    if nesterov:
                        # Nesterov: use grad + momentum * buf
                        grad = grad + buf * momentum
                    else:
                        grad = buf

                # Update: param = param - lr * grad
                p.data.add_(grad * (-lr))
