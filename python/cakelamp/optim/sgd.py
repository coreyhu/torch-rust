"""Stochastic Gradient Descent optimizer, mirroring torch.optim.SGD.

Uses the CakeLamp raw tensor API for in-place parameter updates.
Available ops:
- _core.add(a, b), _core.mul(a, b) for element-wise ops
- tensor.add_(other), tensor.sub_(other) for in-place
- tensor.mul_scalar_(s) for in-place scalar multiply
- Tensor.full(shape, val) for scalar tensor creation
"""

from __future__ import annotations

from typing import Any

import cakelamp._cakelamp_core as _core
from cakelamp.optim.optimizer import Optimizer


def _scalar_mul(tensor, scalar: float):
    """Multiply a raw tensor by a scalar, returning new tensor."""
    s = _core.Tensor.full(list(tensor.shape), scalar)
    return _core.mul(tensor, s)


def _clone(tensor):
    """Clone a raw tensor by copying data."""
    return _core.Tensor(tensor.tolist(), list(tensor.shape))


class SGD(Optimizer):
    r"""Stochastic Gradient Descent with optional momentum and weight decay.

    Args:
        params: Iterable of parameters to optimize.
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
            lr=lr, momentum=momentum, weight_decay=weight_decay,
            dampening=dampening, nesterov=nesterov,
        )
        super().__init__(params, defaults)

    def step(self) -> None:
        """Perform a single SGD optimization step."""
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            dampening = group["dampening"]
            nesterov = group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad  # Raw tensor

                # L2 weight decay
                if weight_decay != 0:
                    grad = _core.add(grad, _scalar_mul(p.data, weight_decay))

                # Momentum
                if momentum != 0:
                    param_state = self.state.get(id(p))
                    if param_state is None:
                        param_state = {}
                        self.state[id(p)] = param_state
                        buf = _clone(grad)
                        param_state["momentum_buffer"] = buf
                    else:
                        buf = param_state["momentum_buffer"]
                        buf.mul_scalar_(momentum)
                        buf.add_(_scalar_mul(grad, 1.0 - dampening))

                    if nesterov:
                        grad = _core.add(grad, _scalar_mul(buf, momentum))
                    else:
                        grad = buf

                # Update: param -= lr * grad
                p.data.add_(_scalar_mul(grad, -lr))
