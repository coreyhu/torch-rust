"""Loss functions for CakeLamp."""

from __future__ import annotations
from cakelamp.nn.module import Module
from cakelamp.autograd import AutogradTensor, Function
from cakelamp._cakelamp_core import Tensor as _RawTensor
import cakelamp._cakelamp_core as _core
import math


class MSELoss(Module):
    """Mean Squared Error loss."""

    def forward(self, prediction, target):
        diff = prediction - target
        return (diff * diff).mean()


class CrossEntropyLoss(Module):
    """Cross-entropy loss using a custom autograd Function.

    Input: (N, C) logits
    Target: (N,) integer class indices as f32

    Computes: -mean(log_softmax(logits)[i, target[i]])
    """

    def forward(self, logits, target):
        return _CrossEntropyFn.apply(logits, target)


class _CrossEntropyFn(Function):
    """Custom autograd function for cross-entropy loss.

    Forward: numerically stable log-softmax + NLL
    Backward: softmax - one_hot (the standard CE gradient)
    """

    @staticmethod
    def apply(logits: AutogradTensor, target: AutogradTensor) -> AutogradTensor:
        n = logits.shape[0]
        c = logits.shape[1]
        logits_data = logits.data.tolist()
        target_data = target.data.tolist() if isinstance(target, AutogradTensor) else target.tolist()

        # Compute softmax + loss in pure Python for numerical stability
        softmax_data = [0.0] * (n * c)
        loss = 0.0

        for i in range(n):
            row_start = i * c
            row = logits_data[row_start:row_start + c]

            # Numerically stable softmax
            max_val = max(row)
            exp_vals = [math.exp(x - max_val) for x in row]
            sum_exp = sum(exp_vals)

            for j in range(c):
                softmax_data[row_start + j] = exp_vals[j] / sum_exp

            # NLL: -log(softmax[target])
            target_idx = int(target_data[i])
            prob = softmax_data[row_start + target_idx]
            loss -= math.log(max(prob, 1e-10))

        loss /= n

        # Store softmax and target for backward
        fn = _CrossEntropyFn()
        fn._softmax = softmax_data
        fn._target = target_data
        fn._n = n
        fn._c = c
        fn._logits_shape = list(logits.shape)

        needs_grad = logits.requires_grad or logits.grad_fn is not None
        result = AutogradTensor(
            _RawTensor([loss], [1]),
            requires_grad=needs_grad,
            grad_fn=fn if needs_grad else None,
            parents=[logits, target] if needs_grad else [],
        )
        return result

    def backward(self, grad_output):
        n = self._n
        c = self._c

        # Gradient of cross-entropy w.r.t. logits:
        # dL/d(logits[i,j]) = (softmax[i,j] - one_hot[i,j]) / N
        grad_data = list(self._softmax)  # copy
        for i in range(n):
            target_idx = int(self._target[i])
            grad_data[i * c + target_idx] -= 1.0

        # Scale by 1/N and grad_output
        scale = grad_output.tolist()[0] / n
        grad_data = [g * scale for g in grad_data]

        grad_logits = _RawTensor(grad_data, self._logits_shape)
        return (grad_logits, None)  # No gradient for target
