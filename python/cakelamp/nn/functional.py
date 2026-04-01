"""Functional API for neural network operations.

These are stateless functions that operate on AutogradTensors.
"""

from __future__ import annotations
from typing import Optional

from cakelamp.autograd import AutogradTensor, Function
from cakelamp._cakelamp_core import Tensor as _RawTensor
import cakelamp._cakelamp_core as _core


# ── Activation functions ─────────────────────────────────────────

def relu(x: AutogradTensor) -> AutogradTensor:
    """Apply ReLU activation."""
    return x.relu()


def sigmoid(x: AutogradTensor) -> AutogradTensor:
    """Apply sigmoid activation."""
    return x.sigmoid()


def tanh(x: AutogradTensor) -> AutogradTensor:
    """Apply tanh activation."""
    return x.tanh()


# ── Softmax / LogSoftmax ────────────────────────────────────────

def softmax(x: AutogradTensor, dim: int = -1) -> AutogradTensor:
    """Compute softmax along a dimension.

    softmax(x_i) = exp(x_i - max(x)) / sum(exp(x - max(x)))
    """
    if dim < 0:
        dim = len(x.shape) + dim
    return _SoftmaxFn.apply(x, dim)


class _SoftmaxFn(Function):
    @staticmethod
    def apply(x: AutogradTensor, dim: int) -> AutogradTensor:
        # Compute softmax using Rust ops for stability
        data = x.data
        max_vals = _reduce_max(data, dim, keepdim=True)
        shifted = _core.add(data, max_vals.neg())
        exp_vals = shifted.exp()
        sum_exp = exp_vals.sum(dim=dim, keepdim=True)
        result_data = exp_vals.__truediv__(sum_exp)

        needs_grad = x.requires_grad or x.grad_fn is not None
        fn = _SoftmaxFn()
        fn._result = result_data
        fn._dim = dim
        return AutogradTensor(
            result_data,
            requires_grad=needs_grad,
            grad_fn=fn if needs_grad else None,
            parents=[x],
        )

    def backward(self, grad_output):
        s = self._result
        gs = _core.mul(grad_output, s)
        sum_gs = gs.sum(dim=self._dim, keepdim=True)
        grad = _core.mul(s, _core.add(grad_output, sum_gs.neg()))
        return (grad,)


def log_softmax(x: AutogradTensor, dim: int = -1) -> AutogradTensor:
    """Compute log-softmax along a dimension."""
    if dim < 0:
        dim = len(x.shape) + dim
    return _LogSoftmaxFn.apply(x, dim)


class _LogSoftmaxFn(Function):
    @staticmethod
    def apply(x: AutogradTensor, dim: int) -> AutogradTensor:
        data = x.data
        max_vals = _reduce_max(data, dim, keepdim=True)
        shifted = _core.add(data, max_vals.neg())
        exp_vals = shifted.exp()
        sum_exp = exp_vals.sum(dim=dim, keepdim=True)
        log_sum_exp = sum_exp.log()
        result_data = _core.add(shifted, log_sum_exp.neg())

        needs_grad = x.requires_grad or x.grad_fn is not None
        fn = _LogSoftmaxFn()
        fn._softmax = exp_vals.__truediv__(sum_exp)
        fn._dim = dim
        return AutogradTensor(
            result_data,
            requires_grad=needs_grad,
            grad_fn=fn if needs_grad else None,
            parents=[x],
        )

    def backward(self, grad_output):
        s = self._softmax
        sum_go = grad_output.sum(dim=self._dim, keepdim=True)
        grad = _core.add(grad_output, _core.mul(s, sum_go).neg())
        return (grad,)


# ── Loss functions ───────────────────────────────────────────────

def nll_loss(log_probs: AutogradTensor, targets: AutogradTensor) -> AutogradTensor:
    """Negative log-likelihood loss.

    Args:
        log_probs: (N, C) log probabilities.
        targets: (N,) class indices (as floats).

    Returns:
        Scalar mean loss.
    """
    return _NLLLossFn.apply(log_probs, targets)


class _NLLLossFn(Function):
    @staticmethod
    def apply(log_probs: AutogradTensor, targets: AutogradTensor) -> AutogradTensor:
        lp = log_probs.data.tolist()
        tgt = targets.data.tolist()
        n = log_probs.shape[0]
        c = log_probs.shape[1]

        total_loss = 0.0
        for i in range(n):
            target_class = int(tgt[i])
            total_loss -= lp[i * c + target_class]

        result = _RawTensor([total_loss / n], [1])
        needs_grad = log_probs.requires_grad or log_probs.grad_fn is not None
        fn = _NLLLossFn()
        fn._n = n
        fn._c = c
        fn._targets = tgt
        return AutogradTensor(
            result,
            requires_grad=needs_grad,
            grad_fn=fn if needs_grad else None,
            parents=[log_probs, targets],
        )

    def backward(self, grad_output):
        go = grad_output.tolist()[0]
        grad_data = [0.0] * (self._n * self._c)
        for i in range(self._n):
            target_class = int(self._targets[i])
            grad_data[i * self._c + target_class] = -go / self._n
        return (_RawTensor(grad_data, [self._n, self._c]), None)


def cross_entropy(logits: AutogradTensor, targets: AutogradTensor) -> AutogradTensor:
    """Cross-entropy loss = nll_loss(log_softmax(logits, dim=1), targets)."""
    lp = log_softmax(logits, dim=1)
    return nll_loss(lp, targets)


def mse_loss(prediction: AutogradTensor, target: AutogradTensor) -> AutogradTensor:
    """Mean squared error loss."""
    diff = prediction - target
    sq = diff * diff
    return sq.mean()


# ── Linear function ──────────────────────────────────────────────

def linear(
    input: AutogradTensor,
    weight: AutogradTensor,
    bias: Optional[AutogradTensor] = None,
) -> AutogradTensor:
    """Apply linear transformation: output = input @ weight^T + bias."""
    output = input @ weight.t()
    if bias is not None:
        output = output + bias
    return output


# ── Dropout ──────────────────────────────────────────────────────

def dropout(x: AutogradTensor, p: float = 0.5, training: bool = True) -> AutogradTensor:
    """Apply dropout (only during training, no-op during eval)."""
    if not training or p == 0.0:
        return x
    # Generate random mask
    import random
    data = x.data.tolist()
    shape = list(x.shape)
    scale = 1.0 / (1.0 - p)
    masked = [v * scale if random.random() > p else 0.0 for v in data]
    return AutogradTensor(_RawTensor(masked, shape), requires_grad=x.requires_grad)


# ── Internal helpers ─────────────────────────────────────────────

def _reduce_max(data: _RawTensor, dim: int, keepdim: bool = True) -> _RawTensor:
    """Reduce max along a dimension using raw tensor ops."""
    shape = list(data.shape)
    dim_size = shape[dim]
    ndim = len(shape)

    out_shape = list(shape)
    out_shape[dim] = 1
    out_numel = 1
    for s in out_shape:
        out_numel *= s

    all_data = data.tolist()

    # Compute strides
    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]

    out_strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        out_strides[i] = out_strides[i + 1] * out_shape[i + 1]

    result = [float('-inf')] * out_numel
    indices = [0] * ndim
    total_n = 1
    for s in shape:
        total_n *= s

    for _ in range(total_n):
        flat_in = sum(indices[d] * strides[d] for d in range(ndim))
        out_idx = list(indices)
        out_idx[dim] = 0
        flat_out = sum(out_idx[d] * out_strides[d] for d in range(ndim))

        val = all_data[flat_in]
        if val > result[flat_out]:
            result[flat_out] = val

        for d in range(ndim - 1, -1, -1):
            indices[d] += 1
            if indices[d] < shape[d]:
                break
            indices[d] = 0

    rt = _RawTensor(result, out_shape)
    if not keepdim:
        rt = rt.squeeze(dim)
    return rt
