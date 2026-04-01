"""Functional API for CakeLamp (mirrors torch.nn.functional).

All functions operate on cakelamp.Tensor (AutogradTensor) and support
autograd since they compose differentiable ops.
"""

from __future__ import annotations
from typing import Optional
import cakelamp
from cakelamp.autograd import AutogradTensor as Tensor


def relu(x: Tensor) -> Tensor:
    """Apply ReLU element-wise."""
    return x.relu()


def sigmoid(x: Tensor) -> Tensor:
    """Apply sigmoid element-wise."""
    return x.sigmoid()


def tanh(x: Tensor) -> Tensor:
    """Apply tanh element-wise."""
    return x.tanh()


def log_softmax(x: Tensor, dim: int = -1) -> Tensor:
    """Numerically stable log-softmax along a dimension.

    log_softmax(x) = x - x_max - log(sum(exp(x - x_max)))
    """
    if dim < 0:
        dim = x.ndim + dim

    # Max for numerical stability (detached so no grad through max)
    # We do a simple Python-level max since AutogradTensor doesn't have .max()
    data = x.data.tolist()
    shape = list(x.shape)
    ndim = x.ndim

    # Compute max along dim
    dim_size = shape[dim]
    out_shape = list(shape)
    out_shape[dim] = 1
    out_numel = 1
    for s in out_shape:
        out_numel *= s

    max_data = []
    # Iterate output positions
    from cakelamp._cakelamp_core import Tensor as _Raw
    idx = [0] * ndim
    for _ in range(out_numel):
        max_val = float('-inf')
        for k in range(dim_size):
            idx[dim] = k
            val = x.data.tolist()[_flat_idx(idx, shape)]
            if val > max_val:
                max_val = val
        max_data.append(max_val)
        # Increment
        for d in range(ndim - 1, -1, -1):
            if d == dim:
                continue
            idx[d] += 1
            if idx[d] < shape[d]:
                break
            idx[d] = 0

    max_tensor = Tensor(_Raw(max_data, out_shape))

    # shifted = x - max (broadcast)
    shifted = x - max_tensor
    exp_shifted = shifted.exp()
    sum_exp = exp_shifted.sum(dim=dim, keepdim=True)
    log_sum_exp = sum_exp.log()
    return shifted - log_sum_exp


def softmax(x: Tensor, dim: int = -1) -> Tensor:
    """Softmax along a dimension."""
    return log_softmax(x, dim).exp()


def cross_entropy(input: Tensor, target: Tensor) -> Tensor:
    """Cross-entropy loss (combines log_softmax + NLL).

    Args:
        input: Logits of shape (N, C).
        target: Class indices as float tensor of shape (N,), values in [0, C).
    """
    log_probs = log_softmax(input, dim=1)

    n = input.shape[0]
    c = input.shape[1]
    target_data = target.data.tolist()

    # Build one-hot encoding
    from cakelamp._cakelamp_core import Tensor as _Raw
    one_hot_data = [0.0] * (n * c)
    for i in range(n):
        t_idx = int(target_data[i])
        one_hot_data[i * c + t_idx] = 1.0

    one_hot = Tensor(_Raw(one_hot_data, [n, c]))

    # NLL = -mean(sum(one_hot * log_probs, dim=1))
    # = -sum(one_hot * log_probs) / N
    nll = (one_hot * log_probs).sum()
    return nll * Tensor.full([1], -1.0 / n)


def nll_loss(input: Tensor, target: Tensor) -> Tensor:
    """Negative log-likelihood loss.

    Args:
        input: Log-probabilities of shape (N, C).
        target: Class indices as float tensor of shape (N,).
    """
    n = input.shape[0]
    c = input.shape[1]
    target_data = target.data.tolist()

    from cakelamp._cakelamp_core import Tensor as _Raw
    one_hot_data = [0.0] * (n * c)
    for i in range(n):
        t_idx = int(target_data[i])
        one_hot_data[i * c + t_idx] = 1.0

    one_hot = Tensor(_Raw(one_hot_data, [n, c]))
    nll = (one_hot * input).sum()
    return nll * Tensor.full([1], -1.0 / n)


def mse_loss(input: Tensor, target: Tensor) -> Tensor:
    """Mean squared error loss."""
    diff = input - target
    return (diff * diff).mean()


def _flat_idx(idx, shape):
    """Compute flat index from multi-dim index."""
    offset = 0
    stride = 1
    for d in range(len(shape) - 1, -1, -1):
        offset += idx[d] * stride
        stride *= shape[d]
    return offset
