"""Functional operations with autograd support."""

from __future__ import annotations
from typing import Optional

from cakelamp._cakelamp_core import RustTensor
from cakelamp.tensor import (
    Tensor, Function, _make_tensor, _prod,
)


# ── Activation functions ─────────────────────────────────────────

def relu(x: Tensor) -> Tensor:
    result = _make_tensor(x._data.relu())
    if x.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = ReluBackward(result, [x])
    return result


class ReluBackward(Function):
    def backward(self, grad_output: Tensor) -> list:
        (x,) = self.inputs
        # ReLU gradient: 1 if x > 0, else 0
        zero = RustTensor([0.0], [1])
        mask_data = x._data.maximum(zero)  # max(x, 0) — but we need binary mask
        # Actually we need: grad * (x > 0)
        # Use: relu(x) / (x + eps) but simpler to just check sign
        x_data = x._data.tolist()
        grad_data = grad_output._data.tolist()
        result = [g if xv > 0.0 else 0.0 for xv, g in zip(x_data, grad_data)]
        return [_make_tensor(RustTensor(result, list(x._data.shape)))]


def sigmoid(x: Tensor) -> Tensor:
    result = _make_tensor(x._data.sigmoid())
    if x.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = SigmoidBackward(result, [x], result)
    return result


class SigmoidBackward(Function):
    def __init__(self, output, inputs, sig_result):
        super().__init__(output, inputs)
        self.sig = sig_result

    def backward(self, grad_output: Tensor) -> list:
        # sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
        s = self.sig._data
        one_minus_s = RustTensor([1.0], [1]).sub(s)
        dsig = s.mul(one_minus_s)
        return [_make_tensor(grad_output._data.mul(dsig))]


def tanh(x: Tensor) -> Tensor:
    result = _make_tensor(x._data.tanh_())
    if x.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = TanhBackward(result, [x], result)
    return result


class TanhBackward(Function):
    def __init__(self, output, inputs, tanh_result):
        super().__init__(output, inputs)
        self.tanh_val = tanh_result

    def backward(self, grad_output: Tensor) -> list:
        # tanh'(x) = 1 - tanh(x)^2
        t = self.tanh_val._data
        t_sq = t.mul(t)
        one_minus_tsq = RustTensor([1.0], [1]).sub(t_sq)
        return [_make_tensor(grad_output._data.mul(one_minus_tsq))]


def exp(x: Tensor) -> Tensor:
    result = _make_tensor(x._data.exp())
    if x.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = ExpBackward(result, [x], result)
    return result


class ExpBackward(Function):
    def __init__(self, output, inputs, exp_result):
        super().__init__(output, inputs)
        self.exp_val = exp_result

    def backward(self, grad_output: Tensor) -> list:
        return [_make_tensor(grad_output._data.mul(self.exp_val._data))]


def log(x: Tensor) -> Tensor:
    result = _make_tensor(x._data.log())
    if x.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = LogBackward(result, [x])
    return result


class LogBackward(Function):
    def backward(self, grad_output: Tensor) -> list:
        (x,) = self.inputs
        return [_make_tensor(grad_output._data.div(x._data))]


def sqrt(x: Tensor) -> Tensor:
    result = _make_tensor(x._data.sqrt())
    if x.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = SqrtBackward(result, [x], result)
    return result


class SqrtBackward(Function):
    def __init__(self, output, inputs, sqrt_result):
        super().__init__(output, inputs)
        self.sqrt_val = sqrt_result

    def backward(self, grad_output: Tensor) -> list:
        # d/dx sqrt(x) = 0.5 / sqrt(x)
        half_inv_sqrt = self.sqrt_val._data.mul_scalar(2.0)
        return [_make_tensor(grad_output._data.div(half_inv_sqrt))]


# ── Softmax / LogSoftmax / Cross Entropy ─────────────────────────

def softmax(x: Tensor, dim: int = -1) -> Tensor:
    """Softmax along a dimension."""
    if dim < 0:
        dim = x.ndim + dim

    # Compute softmax: exp(x - max(x)) / sum(exp(x - max(x)))
    # Use Rust ops for efficiency
    x_data = x._data
    shape = list(x_data.shape)

    # Manual softmax: get max, subtract, exp, sum, div
    max_vals = _reduce_max(x_data, dim, keepdim=True)
    shifted = x_data.sub(max_vals)
    exp_vals = shifted.exp()
    sum_exp = exp_vals.sum_dim(dim, True)
    result_data = exp_vals.div(sum_exp)
    result = _make_tensor(result_data)

    if x.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = SoftmaxBackward(result, [x], result, dim)
    return result


class SoftmaxBackward(Function):
    def __init__(self, output, inputs, softmax_result, dim):
        super().__init__(output, inputs)
        self.softmax_val = softmax_result
        self.dim = dim

    def backward(self, grad_output: Tensor) -> list:
        s = self.softmax_val._data
        # d softmax_i / d x_j = s_i * (delta_ij - s_j)
        # grad = s * (grad_output - sum(grad_output * s, dim))
        gs = grad_output._data.mul(s)
        sum_gs = gs.sum_dim(self.dim, True)
        grad = s.mul(grad_output._data.sub(sum_gs))
        return [_make_tensor(grad)]


def log_softmax(x: Tensor, dim: int = -1) -> Tensor:
    """Log-softmax along a dimension."""
    if dim < 0:
        dim = x.ndim + dim

    x_data = x._data
    max_vals = _reduce_max(x_data, dim, keepdim=True)
    shifted = x_data.sub(max_vals)
    exp_vals = shifted.exp()
    sum_exp = exp_vals.sum_dim(dim, True)
    log_sum_exp = sum_exp.log()
    result_data = shifted.sub(log_sum_exp)
    result = _make_tensor(result_data)

    if x.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        # Store softmax for backward
        softmax_data = exp_vals.div(sum_exp)
        result.grad_fn = LogSoftmaxBackward(result, [x], _make_tensor(softmax_data), dim)
    return result


class LogSoftmaxBackward(Function):
    def __init__(self, output, inputs, softmax_result, dim):
        super().__init__(output, inputs)
        self.softmax_val = softmax_result
        self.dim = dim

    def backward(self, grad_output: Tensor) -> list:
        s = self.softmax_val._data
        sum_go = grad_output._data.sum_dim(self.dim, True)
        grad = grad_output._data.sub(s.mul(sum_go))
        return [_make_tensor(grad)]


def nll_loss(log_probs: Tensor, targets: Tensor) -> Tensor:
    """Negative log-likelihood loss.
    log_probs: (N, C) log probabilities
    targets: (N,) class indices
    Returns scalar mean loss.
    """
    n = log_probs.shape[0]
    target_list = targets._data.tolist()
    log_prob_data = log_probs._data.tolist()
    c = log_probs.shape[1]

    total_loss = 0.0
    for i in range(n):
        target_class = int(target_list[i])
        total_loss -= log_prob_data[i * c + target_class]

    loss_val = total_loss / n
    result = _make_tensor(RustTensor([loss_val], [1]))

    if log_probs.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = NLLLossBackward(result, [log_probs, targets])
    return result


class NLLLossBackward(Function):
    def backward(self, grad_output: Tensor) -> list:
        log_probs, targets = self.inputs
        n = log_probs.shape[0]
        c = log_probs.shape[1]
        target_list = targets._data.tolist()
        go = grad_output._data.tolist()[0]

        grad_data = [0.0] * (n * c)
        for i in range(n):
            target_class = int(target_list[i])
            grad_data[i * c + target_class] = -go / n

        return [_make_tensor(RustTensor(grad_data, [n, c])), None]


def cross_entropy_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Cross-entropy loss = nll_loss(log_softmax(logits), targets)."""
    log_probs = log_softmax(logits, dim=1)
    return nll_loss(log_probs, targets)


def mse_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Mean squared error loss."""
    diff = prediction - target
    sq = diff * diff
    return sq.mean()


# ── Linear ───────────────────────────────────────────────────────

def linear(input: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    """Linear transformation: output = input @ weight^T + bias."""
    # input: (N, in_features), weight: (out_features, in_features)
    output = input @ weight.t()
    if bias is not None:
        output = output + bias
    return output


# ── Internal helpers ─────────────────────────────────────────────

def _reduce_max(data: RustTensor, dim: int, keepdim: bool = True) -> RustTensor:
    """Reduce max along a dimension using Rust tensor ops."""
    shape = list(data.shape)
    dim_size = shape[dim]
    ndim = len(shape)

    # Build output shape
    out_shape = list(shape)
    out_shape[dim] = 1

    out_numel = 1
    for s in out_shape:
        out_numel *= s

    # Manual max reduction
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
    n = 1
    for s in shape:
        n *= s

    for _ in range(n):
        # Compute flat index in input
        flat_in = sum(indices[d] * strides[d] for d in range(ndim))

        # Compute flat index in output (dim index forced to 0)
        out_idx = list(indices)
        out_idx[dim] = 0
        flat_out = sum(out_idx[d] * out_strides[d] for d in range(ndim))

        val = all_data[flat_in]
        if val > result[flat_out]:
            result[flat_out] = val

        # Increment indices
        for d in range(ndim - 1, -1, -1):
            indices[d] += 1
            if indices[d] < shape[d]:
                break
            indices[d] = 0

    rt = RustTensor(result, out_shape)
    if not keepdim:
        rt = rt.squeeze(dim)
    return rt
