"""Autograd Function base class and built-in differentiable operations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from cakelamp.tensor import Tensor


class Function:
    """Base class for autograd functions (nodes in the computation graph).

    Each Function records the forward operation and defines how to compute
    gradients in the backward pass. Subclasses must implement:
    - forward(*args) -> result tensor data
    - backward(grad_output) -> tuple of gradients for each input
    """

    def __init__(self) -> None:
        # Will be set during apply()
        self.saved_tensors: list[Any] = []
        self.saved_values: dict[str, Any] = {}
        self.inputs: list[Optional[Tensor]] = []

    def save_for_backward(self, *tensors: Any) -> None:
        """Save tensors needed for backward computation."""
        self.saved_tensors = list(tensors)

    def forward(self, *args: Any) -> Any:
        raise NotImplementedError

    def backward(self, grad_output: Any) -> Tuple[Any, ...]:
        raise NotImplementedError


# ── Built-in Functions ─────────────────────────────────────────


class AddFunction(Function):
    """f(a, b) = a + b"""

    def forward(self, a, b):
        self.save_for_backward(a, b)
        from cakelamp._tensor_backend import raw_add
        return raw_add(a, b)

    def backward(self, grad_output):
        a_raw, b_raw = self.saved_tensors
        # d(a+b)/da = 1, d(a+b)/db = 1
        grad_a = _unbroadcast(grad_output, a_raw.shape)
        grad_b = _unbroadcast(grad_output, b_raw.shape)
        return grad_a, grad_b


class SubFunction(Function):
    """f(a, b) = a - b"""

    def forward(self, a, b):
        self.save_for_backward(a, b)
        from cakelamp._tensor_backend import raw_sub
        return raw_sub(a, b)

    def backward(self, grad_output):
        a_raw, b_raw = self.saved_tensors
        from cakelamp._tensor_backend import raw_neg
        grad_a = _unbroadcast(grad_output, a_raw.shape)
        grad_b = _unbroadcast(raw_neg(grad_output), b_raw.shape)
        return grad_a, grad_b


class MulFunction(Function):
    """f(a, b) = a * b"""

    def forward(self, a, b):
        self.save_for_backward(a, b)
        from cakelamp._tensor_backend import raw_mul
        return raw_mul(a, b)

    def backward(self, grad_output):
        a_raw, b_raw = self.saved_tensors
        from cakelamp._tensor_backend import raw_mul
        # d(a*b)/da = b, d(a*b)/db = a
        grad_a = _unbroadcast(raw_mul(grad_output, b_raw), a_raw.shape)
        grad_b = _unbroadcast(raw_mul(grad_output, a_raw), b_raw.shape)
        return grad_a, grad_b


class DivFunction(Function):
    """f(a, b) = a / b"""

    def forward(self, a, b):
        self.save_for_backward(a, b)
        from cakelamp._tensor_backend import raw_div
        return raw_div(a, b)

    def backward(self, grad_output):
        a_raw, b_raw = self.saved_tensors
        from cakelamp._tensor_backend import raw_mul, raw_div, raw_neg, raw_mul_scalar
        # d(a/b)/da = 1/b
        grad_a = _unbroadcast(raw_div(grad_output, b_raw), a_raw.shape)
        # d(a/b)/db = -a/b^2
        b_sq = raw_mul(b_raw, b_raw)
        grad_b = _unbroadcast(raw_neg(raw_div(raw_mul(grad_output, a_raw), b_sq)), b_raw.shape)
        return grad_a, grad_b


class PowFunction(Function):
    """f(a, exp) = a ** exp (only supports constant exponent for now)."""

    def forward(self, a, exp_val: float):
        self.save_for_backward(a)
        self.saved_values["exp"] = exp_val
        from cakelamp._tensor_backend import RawTensor, raw_pow
        exp_tensor = RawTensor.full(list(a.shape), exp_val)
        return raw_pow(a, exp_tensor)

    def backward(self, grad_output):
        (a_raw,) = self.saved_tensors
        exp_val = self.saved_values["exp"]
        from cakelamp._tensor_backend import RawTensor, raw_pow, raw_mul, raw_mul_scalar
        # d(a^n)/da = n * a^(n-1)
        exp_m1 = RawTensor.full(list(a_raw.shape), exp_val - 1.0)
        grad_a = raw_mul(raw_mul_scalar(raw_pow(a_raw, exp_m1), exp_val), grad_output)
        return (grad_a,)


class NegFunction(Function):
    """f(a) = -a"""

    def forward(self, a):
        from cakelamp._tensor_backend import raw_neg
        return raw_neg(a)

    def backward(self, grad_output):
        from cakelamp._tensor_backend import raw_neg
        return (raw_neg(grad_output),)


class ExpFunction(Function):
    """f(a) = exp(a)"""

    def forward(self, a):
        from cakelamp._tensor_backend import raw_exp
        result = raw_exp(a)
        self.saved_values["result"] = result
        return result

    def backward(self, grad_output):
        from cakelamp._tensor_backend import raw_mul
        # d(exp(a))/da = exp(a)
        return (raw_mul(grad_output, self.saved_values["result"]),)


class LogFunction(Function):
    """f(a) = log(a)"""

    def forward(self, a):
        self.save_for_backward(a)
        from cakelamp._tensor_backend import raw_log
        return raw_log(a)

    def backward(self, grad_output):
        (a_raw,) = self.saved_tensors
        from cakelamp._tensor_backend import raw_div
        # d(log(a))/da = 1/a
        return (raw_div(grad_output, a_raw),)


class ReluFunction(Function):
    """f(a) = max(0, a)"""

    def forward(self, a):
        self.save_for_backward(a)
        from cakelamp._tensor_backend import raw_relu
        return raw_relu(a)

    def backward(self, grad_output):
        (a_raw,) = self.saved_tensors
        from cakelamp._tensor_backend import RawTensor
        # d(relu(a))/da = 1 if a > 0 else 0
        mask_data = [1.0 if x > 0 else 0.0 for x in a_raw.to_list()]
        mask = RawTensor.from_data(mask_data, list(a_raw.shape))
        from cakelamp._tensor_backend import raw_mul
        return (raw_mul(grad_output, mask),)


class SigmoidFunction(Function):
    """f(a) = sigmoid(a)"""

    def forward(self, a):
        from cakelamp._tensor_backend import raw_sigmoid
        result = raw_sigmoid(a)
        self.saved_values["result"] = result
        return result

    def backward(self, grad_output):
        from cakelamp._tensor_backend import raw_mul, raw_sub, RawTensor
        sig = self.saved_values["result"]
        ones = RawTensor.ones(list(sig.shape))
        # d(sigmoid)/da = sigmoid * (1 - sigmoid)
        sig_grad = raw_mul(sig, raw_sub(ones, sig))
        return (raw_mul(grad_output, sig_grad),)


class TanhFunction(Function):
    """f(a) = tanh(a)"""

    def forward(self, a):
        from cakelamp._tensor_backend import raw_tanh
        result = raw_tanh(a)
        self.saved_values["result"] = result
        return result

    def backward(self, grad_output):
        from cakelamp._tensor_backend import raw_mul, raw_sub, RawTensor
        tanh_val = self.saved_values["result"]
        ones = RawTensor.ones(list(tanh_val.shape))
        # d(tanh)/da = 1 - tanh^2
        tanh_sq = raw_mul(tanh_val, tanh_val)
        grad = raw_mul(grad_output, raw_sub(ones, tanh_sq))
        return (grad,)


class MatmulFunction(Function):
    """f(A, B) = A @ B  (2-D matrix multiply)"""

    def forward(self, a, b):
        self.save_for_backward(a, b)
        from cakelamp._tensor_backend import raw_matmul
        return raw_matmul(a, b)

    def backward(self, grad_output):
        a_raw, b_raw = self.saved_tensors
        from cakelamp._tensor_backend import raw_matmul
        # d(A@B)/dA = grad @ B^T
        # d(A@B)/dB = A^T @ grad
        grad_a = raw_matmul(grad_output, b_raw.t())
        grad_b = raw_matmul(a_raw.t(), grad_output)
        return grad_a, grad_b


class SumFunction(Function):
    """f(a) = sum(a)"""

    def forward(self, a):
        self.saved_values["input_shape"] = list(a.shape)
        from cakelamp._tensor_backend import raw_sum
        return raw_sum(a)

    def backward(self, grad_output):
        from cakelamp._tensor_backend import RawTensor, _broadcast_to
        input_shape = self.saved_values["input_shape"]
        # Gradient of sum is all ones scaled by upstream grad
        return (_broadcast_to(grad_output, input_shape),)


class SumDimFunction(Function):
    """f(a) = sum(a, dim=d)"""

    def forward(self, a, dim: int, keepdim: bool):
        self.saved_values["input_shape"] = list(a.shape)
        self.saved_values["dim"] = dim
        self.saved_values["keepdim"] = keepdim
        from cakelamp._tensor_backend import raw_sum_dim
        return raw_sum_dim(a, dim, keepdim)

    def backward(self, grad_output):
        from cakelamp._tensor_backend import _broadcast_to
        input_shape = self.saved_values["input_shape"]
        dim = self.saved_values["dim"]
        keepdim = self.saved_values["keepdim"]

        grad = grad_output
        if not keepdim:
            # Re-insert the reduced dimension for broadcasting
            new_shape = list(grad.shape)
            new_strides = list(grad.strides)
            new_shape.insert(dim, 1)
            new_strides.insert(dim, 0)
            from cakelamp._tensor_backend import RawTensor
            grad = RawTensor(grad.storage, new_shape, new_strides, grad.storage_offset)

        return (_broadcast_to(grad, input_shape),)


class MeanFunction(Function):
    """f(a) = mean(a)"""

    def forward(self, a):
        self.saved_values["input_shape"] = list(a.shape)
        self.saved_values["numel"] = a.numel
        from cakelamp._tensor_backend import raw_mean
        return raw_mean(a)

    def backward(self, grad_output):
        from cakelamp._tensor_backend import RawTensor, _broadcast_to, raw_mul_scalar
        input_shape = self.saved_values["input_shape"]
        n = self.saved_values["numel"]
        expanded = _broadcast_to(grad_output, input_shape)
        return (raw_mul_scalar(expanded, 1.0 / n),)


class ReshapeFunction(Function):
    """f(a) = reshape(a, new_shape)"""

    def forward(self, a, new_shape):
        self.saved_values["input_shape"] = list(a.shape)
        return a.reshape(list(new_shape))

    def backward(self, grad_output):
        return (grad_output.reshape(self.saved_values["input_shape"]),)


class TransposeFunction(Function):
    """f(a) = transpose(a, dim0, dim1)"""

    def forward(self, a, dim0, dim1):
        self.saved_values["dim0"] = dim0
        self.saved_values["dim1"] = dim1
        return a.transpose(dim0, dim1)

    def backward(self, grad_output):
        # Transpose is its own inverse
        return (grad_output.transpose(
            self.saved_values["dim0"],
            self.saved_values["dim1"]
        ),)


class MulScalarFunction(Function):
    """f(a, s) = a * s"""

    def forward(self, a, scalar: float):
        self.saved_values["scalar"] = scalar
        from cakelamp._tensor_backend import raw_mul_scalar
        return raw_mul_scalar(a, scalar)

    def backward(self, grad_output):
        from cakelamp._tensor_backend import raw_mul_scalar
        return (raw_mul_scalar(grad_output, self.saved_values["scalar"]),)


# ── Helper: un-broadcast gradient ──────────────────────────────

def _unbroadcast(grad: Any, target_shape: list[int]) -> Any:
    """Sum-reduce grad to match target_shape, undoing broadcasting."""
    from cakelamp._tensor_backend import raw_sum_dim

    grad_shape = list(grad.shape)
    if grad_shape == target_shape:
        return grad

    # Pad target_shape on the left with 1s to match ndim
    ndim = len(grad_shape)
    target_padded = [1] * (ndim - len(target_shape)) + list(target_shape)

    result = grad
    # Sum over dimensions that were broadcast
    # Process from left to right, adjusting for removed dims
    dims_to_sum = []
    for i in range(ndim):
        if target_padded[i] == 1 and grad_shape[i] > 1:
            dims_to_sum.append(i)

    # Sum in reverse order to keep dimension indices valid
    for dim in reversed(dims_to_sum):
        result = raw_sum_dim(result, dim, keepdim=True)

    # Reshape to target
    return result.reshape(list(target_shape))
