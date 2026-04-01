"""Reverse-mode automatic differentiation for CakeLamp.

The computation graph is built eagerly in Python (like PyTorch).
Backward ops call into the Rust backend for the heavy lifting.
"""

from __future__ import annotations
from typing import Optional, List, Tuple, Callable
from cakelamp._cakelamp_core import Tensor as _RawTensor
import cakelamp._cakelamp_core as _core


class Function:
    """Base class for differentiable operations (graph nodes).

    Each Function records which tensors were inputs (for use during
    backward) and produces output tensor(s) with grad_fn pointing to it.
    """

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def backward(self, grad_output: _RawTensor) -> Tuple[Optional[_RawTensor], ...]:
        raise NotImplementedError


class AutogradTensor:
    """Tensor wrapper that tracks computation graph for autograd.

    Attributes:
        data: The underlying Rust tensor.
        requires_grad: Whether to track gradients for this tensor.
        grad: Accumulated gradient (set after backward()).
        grad_fn: The Function that produced this tensor (None for leaf tensors).
        _parents: Parent AutogradTensors in the computation graph.
    """

    def __init__(
        self,
        data,
        shape=None,
        requires_grad: bool = False,
        grad_fn: Optional[Function] = None,
        parents: Optional[List["AutogradTensor"]] = None,
    ):
        if isinstance(data, _RawTensor):
            self.data = data
        elif isinstance(data, (list, tuple)):
            if shape is None:
                raise ValueError("shape is required when data is a list")
            self.data = _RawTensor(data, shape)
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")
        self.requires_grad = requires_grad
        self.grad: Optional[_RawTensor] = None
        self.grad_fn = grad_fn
        self._parents = parents or []

    # ── Constructors ────────────────────────────────────────────────

    @staticmethod
    def from_data(data, shape, requires_grad=False):
        return AutogradTensor(_RawTensor(data, shape), requires_grad=requires_grad)

    @staticmethod
    def zeros(shape, requires_grad=False):
        return AutogradTensor(_RawTensor.zeros(shape), requires_grad=requires_grad)

    @staticmethod
    def ones(shape, requires_grad=False):
        return AutogradTensor(_RawTensor.ones(shape), requires_grad=requires_grad)

    @staticmethod
    def rand(shape, requires_grad=False):
        return AutogradTensor(_RawTensor.rand(shape), requires_grad=requires_grad)

    @staticmethod
    def randn(shape, requires_grad=False):
        return AutogradTensor(_RawTensor.randn(shape), requires_grad=requires_grad)

    @staticmethod
    def eye(n, requires_grad=False):
        return AutogradTensor(_RawTensor.eye(n), requires_grad=requires_grad)

    @staticmethod
    def full(shape, value, requires_grad=False):
        return AutogradTensor(_RawTensor.full(shape, value), requires_grad=requires_grad)

    @staticmethod
    def arange(start, end, step=1.0, requires_grad=False):
        return AutogradTensor(_RawTensor.arange(start, end, step), requires_grad=requires_grad)

    # ── Properties ──────────────────────────────────────────────────

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def numel(self):
        return self.data.numel

    def item(self):
        return self.data.item()

    def tolist(self):
        return self.data.tolist()

    def is_contiguous(self):
        return self.data.is_contiguous()

    def detach(self):
        """Return a new tensor sharing data but not tracking gradients."""
        return AutogradTensor(self.data, requires_grad=False)

    def argmax(self, dim):
        return AutogradTensor(self.data.argmax(dim))

    def eq(self, other):
        if isinstance(other, AutogradTensor):
            return AutogradTensor(self.data.eq(other.data))
        return AutogradTensor(self.data.eq(other))

    @property
    def strides(self):
        return self.data.strides

    # ── Backward pass ───────────────────────────────────────────────

    def backward(self, grad_output: Optional[_RawTensor] = None):
        """Compute gradients via reverse-mode AD."""
        if not self.requires_grad and self.grad_fn is None:
            raise RuntimeError("backward() called on non-grad tensor with no grad_fn")

        if grad_output is None:
            # Default: gradient of scalar loss = 1.0
            assert self.data.numel == 1, (
                "backward() without grad_output requires scalar tensor"
            )
            grad_output = _RawTensor.ones([1])

        # Topological sort (reverse post-order)
        topo_order = []
        visited = set()

        def topo_sort(tensor: AutogradTensor):
            if id(tensor) in visited:
                return
            visited.add(id(tensor))
            for parent in tensor._parents:
                topo_sort(parent)
            topo_order.append(tensor)

        topo_sort(self)
        topo_order.reverse()  # Now in reverse topological order

        # Initialize gradients
        grad_map = {id(self): grad_output}

        for tensor in topo_order:
            grad = grad_map.get(id(tensor))
            if grad is None:
                continue

            # Accumulate for leaf tensors
            if tensor.requires_grad and tensor.grad_fn is None:
                if tensor.grad is None:
                    tensor.grad = _RawTensor.zeros(tensor.data.shape)
                tensor.grad.add_(
                    _reduce_grad_to_shape(grad, tensor.data.shape)
                )

            # Propagate through grad_fn
            if tensor.grad_fn is not None:
                parent_grads = tensor.grad_fn.backward(grad)
                for parent, pg in zip(tensor._parents, parent_grads):
                    if pg is not None and (parent.requires_grad or parent.grad_fn is not None):
                        existing = grad_map.get(id(parent))
                        if existing is None:
                            grad_map[id(parent)] = pg
                        else:
                            grad_map[id(parent)] = _core.add(
                                _reduce_grad_to_shape(existing, parent.data.shape),
                                _reduce_grad_to_shape(pg, parent.data.shape),
                            )

    def zero_grad(self):
        """Reset gradient to None."""
        self.grad = None

    # ── Operator overloading ────────────────────────────────────────

    def __add__(self, other):
        if isinstance(other, (int, float)):
            other = AutogradTensor(_RawTensor.full(self.data.shape, float(other)))
        return _AddFn.apply(self, other)

    def __radd__(self, other):
        if isinstance(other, (int, float)):
            other = AutogradTensor(_RawTensor.full(self.data.shape, float(other)))
        return _AddFn.apply(other, self)

    def __sub__(self, other):
        if isinstance(other, (int, float)):
            other = AutogradTensor(_RawTensor.full(self.data.shape, float(other)))
        return _SubFn.apply(self, other)

    def __rsub__(self, other):
        if isinstance(other, (int, float)):
            other = AutogradTensor(_RawTensor.full(self.data.shape, float(other)))
        return _SubFn.apply(other, self)

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            other = AutogradTensor(_RawTensor.full(self.data.shape, float(other)))
        return _MulFn.apply(self, other)

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            other = AutogradTensor(_RawTensor.full(self.data.shape, float(other)))
        return _MulFn.apply(other, self)

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            other = AutogradTensor(_RawTensor.full(self.data.shape, float(other)))
        return _DivFn.apply(self, other)

    def __neg__(self):
        return _NegFn.apply(self)

    def __matmul__(self, other):
        return _MatMulFn.apply(self, other)

    def __repr__(self):
        data = self.data.tolist()
        if len(data) <= 20:
            return f"Tensor(data={data}, shape={self.shape}, requires_grad={self.requires_grad})"
        return f"Tensor(data=[{data[0]}, {data[1]}, ... {len(data)-2} more], shape={self.shape}, requires_grad={self.requires_grad})"

    def __len__(self):
        if self.data.ndim == 0:
            return 1
        return self.data.shape[0]

    # ── Op methods ──────────────────────────────────────────────────

    def matmul(self, other):
        return _MatMulFn.apply(self, other)

    def mm(self, other):
        return _MatMulFn.apply(self, other)

    def t(self):
        return _TransposeFn.apply(self)

    def transpose(self, dim0, dim1):
        return _TransposeDimFn.apply(self, dim0, dim1)

    def reshape(self, shape):
        return _ReshapeFn.apply(self, shape)

    def sum(self, dim=None, keepdim=False):
        if dim is not None:
            return _SumDimFn.apply(self, dim, keepdim)
        return _SumFn.apply(self)

    def mean(self, dim=None, keepdim=False):
        if dim is not None:
            return _MeanDimFn.apply(self, dim, keepdim)
        return _MeanFn.apply(self)

    def exp(self):
        return _ExpFn.apply(self)

    def log(self):
        return _LogFn.apply(self)

    def relu(self):
        return _ReLUFn.apply(self)

    def sigmoid(self):
        return _SigmoidFn.apply(self)

    def tanh(self):
        return _TanhFn.apply(self)

    def unsqueeze(self, dim):
        return _UnsqueezeFn.apply(self, dim)

    def squeeze(self, dim=None):
        return _SqueezeFn.apply(self, dim)

    # ── In-place ops (no grad tracking) ─────────────────────────────

    def add_(self, other):
        if isinstance(other, AutogradTensor):
            self.data.add_(other.data)
        else:
            self.data.add_(other)

    def sub_(self, other):
        if isinstance(other, AutogradTensor):
            self.data.sub_(other.data)
        else:
            self.data.sub_(other)

    def mul_scalar_(self, s: float):
        self.data.mul_scalar_(s)


# ── Helper: reduce gradient to match shape ──────────────────────────

def _reduce_grad_to_shape(grad: _RawTensor, target_shape) -> _RawTensor:
    """Reduce a gradient tensor to match target shape (undo broadcasting)."""
    target_shape = list(target_shape)
    grad_shape = list(grad.shape)

    if grad_shape == target_shape:
        return grad

    # Save original target ndim BEFORE padding
    orig_ndim = len(target_shape)
    orig_target_shape = list(target_shape)

    # Pad target shape with leading 1s to match ndim
    while len(target_shape) < len(grad_shape):
        target_shape = [1] + target_shape

    # Sum over dimensions that were broadcast
    result = grad
    for i, (gs, ts) in enumerate(zip(grad_shape, target_shape)):
        if ts == 1 and gs != 1:
            result = result.sum(dim=i, keepdim=True)

    # Remove leading dims if target had fewer dims
    while len(list(result.shape)) > orig_ndim:
        result = result.squeeze(0)

    # Reshape to original (unpadded) target shape
    if list(result.shape) != orig_target_shape:
        result = result.reshape(orig_target_shape)

    return result


# ── Function implementations ────────────────────────────────────────

class _AddFn(Function):
    @staticmethod
    def apply(a: AutogradTensor, b: AutogradTensor) -> AutogradTensor:
        result_data = _core.add(a.data, b.data)
        needs_grad = a.requires_grad or b.requires_grad or a.grad_fn is not None or b.grad_fn is not None
        fn = _AddFn()
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a, b])

    def backward(self, grad_output):
        return (grad_output, grad_output)


class _SubFn(Function):
    @staticmethod
    def apply(a: AutogradTensor, b: AutogradTensor) -> AutogradTensor:
        result_data = _core.add(a.data, b.data.neg())
        needs_grad = a.requires_grad or b.requires_grad or a.grad_fn is not None or b.grad_fn is not None
        fn = _SubFn()
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a, b])

    def backward(self, grad_output):
        return (grad_output, grad_output.neg())


class _MulFn(Function):
    @staticmethod
    def apply(a: AutogradTensor, b: AutogradTensor) -> AutogradTensor:
        result_data = _core.mul(a.data, b.data)
        needs_grad = a.requires_grad or b.requires_grad or a.grad_fn is not None or b.grad_fn is not None
        fn = _MulFn()
        fn._saved_a = a.data
        fn._saved_b = b.data
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a, b])

    def backward(self, grad_output):
        grad_a = _core.mul(grad_output, self._saved_b)
        grad_b = _core.mul(grad_output, self._saved_a)
        return (grad_a, grad_b)


class _DivFn(Function):
    @staticmethod
    def apply(a: AutogradTensor, b: AutogradTensor) -> AutogradTensor:
        result_data = a.data.__truediv__(b.data)
        needs_grad = a.requires_grad or b.requires_grad or a.grad_fn is not None or b.grad_fn is not None
        fn = _DivFn()
        fn._saved_a = a.data
        fn._saved_b = b.data
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a, b])

    def backward(self, grad_output):
        # d(a/b)/da = 1/b
        # d(a/b)/db = -a/b^2
        one = _RawTensor.ones(self._saved_b.shape)
        grad_a = grad_output.__truediv__(self._saved_b)
        neg_a = self._saved_a.neg()
        b_sq = _core.mul(self._saved_b, self._saved_b)
        grad_b = _core.mul(grad_output, neg_a.__truediv__(b_sq))
        return (grad_a, grad_b)


class _NegFn(Function):
    @staticmethod
    def apply(a: AutogradTensor) -> AutogradTensor:
        result_data = a.data.neg()
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _NegFn()
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        return (grad_output.neg(),)


class _MatMulFn(Function):
    @staticmethod
    def apply(a: AutogradTensor, b: AutogradTensor) -> AutogradTensor:
        result_data = a.data.matmul(b.data)
        needs_grad = a.requires_grad or b.requires_grad or a.grad_fn is not None or b.grad_fn is not None
        fn = _MatMulFn()
        fn._saved_a = a.data
        fn._saved_b = b.data
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a, b])

    def backward(self, grad_output):
        # d(A@B)/dA = grad @ B^T
        # d(A@B)/dB = A^T @ grad
        grad_a = grad_output.matmul(self._saved_b.t())
        grad_b = self._saved_a.t().matmul(grad_output)
        return (grad_a, grad_b)


class _TransposeFn(Function):
    @staticmethod
    def apply(a: AutogradTensor) -> AutogradTensor:
        result_data = a.data.t()
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _TransposeFn()
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        return (grad_output.t(),)


class _TransposeDimFn(Function):
    @staticmethod
    def apply(a: AutogradTensor, dim0: int, dim1: int) -> AutogradTensor:
        result_data = a.data.transpose(dim0, dim1)
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _TransposeDimFn()
        fn._dim0 = dim0
        fn._dim1 = dim1
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        return (grad_output.transpose(self._dim0, self._dim1),)


class _ReshapeFn(Function):
    @staticmethod
    def apply(a: AutogradTensor, shape) -> AutogradTensor:
        result_data = a.data.reshape(shape)
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _ReshapeFn()
        fn._original_shape = list(a.data.shape)
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        return (grad_output.reshape(self._original_shape),)


class _SumFn(Function):
    @staticmethod
    def apply(a: AutogradTensor) -> AutogradTensor:
        result_data = a.data.sum()
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _SumFn()
        fn._input_shape = list(a.data.shape)
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        # Gradient of sum is ones broadcast to input shape
        return (_RawTensor.ones(self._input_shape),)


class _SumDimFn(Function):
    @staticmethod
    def apply(a: AutogradTensor, dim: int, keepdim: bool) -> AutogradTensor:
        result_data = a.data.sum(dim=dim, keepdim=keepdim)
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _SumDimFn()
        fn._input_shape = list(a.data.shape)
        fn._dim = dim
        fn._keepdim = keepdim
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        grad = grad_output
        if not self._keepdim:
            grad = grad.unsqueeze(self._dim)
        # Broadcast ones to input shape
        return (_RawTensor.ones(self._input_shape),)


class _MeanFn(Function):
    @staticmethod
    def apply(a: AutogradTensor) -> AutogradTensor:
        result_data = a.data.mean()
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _MeanFn()
        fn._input_shape = list(a.data.shape)
        fn._numel = a.data.numel
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        scale = 1.0 / self._numel
        return (_RawTensor.full(self._input_shape, grad_output.tolist()[0] * scale),)


class _MeanDimFn(Function):
    @staticmethod
    def apply(a: AutogradTensor, dim: int, keepdim: bool) -> AutogradTensor:
        result_data = a.data.mean(dim=dim, keepdim=keepdim)
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _MeanDimFn()
        fn._input_shape = list(a.data.shape)
        fn._dim = dim
        fn._keepdim = keepdim
        fn._dim_size = a.data.shape[dim]
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        scale = 1.0 / self._dim_size
        return (_RawTensor.full(self._input_shape, scale),)


class _ExpFn(Function):
    @staticmethod
    def apply(a: AutogradTensor) -> AutogradTensor:
        result_data = a.data.exp()
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _ExpFn()
        fn._result = result_data
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        # d(exp(x))/dx = exp(x)
        return (_core.mul(grad_output, self._result),)


class _LogFn(Function):
    @staticmethod
    def apply(a: AutogradTensor) -> AutogradTensor:
        result_data = a.data.log()
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _LogFn()
        fn._input = a.data
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        # d(log(x))/dx = 1/x
        ones = _RawTensor.ones(self._input.shape)
        return (grad_output.__truediv__(self._input),)


class _ReLUFn(Function):
    @staticmethod
    def apply(a: AutogradTensor) -> AutogradTensor:
        result_data = a.data.relu()
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _ReLUFn()
        fn._input = a.data
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        # d(relu(x))/dx = 1 if x > 0 else 0
        zero = _RawTensor.zeros(self._input.shape)
        mask = self._input.eq(self._input.relu())  # 1 where x >= 0
        # More precise: mask = (input > 0) as float
        # We use: relu'(x) = 1 if x > 0, 0 if x <= 0
        input_data = self._input.tolist()
        mask_data = [1.0 if x > 0 else 0.0 for x in input_data]
        mask = _RawTensor(mask_data, list(self._input.shape))
        return (_core.mul(grad_output, mask),)


class _SigmoidFn(Function):
    @staticmethod
    def apply(a: AutogradTensor) -> AutogradTensor:
        result_data = a.data.sigmoid()
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _SigmoidFn()
        fn._result = result_data
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        # d(sigmoid(x))/dx = sigmoid(x) * (1 - sigmoid(x))
        ones = _RawTensor.ones(self._result.shape)
        one_minus_s = _core.add(ones, self._result.neg())
        ds = _core.mul(self._result, one_minus_s)
        return (_core.mul(grad_output, ds),)


class _TanhFn(Function):
    @staticmethod
    def apply(a: AutogradTensor) -> AutogradTensor:
        result_data = a.data.tanh()
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _TanhFn()
        fn._result = result_data
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        # d(tanh(x))/dx = 1 - tanh(x)^2
        tanh_sq = _core.mul(self._result, self._result)
        ones = _RawTensor.ones(self._result.shape)
        dtanh = _core.add(ones, tanh_sq.neg())
        return (_core.mul(grad_output, dtanh),)


class _UnsqueezeFn(Function):
    @staticmethod
    def apply(a: AutogradTensor, dim: int) -> AutogradTensor:
        result_data = a.data.unsqueeze(dim)
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _UnsqueezeFn()
        fn._dim = dim
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        return (grad_output.squeeze(self._dim),)


class _SqueezeFn(Function):
    @staticmethod
    def apply(a: AutogradTensor, dim=None) -> AutogradTensor:
        result_data = a.data.squeeze(dim)
        needs_grad = a.requires_grad or a.grad_fn is not None
        fn = _SqueezeFn()
        fn._original_shape = list(a.data.shape)
        return AutogradTensor(result_data, requires_grad=needs_grad, grad_fn=fn if needs_grad else None, parents=[a])

    def backward(self, grad_output):
        return (grad_output.reshape(self._original_shape),)
