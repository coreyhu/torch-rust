"""CakeLamp Tensor with autograd support.

This is the main user-facing Tensor class. It wraps a RawTensor (backend
storage) and adds autograd tracking (requires_grad, grad, grad_fn).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, Union

from cakelamp._tensor_backend import RawTensor
from cakelamp.autograd.function import (
    AddFunction,
    SubFunction,
    MulFunction,
    DivFunction,
    PowFunction,
    NegFunction,
    ExpFunction,
    LogFunction,
    ReluFunction,
    SigmoidFunction,
    TanhFunction,
    MatmulFunction,
    SumFunction,
    SumDimFunction,
    MeanFunction,
    ReshapeFunction,
    TransposeFunction,
    MulScalarFunction,
    Function,
)


class Tensor:
    """Multi-dimensional tensor with automatic differentiation.

    Wraps a RawTensor for data storage and tracks the computation graph
    for reverse-mode autodiff when requires_grad=True.
    """

    def __init__(
        self,
        data: Union[list, float, int],
        requires_grad: bool = False,
    ) -> None:
        if isinstance(data, (int, float)):
            self._data = RawTensor.from_data([float(data)], [1])
        elif isinstance(data, list):
            flat, shape = _flatten_nested_list(data)
            self._data = RawTensor.from_data(flat, shape)
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")

        self.requires_grad = requires_grad
        self.grad: Optional[Tensor] = None
        self.grad_fn: Optional[Function] = None

    @staticmethod
    def _from_raw(raw: RawTensor, requires_grad: bool = False) -> Tensor:
        """Create a Tensor from a RawTensor (internal use)."""
        t = Tensor.__new__(Tensor)
        t._data = raw
        t.requires_grad = requires_grad
        t.grad = None
        t.grad_fn = None
        return t

    # ── Properties ──────────────────────────────────────────────

    @property
    def shape(self) -> list[int]:
        return list(self._data.shape)

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def data(self) -> Tensor:
        """Return a detached tensor sharing the same data."""
        return Tensor._from_raw(self._data, requires_grad=False)

    @data.setter
    def data(self, value: Tensor) -> None:
        """Set the underlying data (detaches from graph)."""
        self._data = value._data

    def numel(self) -> int:
        return self._data.numel

    def item(self) -> float:
        return self._data.item()

    def tolist(self) -> list[float]:
        return self._data.to_list()

    def detach(self) -> Tensor:
        """Return a new tensor detached from the computation graph."""
        return Tensor._from_raw(self._data, requires_grad=False)

    def clone(self) -> Tensor:
        """Return a deep copy of the tensor."""
        return Tensor._from_raw(self._data.clone(), requires_grad=self.requires_grad)

    # ── Constructors (static) ───────────────────────────────────

    @staticmethod
    def zeros(shape: list[int], requires_grad: bool = False) -> Tensor:
        return Tensor._from_raw(RawTensor.zeros(shape), requires_grad)

    @staticmethod
    def ones(shape: list[int], requires_grad: bool = False) -> Tensor:
        return Tensor._from_raw(RawTensor.ones(shape), requires_grad)

    @staticmethod
    def full(shape: list[int], value: float, requires_grad: bool = False) -> Tensor:
        return Tensor._from_raw(RawTensor.full(shape, value), requires_grad)

    @staticmethod
    def rand(shape: list[int], requires_grad: bool = False) -> Tensor:
        return Tensor._from_raw(RawTensor.rand(shape), requires_grad)

    @staticmethod
    def randn(shape: list[int], requires_grad: bool = False) -> Tensor:
        return Tensor._from_raw(RawTensor.randn(shape), requires_grad)

    @staticmethod
    def eye(n: int, requires_grad: bool = False) -> Tensor:
        return Tensor._from_raw(RawTensor.eye(n), requires_grad)

    # ── Autograd-tracked ops ────────────────────────────────────

    def _apply_binary(self, other: Tensor, func_cls: type) -> Tensor:
        """Apply a binary op with autograd tracking."""
        fn = func_cls()
        fn.inputs = [self, other]
        result_raw = fn.forward(self._data, other._data)
        result = Tensor._from_raw(result_raw, requires_grad=self.requires_grad or other.requires_grad)
        if result.requires_grad:
            result.grad_fn = fn
        return result

    def _apply_unary(self, func_cls: type) -> Tensor:
        """Apply a unary op with autograd tracking."""
        fn = func_cls()
        fn.inputs = [self]
        result_raw = fn.forward(self._data)
        result = Tensor._from_raw(result_raw, requires_grad=self.requires_grad)
        if result.requires_grad:
            result.grad_fn = fn
        return result

    def __add__(self, other: Union[Tensor, float, int]) -> Tensor:
        if isinstance(other, (int, float)):
            other = Tensor._from_raw(RawTensor.full(list(self._data.shape), float(other)))
        return self._apply_binary(other, AddFunction)

    def __radd__(self, other: Union[float, int]) -> Tensor:
        return self.__add__(other)

    def __sub__(self, other: Union[Tensor, float, int]) -> Tensor:
        if isinstance(other, (int, float)):
            other = Tensor._from_raw(RawTensor.full(list(self._data.shape), float(other)))
        return self._apply_binary(other, SubFunction)

    def __rsub__(self, other: Union[float, int]) -> Tensor:
        other_t = Tensor._from_raw(RawTensor.full(list(self._data.shape), float(other)))
        return other_t._apply_binary(self, SubFunction)

    def __mul__(self, other: Union[Tensor, float, int]) -> Tensor:
        if isinstance(other, (int, float)):
            fn = MulScalarFunction()
            fn.inputs = [self]
            result_raw = fn.forward(self._data, float(other))
            result = Tensor._from_raw(result_raw, requires_grad=self.requires_grad)
            if result.requires_grad:
                result.grad_fn = fn
            return result
        return self._apply_binary(other, MulFunction)

    def __rmul__(self, other: Union[float, int]) -> Tensor:
        return self.__mul__(other)

    def __truediv__(self, other: Union[Tensor, float, int]) -> Tensor:
        if isinstance(other, (int, float)):
            other = Tensor._from_raw(RawTensor.full(list(self._data.shape), float(other)))
        return self._apply_binary(other, DivFunction)

    def __neg__(self) -> Tensor:
        return self._apply_unary(NegFunction)

    def __pow__(self, exp: Union[float, int]) -> Tensor:
        fn = PowFunction()
        fn.inputs = [self]
        result_raw = fn.forward(self._data, float(exp))
        result = Tensor._from_raw(result_raw, requires_grad=self.requires_grad)
        if result.requires_grad:
            result.grad_fn = fn
        return result

    def __matmul__(self, other: Tensor) -> Tensor:
        return self._apply_binary(other, MatmulFunction)

    # ── Math ops ────────────────────────────────────────────────

    def exp(self) -> Tensor:
        return self._apply_unary(ExpFunction)

    def log(self) -> Tensor:
        return self._apply_unary(LogFunction)

    def relu(self) -> Tensor:
        return self._apply_unary(ReluFunction)

    def sigmoid(self) -> Tensor:
        return self._apply_unary(SigmoidFunction)

    def tanh(self) -> Tensor:
        return self._apply_unary(TanhFunction)

    def sqrt(self) -> Tensor:
        return self ** 0.5

    def sum(self, dim: Optional[int] = None, keepdim: bool = False) -> Tensor:
        if dim is None:
            fn = SumFunction()
            fn.inputs = [self]
            result_raw = fn.forward(self._data)
            result = Tensor._from_raw(result_raw, requires_grad=self.requires_grad)
            if result.requires_grad:
                result.grad_fn = fn
            return result
        else:
            fn = SumDimFunction()
            fn.inputs = [self]
            result_raw = fn.forward(self._data, dim, keepdim)
            result = Tensor._from_raw(result_raw, requires_grad=self.requires_grad)
            if result.requires_grad:
                result.grad_fn = fn
            return result

    def mean(self, dim: Optional[int] = None, keepdim: bool = False) -> Tensor:
        if dim is None:
            fn = MeanFunction()
            fn.inputs = [self]
            result_raw = fn.forward(self._data)
            result = Tensor._from_raw(result_raw, requires_grad=self.requires_grad)
            if result.requires_grad:
                result.grad_fn = fn
            return result
        else:
            # Mean along dim = sum_dim / dim_size
            s = self.sum(dim=dim, keepdim=keepdim)
            return s * (1.0 / self.shape[dim])

    # ── View ops ────────────────────────────────────────────────

    def reshape(self, *shape: int) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        fn = ReshapeFunction()
        fn.inputs = [self]
        result_raw = fn.forward(self._data, list(shape))
        result = Tensor._from_raw(result_raw, requires_grad=self.requires_grad)
        if result.requires_grad:
            result.grad_fn = fn
        return result

    def view(self, *shape: int) -> Tensor:
        return self.reshape(*shape)

    def transpose(self, dim0: int, dim1: int) -> Tensor:
        fn = TransposeFunction()
        fn.inputs = [self]
        result_raw = fn.forward(self._data, dim0, dim1)
        result = Tensor._from_raw(result_raw, requires_grad=self.requires_grad)
        if result.requires_grad:
            result.grad_fn = fn
        return result

    def t(self) -> Tensor:
        return self.transpose(0, 1)

    def unsqueeze(self, dim: int) -> Tensor:
        return Tensor._from_raw(self._data.unsqueeze(dim), requires_grad=self.requires_grad)

    def squeeze(self, dim: Optional[int] = None) -> Tensor:
        return Tensor._from_raw(self._data.squeeze(dim), requires_grad=self.requires_grad)

    # ── In-place ops (for optimizer use, breaks autograd graph) ─

    def add_(self, other: Tensor) -> Tensor:
        """In-place addition. WARNING: breaks autograd graph."""
        from cakelamp._tensor_backend import raw_add_
        if isinstance(other, Tensor):
            raw_add_(self._data, other._data)
        return self

    def mul_(self, scalar: float) -> Tensor:
        """In-place scalar multiply. WARNING: breaks autograd graph."""
        from cakelamp._tensor_backend import raw_mul_scalar_
        raw_mul_scalar_(self._data, scalar)
        return self

    def zero_(self) -> Tensor:
        """Fill tensor with zeros in-place."""
        n = self._data.numel
        ndim = self._data.ndim
        indices = [0] * ndim
        for _ in range(n):
            self._data.set(indices, 0.0)
            for d in range(ndim - 1, -1, -1):
                indices[d] += 1
                if indices[d] < self._data.shape[d]:
                    break
                indices[d] = 0
        return self

    def zeros_like(self) -> Tensor:
        """Return a new tensor of zeros with same shape."""
        return Tensor.zeros(list(self._data.shape))

    # ── Backward ────────────────────────────────────────────────

    def backward(self) -> None:
        """Compute gradients via reverse-mode autodiff."""
        from cakelamp.autograd.engine import backward
        backward(self)

    # ── Comparison / argmax ─────────────────────────────────────

    def argmax(self, dim: int = 0) -> Tensor:
        from cakelamp._tensor_backend import raw_argmax
        return Tensor._from_raw(raw_argmax(self._data, dim), requires_grad=False)

    def eq(self, other: Tensor) -> Tensor:
        from cakelamp._tensor_backend import raw_eq
        return Tensor._from_raw(raw_eq(self._data, other._data), requires_grad=False)

    # ── Representation ──────────────────────────────────────────

    def __repr__(self) -> str:
        data = self._data.to_list()
        grad_str = f", grad_fn={self.grad_fn.__class__.__name__}" if self.grad_fn else ""
        req_grad = f", requires_grad=True" if self.requires_grad else ""
        if len(data) <= 10:
            return f"Tensor({data}, shape={self.shape}{req_grad}{grad_str})"
        return f"Tensor([...{len(data)} elements], shape={self.shape}{req_grad}{grad_str})"


# ── Helpers ─────────────────────────────────────────────────────

def _flatten_nested_list(data: list) -> Tuple[list[float], list[int]]:
    """Flatten a nested list and infer shape."""
    shape = []
    current = data
    while isinstance(current, list):
        shape.append(len(current))
        if len(current) == 0:
            break
        current = current[0]

    # Flatten
    flat: list[float] = []
    _flatten_into(data, flat)
    return flat, shape


def _flatten_into(data: Any, out: list[float]) -> None:
    if isinstance(data, list):
        for item in data:
            _flatten_into(item, out)
    else:
        out.append(float(data))
