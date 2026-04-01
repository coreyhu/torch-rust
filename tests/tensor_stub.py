"""Tensor class stub.

This module provides a minimal pure-Python Tensor implementation used for
testing the nn module before the Rust backend and autograd layers are ready.
Once the Rust backend (Issue #1) and Python bindings (Issue #2) are complete,
this file will be replaced by the real Tensor backed by cakelamp-core.

The real Tensor will support:
  - Rust-backed storage (f32 Vec) via PyO3
  - Autograd (requires_grad, grad, backward())
  - Full broadcasting, strided views, etc.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple, Union


class Tensor:
    """Minimal pure-Python tensor for nn module development and testing.

    Stores data as a flat list of floats with shape metadata.
    Supports basic ops needed by nn modules: matmul, add, relu, etc.
    """

    def __init__(
        self,
        data: Union[List, float, int],
        shape: Optional[Tuple[int, ...]] = None,
        requires_grad: bool = False,
    ) -> None:
        if isinstance(data, (int, float)):
            self._data = [float(data)]
            self._shape = shape or (1,)
        elif isinstance(data, list):
            flat = self._flatten_list(data)
            self._data = [float(x) for x in flat]
            if shape is not None:
                self._shape = tuple(shape)
            else:
                self._shape = self._infer_shape(data)
        elif isinstance(data, Tensor):
            self._data = list(data._data)
            self._shape = data._shape if shape is None else tuple(shape)
        else:
            raise TypeError(f"Cannot create Tensor from {type(data)}")

        expected_size = 1
        for s in self._shape:
            expected_size *= s
        if len(self._data) != expected_size:
            raise ValueError(
                f"Data size {len(self._data)} does not match shape {self._shape} "
                f"(expected {expected_size})"
            )

        self.requires_grad = requires_grad
        self.grad: Optional[Tensor] = None
        self.grad_fn = None  # Will be set by autograd

    @staticmethod
    def _flatten_list(data) -> list:
        """Recursively flatten a nested list."""
        if not isinstance(data, list):
            return [data]
        result = []
        for item in data:
            result.extend(Tensor._flatten_list(item))
        return result

    @staticmethod
    def _infer_shape(data) -> Tuple[int, ...]:
        """Infer shape from nested list."""
        if not isinstance(data, list):
            return ()
        if len(data) == 0:
            return (0,)
        inner = Tensor._infer_shape(data[0])
        return (len(data),) + inner

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    def numel(self) -> int:
        """Total number of elements."""
        result = 1
        for s in self._shape:
            result *= s
        return result

    def size(self, dim: Optional[int] = None):
        if dim is None:
            return self._shape
        return self._shape[dim]

    def item(self) -> float:
        """Return scalar value."""
        if self.numel() != 1:
            raise ValueError("item() only works for scalar tensors")
        return self._data[0]

    def tolist(self) -> Union[float, list]:
        """Convert to nested Python list."""
        if self.ndim == 0 or self._shape == (1,):
            return self._data[0]
        return self._to_nested(self._data, self._shape)

    @staticmethod
    def _to_nested(flat: list, shape: Tuple[int, ...]) -> list:
        if len(shape) == 1:
            return list(flat)
        stride = 1
        for s in shape[1:]:
            stride *= s
        return [
            Tensor._to_nested(flat[i * stride : (i + 1) * stride], shape[1:])
            for i in range(shape[0])
        ]

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @staticmethod
    def zeros(*shape: int, requires_grad: bool = False) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        size = 1
        for s in shape:
            size *= s
        return Tensor([0.0] * size, shape=shape, requires_grad=requires_grad)

    @staticmethod
    def ones(*shape: int, requires_grad: bool = False) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        size = 1
        for s in shape:
            size *= s
        return Tensor([1.0] * size, shape=shape, requires_grad=requires_grad)

    @staticmethod
    def full(*args, **kwargs) -> "Tensor":
        """Create tensor filled with a constant value.

        Supports both full(shape_list, value) and full(*shape, value=v) styles.
        """
        if len(args) == 2 and isinstance(args[0], (list, tuple)):
            shape = tuple(args[0])
            value = float(args[1])
        else:
            shape = args
            value = kwargs.get("value", 0.0)
        size = 1
        for s in shape:
            size *= s
        return Tensor([value] * size, shape=shape)

    @staticmethod
    def uniform(*shape: int, low: float = 0.0, high: float = 1.0) -> "Tensor":
        """Create tensor with uniform random values in [low, high)."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        size = 1
        for s in shape:
            size *= s
        data = [random.uniform(low, high) for _ in range(size)]
        return Tensor(data, shape=shape)

    @staticmethod
    def randn(*shape) -> "Tensor":
        """Create tensor with standard normal random values."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        size = 1
        for s in shape:
            size *= s
        data = [random.gauss(0, 1) for _ in range(size)]
        return Tensor(data, shape=shape)

    # ------------------------------------------------------------------
    # Element-wise ops
    # ------------------------------------------------------------------

    def __add__(self, other: Union["Tensor", float, int]) -> "Tensor":
        if isinstance(other, (int, float)):
            return Tensor([x + other for x in self._data], shape=self._shape)
        other = self._broadcast_to(other)
        return Tensor(
            [a + b for a, b in zip(self._data, other._data)], shape=self._shape
        )

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other: Union["Tensor", float, int]) -> "Tensor":
        if isinstance(other, (int, float)):
            return Tensor([x - other for x in self._data], shape=self._shape)
        other = self._broadcast_to(other)
        return Tensor(
            [a - b for a, b in zip(self._data, other._data)], shape=self._shape
        )

    def __rsub__(self, other):
        if isinstance(other, (int, float)):
            return Tensor([other - x for x in self._data], shape=self._shape)
        return other.__sub__(self)

    def __mul__(self, other: Union["Tensor", float, int]) -> "Tensor":
        if isinstance(other, (int, float)):
            return Tensor([x * other for x in self._data], shape=self._shape)
        other = self._broadcast_to(other)
        return Tensor(
            [a * b for a, b in zip(self._data, other._data)], shape=self._shape
        )

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other: Union["Tensor", float, int]) -> "Tensor":
        if isinstance(other, (int, float)):
            return Tensor([x / other for x in self._data], shape=self._shape)
        other = self._broadcast_to(other)
        return Tensor(
            [a / b for a, b in zip(self._data, other._data)], shape=self._shape
        )

    def __neg__(self) -> "Tensor":
        return Tensor([-x for x in self._data], shape=self._shape)

    def __pow__(self, exp: Union[int, float]) -> "Tensor":
        return Tensor([x ** exp for x in self._data], shape=self._shape)

    # ------------------------------------------------------------------
    # Activation / math ops
    # ------------------------------------------------------------------

    def relu(self) -> "Tensor":
        return Tensor([max(0.0, x) for x in self._data], shape=self._shape)

    def sigmoid(self) -> "Tensor":
        def _sig(x):
            if x >= 0:
                return 1.0 / (1.0 + math.exp(-x))
            else:
                ex = math.exp(x)
                return ex / (1.0 + ex)
        return Tensor([_sig(x) for x in self._data], shape=self._shape)

    def tanh(self) -> "Tensor":
        return Tensor([math.tanh(x) for x in self._data], shape=self._shape)

    def exp(self) -> "Tensor":
        return Tensor([math.exp(x) for x in self._data], shape=self._shape)

    def log(self) -> "Tensor":
        return Tensor([math.log(x) for x in self._data], shape=self._shape)

    def softmax(self, dim: int = -1) -> "Tensor":
        """Compute softmax along the specified dimension."""
        if dim < 0:
            dim = self.ndim + dim
        return self._apply_along_dim(dim, self._softmax_1d)

    def log_softmax(self, dim: int = -1) -> "Tensor":
        """Compute log_softmax along the specified dimension."""
        if dim < 0:
            dim = self.ndim + dim
        return self._apply_along_dim(dim, self._log_softmax_1d)

    @staticmethod
    def _softmax_1d(vals: list) -> list:
        max_val = max(vals)
        exps = [math.exp(v - max_val) for v in vals]
        total = sum(exps)
        return [e / total for e in exps]

    @staticmethod
    def _log_softmax_1d(vals: list) -> list:
        max_val = max(vals)
        shifted = [v - max_val for v in vals]
        log_sum = math.log(sum(math.exp(s) for s in shifted))
        return [s - log_sum for s in shifted]

    def _apply_along_dim(self, dim: int, fn) -> "Tensor":
        """Apply a function along a specific dimension."""
        if self.ndim == 1:
            return Tensor(fn(self._data), shape=self._shape)
        if self.ndim == 2:
            rows, cols = self._shape
            result = []
            if dim == 0:
                for c in range(cols):
                    col_vals = [self._data[r * cols + c] for r in range(rows)]
                    new_vals = fn(col_vals)
                    for r in range(rows):
                        if c == 0:
                            result.extend([0.0] * cols * rows)
                        result[r * cols + c] = new_vals[r]
                if not result:
                    result = [0.0] * rows * cols
                return Tensor(result, shape=self._shape)
            else:  # dim == 1
                for r in range(rows):
                    row_vals = self._data[r * cols : (r + 1) * cols]
                    result.extend(fn(row_vals))
                return Tensor(result, shape=self._shape)
        raise NotImplementedError("softmax only supports 1D and 2D tensors in stub")

    # ------------------------------------------------------------------
    # Reduction ops
    # ------------------------------------------------------------------

    def sum(self, dim: Optional[int] = None) -> "Tensor":
        if dim is None:
            return Tensor(sum(self._data))
        # Reduce along a dimension
        if dim < 0:
            dim = self.ndim + dim
        if self.ndim == 2:
            rows, cols = self._shape
            if dim == 0:
                result = [sum(self._data[r * cols + c] for r in range(rows)) for c in range(cols)]
                return Tensor(result, shape=(cols,))
            else:
                result = [sum(self._data[r * cols : (r + 1) * cols]) for r in range(rows)]
                return Tensor(result, shape=(rows,))
        raise NotImplementedError("sum with dim only supports 2D tensors in stub")

    def mean(self, dim: Optional[int] = None) -> "Tensor":
        if dim is None:
            return Tensor(sum(self._data) / len(self._data))
        s = self.sum(dim=dim)
        n = self._shape[dim] if dim >= 0 else self._shape[self.ndim + dim]
        return s / n

    # ------------------------------------------------------------------
    # Matrix ops
    # ------------------------------------------------------------------

    def matmul(self, other: "Tensor") -> "Tensor":
        """Matrix multiplication. Supports 2D @ 2D and batched."""
        if self.ndim == 2 and other.ndim == 2:
            m, k1 = self._shape
            k2, n = other._shape
            if k1 != k2:
                raise ValueError(f"matmul shape mismatch: {self._shape} vs {other._shape}")
            result = [0.0] * (m * n)
            for i in range(m):
                for j in range(n):
                    s = 0.0
                    for p in range(k1):
                        s += self._data[i * k1 + p] * other._data[p * n + j]
                    result[i * n + j] = s
            return Tensor(result, shape=(m, n))
        if self.ndim == 1 and other.ndim == 1:
            if len(self._data) != len(other._data):
                raise ValueError("dot product dimension mismatch")
            return Tensor(sum(a * b for a, b in zip(self._data, other._data)))
        raise NotImplementedError("matmul only supports 1D and 2D tensors in stub")

    def transpose(self, dim0: int = 0, dim1: int = 1) -> "Tensor":
        """Transpose two dimensions. Default: transpose a 2D matrix."""
        if self.ndim == 1:
            return Tensor(list(self._data), shape=(1, self._shape[0]))
        if self.ndim == 2:
            rows, cols = self._shape
            result = [0.0] * (rows * cols)
            for i in range(rows):
                for j in range(cols):
                    result[j * rows + i] = self._data[i * cols + j]
            return Tensor(result, shape=(cols, rows))
        raise NotImplementedError("transpose only supports 1D and 2D in stub")

    def t(self) -> "Tensor":
        """Shorthand for 2D transpose, matching PyTensor.t()."""
        return self.transpose(0, 1)

    # ------------------------------------------------------------------
    # NLL helper
    # ------------------------------------------------------------------

    def nll_loss(self, target: "Tensor") -> "Tensor":
        """Negative log likelihood: -self[i, target[i]] for each i.

        self: (N, C) log-probabilities
        target: (N,) class indices
        returns: (N,) per-sample losses
        """
        if self.ndim != 2:
            raise ValueError("nll_loss expects 2D input")
        n, c = self._shape
        targets = [int(t) for t in target._data]
        result = [-self._data[i * c + targets[i]] for i in range(n)]
        return Tensor(result, shape=(n,))

    # ------------------------------------------------------------------
    # Shape ops
    # ------------------------------------------------------------------

    def reshape(self, *new_shape: int) -> "Tensor":
        if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)):
            new_shape = tuple(new_shape[0])
        # Handle -1 dimension
        neg_idx = None
        known_size = 1
        for i, s in enumerate(new_shape):
            if s == -1:
                if neg_idx is not None:
                    raise ValueError("Only one dimension can be -1")
                neg_idx = i
            else:
                known_size *= s
        if neg_idx is not None:
            total = self.numel()
            inferred = total // known_size
            new_shape = list(new_shape)
            new_shape[neg_idx] = inferred
            new_shape = tuple(new_shape)

        return Tensor(list(self._data), shape=new_shape)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "Tensor":
        if start_dim < 0:
            start_dim = self.ndim + start_dim
        if end_dim < 0:
            end_dim = self.ndim + end_dim
        new_shape = list(self._shape[:start_dim])
        flat_dim = 1
        for d in range(start_dim, end_dim + 1):
            flat_dim *= self._shape[d]
        new_shape.append(flat_dim)
        new_shape.extend(self._shape[end_dim + 1 :])
        return Tensor(list(self._data), shape=tuple(new_shape))

    def view(self, *new_shape: int) -> "Tensor":
        return self.reshape(*new_shape)

    # ------------------------------------------------------------------
    # Broadcasting helper
    # ------------------------------------------------------------------

    def _broadcast_to(self, other: "Tensor") -> "Tensor":
        """Simple broadcast: if other is smaller, tile it to match self."""
        if other._shape == self._shape:
            return other
        # Handle bias addition: (N, M) + (M,) -> broadcast (M,) across rows
        if self.ndim == 2 and other.ndim == 1 and other._shape[0] == self._shape[1]:
            rows, cols = self._shape
            tiled = other._data * rows
            return Tensor(tiled, shape=self._shape)
        # Scalar broadcast
        if other.numel() == 1:
            return Tensor([other._data[0]] * self.numel(), shape=self._shape)
        raise ValueError(f"Cannot broadcast shapes {other._shape} to {self._shape}")

    # ------------------------------------------------------------------
    # Dropout (stub)
    # ------------------------------------------------------------------

    def dropout(self, p: float = 0.5, training: bool = True) -> "Tensor":
        if not training or p == 0.0:
            return Tensor(list(self._data), shape=self._shape)
        scale = 1.0 / (1.0 - p)
        result = []
        for x in self._data:
            if random.random() < p:
                result.append(0.0)
            else:
                result.append(x * scale)
        return Tensor(result, shape=self._shape)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        if self.numel() <= 10:
            return f"Tensor({self.tolist()}, shape={self._shape})"
        return f"Tensor(shape={self._shape})"

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return self._shape[0]
