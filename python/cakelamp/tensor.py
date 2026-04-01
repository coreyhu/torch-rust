"""CakeLamp Tensor with autograd support.

The Tensor wraps a Rust RustTensor for storage/compute and adds
a Python-side computation graph for reverse-mode automatic differentiation.
"""

from __future__ import annotations
from typing import Optional, List, Tuple, Sequence, Union
import math

from cakelamp._cakelamp_core import RustTensor


class Tensor:
    """Multi-dimensional tensor with automatic differentiation."""

    def __init__(
        self,
        data: Union[List, "Tensor", RustTensor, None] = None,
        requires_grad: bool = False,
        _rust_tensor: Optional[RustTensor] = None,
    ):
        if _rust_tensor is not None:
            self._data = _rust_tensor
        elif data is None:
            raise ValueError("Either data or _rust_tensor must be provided")
        elif isinstance(data, RustTensor):
            self._data = data
        elif isinstance(data, Tensor):
            self._data = data._data
        elif isinstance(data, (list, tuple)):
            flat, shape = _flatten_nested(data)
            self._data = RustTensor(flat, shape)
        else:
            # Assume scalar
            self._data = RustTensor([float(data)], [1])

        self.requires_grad = requires_grad
        self.grad: Optional[Tensor] = None
        self.grad_fn: Optional[Function] = None
        # Whether this is a leaf tensor (created by user, not by an op)
        self._is_leaf = True

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self._data.shape)

    @property
    def ndim(self) -> int:
        return self._data.ndim

    def numel(self) -> int:
        return self._data.numel()

    def dim(self) -> int:
        return self._data.ndim

    def size(self, dim: Optional[int] = None):
        if dim is None:
            return self.shape
        return self.shape[dim]

    def item(self) -> float:
        """Extract scalar value."""
        data = self._data.tolist()
        assert len(data) == 1, f"item() requires a single-element tensor, got {len(data)}"
        return data[0]

    def tolist(self) -> List[float]:
        return self._data.tolist()

    def detach(self) -> Tensor:
        """Return a new tensor detached from the computation graph."""
        t = Tensor.__new__(Tensor)
        t._data = self._data
        t.requires_grad = False
        t.grad = None
        t.grad_fn = None
        t._is_leaf = True
        return t

    def clone(self) -> Tensor:
        """Return a copy of this tensor."""
        data = self._data.tolist()
        shape = list(self._data.shape)
        new_rust = RustTensor(data, shape)
        t = Tensor.__new__(Tensor)
        t._data = new_rust
        t.requires_grad = self.requires_grad
        t.grad = None
        t.grad_fn = None
        t._is_leaf = True
        return t

    @property
    def data(self) -> Tensor:
        """Access underlying data without grad tracking."""
        return self.detach()

    @data.setter
    def data(self, value: Tensor):
        """Set data (used by optimizers for in-place updates)."""
        if isinstance(value, Tensor):
            self._data = value._data
        else:
            raise TypeError("data must be a Tensor")

    def backward(self, gradient: Optional[Tensor] = None):
        """Compute gradients via reverse-mode autodiff."""
        if not self.requires_grad:
            raise RuntimeError("backward() called on a non-requires_grad tensor")

        if gradient is None:
            # Default: gradient of a scalar is 1.0
            assert self.numel() == 1, \
                "backward() without gradient requires a scalar tensor"
            gradient = Tensor(
                _rust_tensor=RustTensor([1.0], list(self._data.shape))
            )

        # Topological sort
        topo_order = []
        visited = set()

        def build_topo(t: Tensor):
            if id(t) in visited:
                return
            visited.add(id(t))
            if t.grad_fn is not None:
                for inp in t.grad_fn.inputs:
                    build_topo(inp)
                topo_order.append(t)

        build_topo(self)

        # Accumulate gradients
        grad_map = {id(self): gradient}

        for t in reversed(topo_order):
            grad_output = grad_map.get(id(t))
            if grad_output is None:
                continue
            if t.grad_fn is not None:
                input_grads = t.grad_fn.backward(grad_output)
                for inp, g in zip(t.grad_fn.inputs, input_grads):
                    if g is None:
                        continue
                    if not inp.requires_grad:
                        continue
                    # Handle broadcasting: reduce gradient to match input shape
                    g = _unbroadcast(g, inp.shape)
                    if id(inp) in grad_map:
                        grad_map[id(inp)] = _tensor_add(grad_map[id(inp)], g)
                    else:
                        grad_map[id(inp)] = g

        # Assign gradients to leaf tensors
        for t_id, grad_val in grad_map.items():
            # Find the tensor with this id in visited
            pass

        # Walk again to assign
        visited2 = set()

        def assign_grads(t: Tensor):
            if id(t) in visited2:
                return
            visited2.add(id(t))
            if t.grad_fn is not None:
                for inp in t.grad_fn.inputs:
                    assign_grads(inp)

            if t._is_leaf and t.requires_grad:
                g = grad_map.get(id(t))
                if g is not None:
                    if t.grad is None:
                        t.grad = g.detach()
                    else:
                        t.grad = _tensor_add(t.grad, g).detach()

        assign_grads(self)

    def zero_grad(self):
        """Zero out gradients."""
        self.grad = None

    # ── View operations ──────────────────────────────────────

    def reshape(self, *shape) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        result = _make_tensor(self._data.reshape(list(shape)))
        if self.requires_grad:
            result.requires_grad = True
            result._is_leaf = False
            result.grad_fn = ReshapeBackward(result, [self], self.shape)
        return result

    def view(self, *shape) -> Tensor:
        return self.reshape(*shape)

    def transpose(self, dim0: int, dim1: int) -> Tensor:
        result = _make_tensor(self._data.transpose(dim0, dim1))
        if self.requires_grad:
            result.requires_grad = True
            result._is_leaf = False
            result.grad_fn = TransposeBackward(result, [self], dim0, dim1)
        return result

    def t(self) -> Tensor:
        return self.transpose(0, 1)

    def unsqueeze(self, dim: int) -> Tensor:
        result = _make_tensor(self._data.unsqueeze(dim))
        if self.requires_grad:
            result.requires_grad = True
            result._is_leaf = False
            result.grad_fn = ReshapeBackward(result, [self], self.shape)
        return result

    def squeeze(self, dim: Optional[int] = None) -> Tensor:
        result = _make_tensor(self._data.squeeze(dim))
        if self.requires_grad:
            result.requires_grad = True
            result._is_leaf = False
            result.grad_fn = ReshapeBackward(result, [self], self.shape)
        return result

    # ── Arithmetic operators ─────────────────────────────────

    def __add__(self, other) -> Tensor:
        if isinstance(other, (int, float)):
            other = Tensor(_rust_tensor=RustTensor([float(other)], [1]))
        return _add_forward(self, other)

    def __radd__(self, other) -> Tensor:
        return self.__add__(other)

    def __sub__(self, other) -> Tensor:
        if isinstance(other, (int, float)):
            other = Tensor(_rust_tensor=RustTensor([float(other)], [1]))
        return _sub_forward(self, other)

    def __rsub__(self, other) -> Tensor:
        if isinstance(other, (int, float)):
            other = Tensor(_rust_tensor=RustTensor([float(other)], [1]))
        return _sub_forward(other, self)

    def __mul__(self, other) -> Tensor:
        if isinstance(other, (int, float)):
            return _mul_scalar_forward(self, float(other))
        return _mul_forward(self, other)

    def __rmul__(self, other) -> Tensor:
        return self.__mul__(other)

    def __truediv__(self, other) -> Tensor:
        if isinstance(other, (int, float)):
            return _mul_scalar_forward(self, 1.0 / float(other))
        return _div_forward(self, other)

    def __neg__(self) -> Tensor:
        return _neg_forward(self)

    def __matmul__(self, other: Tensor) -> Tensor:
        return _matmul_forward(self, other)

    def __pow__(self, exp) -> Tensor:
        if isinstance(exp, (int, float)):
            exp = Tensor(_rust_tensor=RustTensor([float(exp)], [1]))
        return _pow_forward(self, exp)

    # ── Reduction ops ────────────────────────────────────────

    def sum(self, dim: Optional[int] = None, keepdim: bool = False) -> Tensor:
        if dim is None:
            result = _make_tensor(self._data.sum_all())
            if self.requires_grad:
                result.requires_grad = True
                result._is_leaf = False
                result.grad_fn = SumBackward(result, [self], self.shape)
            return result
        else:
            result = _make_tensor(self._data.sum_dim(dim, keepdim))
            if self.requires_grad:
                result.requires_grad = True
                result._is_leaf = False
                result.grad_fn = SumDimBackward(result, [self], dim, keepdim, self.shape)
            return result

    def mean(self, dim: Optional[int] = None, keepdim: bool = False) -> Tensor:
        if dim is None:
            result = _make_tensor(self._data.mean_all())
            if self.requires_grad:
                result.requires_grad = True
                result._is_leaf = False
                result.grad_fn = MeanBackward(result, [self], self.shape, self.numel())
            return result
        else:
            result = _make_tensor(self._data.mean_dim(dim, keepdim))
            if self.requires_grad:
                result.requires_grad = True
                result._is_leaf = False
                result.grad_fn = MeanDimBackward(
                    result, [self], dim, keepdim, self.shape, self.shape[dim]
                )
            return result

    def argmax(self, dim: int = -1) -> Tensor:
        """Argmax (no gradient)."""
        if dim == -1:
            dim = self.ndim - 1
        return _make_tensor(self._data.argmax(dim))

    # ── Comparison ───────────────────────────────────────────

    def eq(self, other: Tensor) -> Tensor:
        if isinstance(other, (int, float)):
            other = Tensor(_rust_tensor=RustTensor([float(other)], [1]))
        return _make_tensor(self._data.eq_tensor(other._data))

    def __eq__(self, other) -> Tensor:
        return self.eq(other)

    # ── Misc ─────────────────────────────────────────────────

    def __repr__(self) -> str:
        data = self._data.tolist()
        if len(data) <= 20:
            return f"tensor({_format_data(data, self.shape)}, requires_grad={self.requires_grad})"
        return f"tensor(shape={self.shape}, requires_grad={self.requires_grad})"

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return self.shape[0]


# ── Helper functions ────────────────────────────────────────────

def _make_tensor(rust_tensor: RustTensor) -> Tensor:
    """Create a Tensor from a RustTensor without going through __init__."""
    t = Tensor.__new__(Tensor)
    t._data = rust_tensor
    t.requires_grad = False
    t.grad = None
    t.grad_fn = None
    t._is_leaf = True
    return t


def _flatten_nested(data) -> Tuple[List[float], List[int]]:
    """Flatten a nested list/tuple and compute shape."""
    if isinstance(data, (int, float)):
        return [float(data)], [1]

    if not isinstance(data, (list, tuple)) or len(data) == 0:
        return [float(x) for x in data] if hasattr(data, '__iter__') else [float(data)], [1]

    # Check if elements are scalars
    if isinstance(data[0], (int, float)):
        return [float(x) for x in data], [len(data)]

    # Nested: recurse
    sub_flats = []
    sub_shapes = []
    for item in data:
        flat, shape = _flatten_nested(item)
        sub_flats.append(flat)
        sub_shapes.append(shape)

    # All sub-shapes must be equal
    for s in sub_shapes[1:]:
        assert s == sub_shapes[0], f"Inconsistent shapes: {sub_shapes}"

    flat = []
    for sf in sub_flats:
        flat.extend(sf)

    return flat, [len(data)] + sub_shapes[0]


def _format_data(data: List[float], shape: Tuple[int, ...]) -> str:
    """Format tensor data for display."""
    if len(shape) == 0 or (len(shape) == 1 and shape[0] == 1):
        return str(data[0]) if len(data) == 1 else str(data)
    if len(shape) == 1:
        return str(data)
    # For higher dims, just show the flat list
    return str(data)


def _tensor_add(a: Tensor, b: Tensor) -> Tensor:
    """Raw tensor addition (no autograd)."""
    return _make_tensor(a._data.add(b._data))


def _unbroadcast(grad: Tensor, target_shape: Tuple[int, ...]) -> Tensor:
    """Sum-reduce a gradient to match the target shape (undo broadcasting)."""
    grad_shape = grad.shape
    if grad_shape == target_shape:
        return grad

    # Pad target shape with leading 1s to match grad ndim
    ndim_diff = len(grad_shape) - len(target_shape)
    padded_target = (1,) * ndim_diff + target_shape

    # Sum over dimensions where target is 1 but grad isn't
    result = grad
    dims_to_sum = []
    for i, (gs, ts) in enumerate(zip(grad_shape, padded_target)):
        if ts == 1 and gs != 1:
            dims_to_sum.append(i)

    # Also sum leading dims if grad has more dims
    for i in range(ndim_diff):
        if i not in dims_to_sum:
            dims_to_sum.append(i)

    # Sort dims in descending order to avoid index shifting
    for dim in sorted(dims_to_sum, reverse=True):
        result = _make_tensor(result._data.sum_dim(dim, True))

    # Reshape to target shape
    if result.shape != target_shape:
        result = _make_tensor(result._data.reshape(list(target_shape)))

    return result


# ── Autograd Function base ──────────────────────────────────────

class Function:
    """Base class for autograd functions (graph nodes)."""

    def __init__(self, output: Tensor, inputs: List[Tensor]):
        self.inputs = inputs
        self.output_shape = output.shape

    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        raise NotImplementedError


# ── Forward + Backward implementations ──────────────────────────

def _add_forward(a: Tensor, b: Tensor) -> Tensor:
    result = _make_tensor(a._data.add(b._data))
    if a.requires_grad or b.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = AddBackward(result, [a, b])
    return result


class AddBackward(Function):
    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        return [grad_output, grad_output]


def _sub_forward(a: Tensor, b: Tensor) -> Tensor:
    result = _make_tensor(a._data.sub(b._data))
    if a.requires_grad or b.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = SubBackward(result, [a, b])
    return result


class SubBackward(Function):
    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        return [grad_output, _neg_forward_no_grad(grad_output)]


def _mul_forward(a: Tensor, b: Tensor) -> Tensor:
    result = _make_tensor(a._data.mul(b._data))
    if a.requires_grad or b.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = MulBackward(result, [a, b])
    return result


class MulBackward(Function):
    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        a, b = self.inputs
        grad_a = _make_tensor(grad_output._data.mul(b._data))
        grad_b = _make_tensor(grad_output._data.mul(a._data))
        return [grad_a, grad_b]


def _div_forward(a: Tensor, b: Tensor) -> Tensor:
    result = _make_tensor(a._data.div(b._data))
    if a.requires_grad or b.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = DivBackward(result, [a, b])
    return result


class DivBackward(Function):
    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        a, b = self.inputs
        # d(a/b)/da = 1/b, d(a/b)/db = -a/b^2
        grad_a = _make_tensor(grad_output._data.div(b._data))
        neg_a = a._data.neg()
        b_sq = b._data.mul(b._data)
        grad_b = _make_tensor(grad_output._data.mul(neg_a.div(b_sq)))
        return [grad_a, grad_b]


def _mul_scalar_forward(a: Tensor, scalar: float) -> Tensor:
    result = _make_tensor(a._data.mul_scalar(scalar))
    if a.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = MulScalarBackward(result, [a], scalar)
    return result


class MulScalarBackward(Function):
    def __init__(self, output, inputs, scalar):
        super().__init__(output, inputs)
        self.scalar = scalar

    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        return [_make_tensor(grad_output._data.mul_scalar(self.scalar))]


def _neg_forward(a: Tensor) -> Tensor:
    result = _make_tensor(a._data.neg())
    if a.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = NegBackward(result, [a])
    return result


def _neg_forward_no_grad(a: Tensor) -> Tensor:
    return _make_tensor(a._data.neg())


class NegBackward(Function):
    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        return [_neg_forward_no_grad(grad_output)]


def _matmul_forward(a: Tensor, b: Tensor) -> Tensor:
    # Handle 1D and 2D cases
    a_data = a._data
    b_data = b._data

    if a.ndim == 2 and b.ndim == 2:
        result = _make_tensor(a_data.matmul(b_data))
    elif a.ndim == 2 and b.ndim == 1:
        result = _make_tensor(a_data.mv(b_data))
    elif a.ndim == 1 and b.ndim == 2:
        # (K,) @ (K, N) = (N,) — use transpose trick
        # a @ B = (B^T @ a)^T but for 1D output just do it directly
        a_2d = a_data.unsqueeze(0)  # (1, K)
        r = a_2d.matmul(b_data)  # (1, N)
        result = _make_tensor(r.squeeze(0))  # (N,)
    else:
        raise ValueError(f"matmul not supported for ndim {a.ndim} and {b.ndim}")

    if a.requires_grad or b.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = MatmulBackward(result, [a, b])
    return result


class MatmulBackward(Function):
    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        a, b = self.inputs
        grad_a = None
        grad_b = None

        if a.ndim == 2 and b.ndim == 2:
            # grad_a = grad_output @ b^T
            # grad_b = a^T @ grad_output
            grad_a = _make_tensor(grad_output._data.matmul(b._data.t()))
            grad_b = _make_tensor(a._data.t().contiguous().matmul(grad_output._data))
        elif a.ndim == 2 and b.ndim == 1:
            # y = A @ x, dy/dA = grad ⊗ x, dy/dx = A^T @ grad
            go = grad_output._data.unsqueeze(1)  # (M, 1)
            brow = b._data.unsqueeze(0)  # (1, K)
            grad_a = _make_tensor(go.matmul(brow))  # (M, K)
            grad_b = _make_tensor(a._data.t().contiguous().mv(grad_output._data))  # (K,)
        elif a.ndim == 1 and b.ndim == 2:
            # y = a @ B, dy/da = grad @ B^T, dy/dB = a^T ⊗ grad
            grad_a = _make_tensor(
                grad_output._data.unsqueeze(0).matmul(b._data.t()).squeeze(0)
            )
            acol = a._data.unsqueeze(1)  # (K, 1)
            grow = grad_output._data.unsqueeze(0)  # (1, N)
            grad_b = _make_tensor(acol.matmul(grow))
        else:
            raise ValueError("matmul backward: unsupported ndim combination")

        return [grad_a, grad_b]


def _pow_forward(base: Tensor, exp: Tensor) -> Tensor:
    result = _make_tensor(base._data.pow(exp._data))
    if base.requires_grad or exp.requires_grad:
        result.requires_grad = True
        result._is_leaf = False
        result.grad_fn = PowBackward(result, [base, exp])
    return result


class PowBackward(Function):
    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        base, exp = self.inputs
        # d/dbase: exp * base^(exp-1)
        exp_minus_1 = exp._data.add_scalar(-1.0)
        grad_base = _make_tensor(
            grad_output._data.mul(exp._data.mul(base._data.pow(exp_minus_1)))
        )
        # d/dexp: base^exp * ln(base) — not commonly needed, return None
        return [grad_base, None]


class SumBackward(Function):
    def __init__(self, output, inputs, input_shape):
        super().__init__(output, inputs)
        self.input_shape = input_shape

    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        # grad flows to all elements equally
        n = 1
        for s in self.input_shape:
            n *= s
        data = grad_output._data.tolist()
        val = data[0] if len(data) == 1 else data[0]
        grad = _make_tensor(RustTensor([val] * n, list(self.input_shape)))
        return [grad]


class SumDimBackward(Function):
    def __init__(self, output, inputs, dim, keepdim, input_shape):
        super().__init__(output, inputs)
        self.dim = dim
        self.keepdim = keepdim
        self.input_shape = input_shape

    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        # Expand grad along the summed dimension
        go = grad_output
        if not self.keepdim:
            go = _make_tensor(go._data.unsqueeze(self.dim))
        # Broadcast to input shape
        # Create ones tensor with input shape and multiply
        ones = _make_tensor(RustTensor(
            [1.0] * _prod(self.input_shape),
            list(self.input_shape)
        ))
        grad = _make_tensor(go._data.mul(ones._data))
        return [grad]


class MeanBackward(Function):
    def __init__(self, output, inputs, input_shape, numel):
        super().__init__(output, inputs)
        self.input_shape = input_shape
        self.n = numel

    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        data = grad_output._data.tolist()
        val = data[0] / self.n
        n = _prod(self.input_shape)
        grad = _make_tensor(RustTensor([val] * n, list(self.input_shape)))
        return [grad]


class MeanDimBackward(Function):
    def __init__(self, output, inputs, dim, keepdim, input_shape, dim_size):
        super().__init__(output, inputs)
        self.dim = dim
        self.keepdim = keepdim
        self.input_shape = input_shape
        self.dim_size = dim_size

    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        go = grad_output
        if not self.keepdim:
            go = _make_tensor(go._data.unsqueeze(self.dim))
        go_scaled = _make_tensor(go._data.mul_scalar(1.0 / self.dim_size))
        ones = _make_tensor(RustTensor(
            [1.0] * _prod(self.input_shape),
            list(self.input_shape)
        ))
        grad = _make_tensor(go_scaled._data.mul(ones._data))
        return [grad]


class ReshapeBackward(Function):
    def __init__(self, output, inputs, input_shape):
        super().__init__(output, inputs)
        self.input_shape = input_shape

    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        return [_make_tensor(grad_output._data.reshape(list(self.input_shape)))]


class TransposeBackward(Function):
    def __init__(self, output, inputs, dim0, dim1):
        super().__init__(output, inputs)
        self.dim0 = dim0
        self.dim1 = dim1

    def backward(self, grad_output: Tensor) -> List[Optional[Tensor]]:
        return [_make_tensor(grad_output._data.transpose(self.dim0, self.dim1))]


def _prod(shape):
    r = 1
    for s in shape:
        r *= s
    return r
