"""Pure-Python tensor backend (f32-only, CPU).

This provides the low-level tensor storage and operations that mirror
the Rust cakelamp-core API. When the PyO3 bindings are ready, this
module can be swapped out for the native Rust backend.

All operations here are pure Python for correctness; the Rust backend
will provide the performance.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple, Union


class Storage:
    """Flat f32 storage, shared via reference counting (Python GC handles it)."""

    __slots__ = ("data",)

    def __init__(self, data: list[float]) -> None:
        self.data = data

    def __len__(self) -> int:
        return len(self.data)


def _contiguous_strides(shape: Sequence[int]) -> list[int]:
    """Compute row-major strides for a given shape."""
    ndim = len(shape)
    if ndim == 0:
        return []
    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


class RawTensor:
    """Low-level tensor: flat storage + shape + strides + offset.

    This mirrors the Rust Tensor struct. Views share storage.
    """

    __slots__ = ("storage", "shape", "strides", "storage_offset")

    def __init__(
        self,
        storage: Storage,
        shape: list[int],
        strides: list[int],
        storage_offset: int = 0,
    ) -> None:
        self.storage = storage
        self.shape = list(shape)
        self.strides = list(strides)
        self.storage_offset = storage_offset

    # ── Constructors ────────────────────────────────────────────

    @staticmethod
    def from_data(data: list[float], shape: list[int]) -> RawTensor:
        expected = 1
        for s in shape:
            expected *= s
        assert len(data) == expected, f"data length {len(data)} != shape product {expected}"
        strides = _contiguous_strides(shape)
        return RawTensor(Storage(list(data)), shape, strides, 0)

    @staticmethod
    def zeros(shape: list[int]) -> RawTensor:
        n = 1
        for s in shape:
            n *= s
        return RawTensor.from_data([0.0] * n, shape)

    @staticmethod
    def ones(shape: list[int]) -> RawTensor:
        n = 1
        for s in shape:
            n *= s
        return RawTensor.from_data([1.0] * n, shape)

    @staticmethod
    def full(shape: list[int], value: float) -> RawTensor:
        n = 1
        for s in shape:
            n *= s
        return RawTensor.from_data([value] * n, shape)

    @staticmethod
    def rand(shape: list[int]) -> RawTensor:
        n = 1
        for s in shape:
            n *= s
        return RawTensor.from_data([random.random() for _ in range(n)], shape)

    @staticmethod
    def randn(shape: list[int]) -> RawTensor:
        n = 1
        for s in shape:
            n *= s
        data = []
        for _ in range(n):
            u1 = max(random.random(), 1e-10)
            u2 = random.random()
            data.append(math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2))
        return RawTensor.from_data(data, shape)

    @staticmethod
    def eye(n: int) -> RawTensor:
        data = [0.0] * (n * n)
        for i in range(n):
            data[i * n + i] = 1.0
        return RawTensor.from_data(data, [n, n])

    # ── Properties ──────────────────────────────────────────────

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    @property
    def is_contiguous(self) -> bool:
        return self.strides == _contiguous_strides(self.shape)

    # ── Indexing ────────────────────────────────────────────────

    def _linear_offset(self, indices: Sequence[int]) -> int:
        offset = self.storage_offset
        for i, idx in enumerate(indices):
            offset += idx * self.strides[i]
        return offset

    def get(self, indices: Sequence[int]) -> float:
        return self.storage.data[self._linear_offset(indices)]

    def set(self, indices: Sequence[int], value: float) -> None:
        self.storage.data[self._linear_offset(indices)] = value

    def item(self) -> float:
        """Get scalar value from a 1-element tensor."""
        assert self.numel == 1, "item() requires a 1-element tensor"
        return self.storage.data[self.storage_offset]

    def to_list(self) -> list[float]:
        """Flatten to list in row-major order."""
        n = self.numel
        ndim = self.ndim
        if ndim == 0:
            return [self.storage.data[self.storage_offset]]
        result = []
        indices = [0] * ndim
        for _ in range(n):
            result.append(self.storage.data[self._linear_offset(indices)])
            for d in range(ndim - 1, -1, -1):
                indices[d] += 1
                if indices[d] < self.shape[d]:
                    break
                indices[d] = 0
        return result

    # ── View ops ────────────────────────────────────────────────

    def contiguous(self) -> RawTensor:
        if self.is_contiguous:
            return self
        return RawTensor.from_data(self.to_list(), list(self.shape))

    def reshape(self, new_shape: list[int]) -> RawTensor:
        # Handle -1 in shape
        neg_idx = -1
        known = 1
        for i, s in enumerate(new_shape):
            if s == -1:
                assert neg_idx == -1, "only one -1 allowed in reshape"
                neg_idx = i
            else:
                known *= s
        if neg_idx >= 0:
            new_shape = list(new_shape)
            new_shape[neg_idx] = self.numel // known

        new_numel = 1
        for s in new_shape:
            new_numel *= s
        assert self.numel == new_numel, f"cannot reshape {self.shape} to {new_shape}"
        t = self.contiguous()
        strides = _contiguous_strides(new_shape)
        return RawTensor(t.storage, list(new_shape), strides, t.storage_offset)

    def transpose(self, dim0: int, dim1: int) -> RawTensor:
        new_shape = list(self.shape)
        new_strides = list(self.strides)
        new_shape[dim0], new_shape[dim1] = new_shape[dim1], new_shape[dim0]
        new_strides[dim0], new_strides[dim1] = new_strides[dim1], new_strides[dim0]
        return RawTensor(self.storage, new_shape, new_strides, self.storage_offset)

    def t(self) -> RawTensor:
        assert self.ndim == 2, "t() requires 2-D tensor"
        return self.transpose(0, 1)

    def unsqueeze(self, dim: int) -> RawTensor:
        new_shape = list(self.shape)
        new_strides = list(self.strides)
        stride_val = self.strides[dim] if dim < len(self.strides) else 1
        new_shape.insert(dim, 1)
        new_strides.insert(dim, stride_val)
        return RawTensor(self.storage, new_shape, new_strides, self.storage_offset)

    def squeeze(self, dim: Optional[int] = None) -> RawTensor:
        new_shape = []
        new_strides = []
        for i, s in enumerate(self.shape):
            remove = (dim is None and s == 1) or (dim is not None and i == dim and s == 1)
            if not remove:
                new_shape.append(s)
                new_strides.append(self.strides[i])
        if not new_shape:
            new_shape = [1]
            new_strides = [1]
        return RawTensor(self.storage, new_shape, new_strides, self.storage_offset)

    def clone(self) -> RawTensor:
        return RawTensor.from_data(self.to_list(), list(self.shape))


# ── Operations (free functions matching Rust ops) ─────────────────

def _broadcast_shape(a: list[int], b: list[int]) -> list[int]:
    ndim = max(len(a), len(b))
    result = [0] * ndim
    for i in range(ndim):
        da = a[i - (ndim - len(a))] if i >= ndim - len(a) else 1
        db = b[i - (ndim - len(b))] if i >= ndim - len(b) else 1
        assert da == db or da == 1 or db == 1, f"shapes {a} and {b} not broadcastable"
        result[i] = max(da, db)
    return result


def _broadcast_to(tensor: RawTensor, target_shape: list[int]) -> RawTensor:
    src_ndim = tensor.ndim
    tgt_ndim = len(target_shape)
    pad = tgt_ndim - src_ndim
    new_strides = [0] * tgt_ndim
    for i in range(tgt_ndim):
        if i < pad:
            new_strides[i] = 0
        else:
            src_dim = i - pad
            if tensor.shape[src_dim] == target_shape[i]:
                new_strides[i] = tensor.strides[src_dim]
            elif tensor.shape[src_dim] == 1:
                new_strides[i] = 0
            else:
                raise ValueError(f"cannot broadcast dim {i}")
    return RawTensor(tensor.storage, list(target_shape), new_strides, tensor.storage_offset)


def _elementwise_binary(a: RawTensor, b: RawTensor, op) -> RawTensor:
    out_shape = _broadcast_shape(a.shape, b.shape)
    a_bc = _broadcast_to(a, out_shape)
    b_bc = _broadcast_to(b, out_shape)
    n = 1
    for s in out_shape:
        n *= s
    ndim = len(out_shape)
    result = []
    indices = [0] * ndim
    for _ in range(n):
        result.append(op(a_bc.get(indices), b_bc.get(indices)))
        for d in range(ndim - 1, -1, -1):
            indices[d] += 1
            if indices[d] < out_shape[d]:
                break
            indices[d] = 0
    return RawTensor.from_data(result, out_shape)


def raw_add(a: RawTensor, b: RawTensor) -> RawTensor:
    return _elementwise_binary(a, b, lambda x, y: x + y)

def raw_sub(a: RawTensor, b: RawTensor) -> RawTensor:
    return _elementwise_binary(a, b, lambda x, y: x - y)

def raw_mul(a: RawTensor, b: RawTensor) -> RawTensor:
    return _elementwise_binary(a, b, lambda x, y: x * y)

def raw_div(a: RawTensor, b: RawTensor) -> RawTensor:
    return _elementwise_binary(a, b, lambda x, y: x / y)

def raw_pow(a: RawTensor, b: RawTensor) -> RawTensor:
    return _elementwise_binary(a, b, lambda x, y: x ** y)

def raw_maximum(a: RawTensor, b: RawTensor) -> RawTensor:
    return _elementwise_binary(a, b, lambda x, y: max(x, y))

def raw_eq(a: RawTensor, b: RawTensor) -> RawTensor:
    return _elementwise_binary(a, b, lambda x, y: 1.0 if abs(x - y) < 1e-6 else 0.0)


def _elementwise_unary(a: RawTensor, op) -> RawTensor:
    data = a.to_list()
    return RawTensor.from_data([op(x) for x in data], list(a.shape))

def raw_neg(a: RawTensor) -> RawTensor:
    return _elementwise_unary(a, lambda x: -x)

def raw_exp(a: RawTensor) -> RawTensor:
    return _elementwise_unary(a, math.exp)

def raw_log(a: RawTensor) -> RawTensor:
    return _elementwise_unary(a, math.log)

def raw_relu(a: RawTensor) -> RawTensor:
    return _elementwise_unary(a, lambda x: max(0.0, x))

def raw_sigmoid(a: RawTensor) -> RawTensor:
    return _elementwise_unary(a, lambda x: 1.0 / (1.0 + math.exp(-x)))

def raw_tanh(a: RawTensor) -> RawTensor:
    return _elementwise_unary(a, math.tanh)

def raw_abs(a: RawTensor) -> RawTensor:
    return _elementwise_unary(a, abs)

def raw_sqrt(a: RawTensor) -> RawTensor:
    return _elementwise_unary(a, math.sqrt)


def raw_add_scalar(a: RawTensor, s: float) -> RawTensor:
    data = a.to_list()
    return RawTensor.from_data([x + s for x in data], list(a.shape))

def raw_mul_scalar(a: RawTensor, s: float) -> RawTensor:
    data = a.to_list()
    return RawTensor.from_data([x * s for x in data], list(a.shape))


# ── In-place ops ───────────────────────────────────────────────

def raw_add_(target: RawTensor, other: RawTensor) -> None:
    """In-place add: target += other (with broadcasting)."""
    out_shape = _broadcast_shape(target.shape, other.shape)
    assert out_shape == target.shape, "in-place op: result shape must match target"
    other_bc = _broadcast_to(other, out_shape)
    n = target.numel
    ndim = target.ndim
    indices = [0] * ndim
    for _ in range(n):
        offset = target._linear_offset(indices)
        target.storage.data[offset] += other_bc.get(indices)
        for d in range(ndim - 1, -1, -1):
            indices[d] += 1
            if indices[d] < out_shape[d]:
                break
            indices[d] = 0

def raw_mul_scalar_(target: RawTensor, s: float) -> None:
    """In-place scalar multiply: target *= s."""
    n = target.numel
    ndim = target.ndim
    indices = [0] * ndim
    for _ in range(n):
        offset = target._linear_offset(indices)
        target.storage.data[offset] *= s
        for d in range(ndim - 1, -1, -1):
            indices[d] += 1
            if indices[d] < target.shape[d]:
                break
            indices[d] = 0


# ── Reductions ─────────────────────────────────────────────────

def raw_sum(a: RawTensor) -> RawTensor:
    return RawTensor.from_data([sum(a.to_list())], [1])

def raw_sum_dim(a: RawTensor, dim: int, keepdim: bool = False) -> RawTensor:
    shape = a.shape
    dim_size = shape[dim]
    out_shape = list(shape)
    out_shape[dim] = 1
    out_numel = 1
    for s in out_shape:
        out_numel *= s
    ndim = a.ndim
    out_strides = _contiguous_strides(out_shape)
    result = [0.0] * out_numel

    indices = [0] * ndim
    for out_idx in range(out_numel):
        remaining = out_idx
        for d in range(ndim):
            indices[d] = remaining // out_strides[d]
            remaining %= out_strides[d]
        s = 0.0
        for k in range(dim_size):
            indices[dim] = k
            s += a.get(indices)
        result[out_idx] = s

    if keepdim:
        return RawTensor.from_data(result, out_shape)
    else:
        squeezed = [s for i, s in enumerate(shape) if i != dim]
        if not squeezed:
            squeezed = [1]
        return RawTensor.from_data(result, squeezed)

def raw_mean(a: RawTensor) -> RawTensor:
    return RawTensor.from_data([sum(a.to_list()) / a.numel], [1])

def raw_mean_dim(a: RawTensor, dim: int, keepdim: bool = False) -> RawTensor:
    s = raw_sum_dim(a, dim, keepdim)
    return raw_mul_scalar(s, 1.0 / a.shape[dim])

def raw_argmax(a: RawTensor, dim: int) -> RawTensor:
    shape = a.shape
    dim_size = shape[dim]
    out_shape = [s for i, s in enumerate(shape) if i != dim]
    if not out_shape:
        out_shape = [1]
    out_numel = 1
    for s in out_shape:
        out_numel *= s
    ndim = a.ndim
    out_strides = _contiguous_strides(out_shape)
    result = [0.0] * out_numel

    outer_indices = [0] * ndim
    for out_idx in range(out_numel):
        remaining = out_idx
        oi = 0
        for d in range(ndim):
            if d == dim:
                outer_indices[d] = 0
                continue
            outer_indices[d] = remaining // out_strides[oi]
            remaining %= out_strides[oi]
            oi += 1
        max_val = float("-inf")
        max_idx = 0
        for k in range(dim_size):
            outer_indices[dim] = k
            v = a.get(outer_indices)
            if v > max_val:
                max_val = v
                max_idx = k
        result[out_idx] = float(max_idx)

    return RawTensor.from_data(result, out_shape)


# ── Matrix ops ─────────────────────────────────────────────────

def raw_matmul(a: RawTensor, b: RawTensor) -> RawTensor:
    assert a.ndim == 2, "matmul requires 2-D tensors"
    assert b.ndim == 2, "matmul requires 2-D tensors"
    m, k = a.shape
    assert b.shape[0] == k, f"matmul dim mismatch: {a.shape} x {b.shape}"
    n = b.shape[1]
    result = [0.0] * (m * n)
    for i in range(m):
        for j in range(n):
            s = 0.0
            for p in range(k):
                s += a.get([i, p]) * b.get([p, j])
            result[i * n + j] = s
    return RawTensor.from_data(result, [m, n])
