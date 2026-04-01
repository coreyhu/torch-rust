"""Tests for CakeLamp autograd system.

Tests gradient computation for all differentiable operations using
numerical gradient checking (finite differences).
"""

from __future__ import annotations

import math
import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from cakelamp.tensor import Tensor


def numerical_gradient(fn, inputs, input_idx, eps=1e-4):
    """Compute numerical gradient using central finite differences.

    Args:
        fn: Function that takes a list of Tensors and returns a scalar Tensor.
        inputs: List of input Tensors.
        input_idx: Which input to differentiate with respect to.
        eps: Perturbation size.

    Returns:
        List of float gradients for each element of inputs[input_idx].
    """
    x = inputs[input_idx]
    grad = []
    data = x._data.to_list()
    shape = list(x._data.shape)

    for i in range(len(data)):
        # f(x + eps)
        data_plus = list(data)
        data_plus[i] += eps
        from cakelamp._tensor_backend import RawTensor
        inputs_plus = list(inputs)
        inputs_plus[input_idx] = Tensor._from_raw(
            RawTensor.from_data(data_plus, shape), requires_grad=False
        )
        f_plus = fn(inputs_plus).item()

        # f(x - eps)
        data_minus = list(data)
        data_minus[i] -= eps
        inputs_minus = list(inputs)
        inputs_minus[input_idx] = Tensor._from_raw(
            RawTensor.from_data(data_minus, shape), requires_grad=False
        )
        f_minus = fn(inputs_minus).item()

        grad.append((f_plus - f_minus) / (2 * eps))

    return grad


def check_gradient(fn, inputs, rtol=1e-3, atol=1e-5):
    """Check autograd gradients against numerical gradients.

    Args:
        fn: Function that takes a list of Tensors and returns a scalar Tensor.
        inputs: List of input Tensors (must have requires_grad=True).
        rtol: Relative tolerance.
        atol: Absolute tolerance.
    """
    # Forward + backward with autograd
    result = fn(inputs)
    result.backward()

    for idx, inp in enumerate(inputs):
        if not inp.requires_grad:
            continue
        assert inp.grad is not None, f"grad is None for input {idx}"
        analytical = inp.grad.tolist()
        numerical = numerical_gradient(fn, inputs, idx)

        for j, (a, n) in enumerate(zip(analytical, numerical)):
            assert abs(a - n) < atol + rtol * abs(n), (
                f"Gradient mismatch for input {idx}, element {j}: "
                f"analytical={a:.6f}, numerical={n:.6f}"
            )


# ===========================================================================
# Basic tensor tests
# ===========================================================================
class TestTensor:
    def test_create_from_list(self):
        t = Tensor([1.0, 2.0, 3.0])
        assert t.shape == [3]
        assert t.tolist() == [1.0, 2.0, 3.0]

    def test_create_2d(self):
        t = Tensor([[1.0, 2.0], [3.0, 4.0]])
        assert t.shape == [2, 2]

    def test_create_scalar(self):
        t = Tensor(5.0)
        assert t.item() == 5.0

    def test_zeros_ones(self):
        z = Tensor.zeros([2, 3])
        assert z.shape == [2, 3]
        assert all(v == 0.0 for v in z.tolist())

        o = Tensor.ones([3])
        assert all(v == 1.0 for v in o.tolist())

    def test_requires_grad(self):
        t = Tensor([1.0], requires_grad=True)
        assert t.requires_grad
        assert t.grad is None

    def test_detach(self):
        t = Tensor([1.0], requires_grad=True)
        d = t.detach()
        assert not d.requires_grad


# ===========================================================================
# Autograd gradient tests
# ===========================================================================
class TestAdd:
    def test_add_grad(self):
        a = Tensor([2.0, 3.0], requires_grad=True)
        b = Tensor([4.0, 5.0], requires_grad=True)
        check_gradient(lambda xs: (xs[0] + xs[1]).sum(), [a, b])

    def test_add_scalar(self):
        a = Tensor([2.0, 3.0], requires_grad=True)
        check_gradient(lambda xs: (xs[0] + 1.0).sum(), [a])

    def test_add_broadcast(self):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        b = Tensor([10.0, 20.0], requires_grad=True)
        check_gradient(lambda xs: (xs[0] + xs[1]).sum(), [a, b])


class TestSub:
    def test_sub_grad(self):
        a = Tensor([5.0, 6.0], requires_grad=True)
        b = Tensor([2.0, 3.0], requires_grad=True)
        check_gradient(lambda xs: (xs[0] - xs[1]).sum(), [a, b])


class TestMul:
    def test_mul_grad(self):
        a = Tensor([2.0, 3.0], requires_grad=True)
        b = Tensor([4.0, 5.0], requires_grad=True)
        check_gradient(lambda xs: (xs[0] * xs[1]).sum(), [a, b])

    def test_mul_scalar(self):
        a = Tensor([2.0, 3.0], requires_grad=True)
        check_gradient(lambda xs: (xs[0] * 3.0).sum(), [a])

    def test_mul_broadcast(self):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        b = Tensor([2.0, 3.0], requires_grad=True)
        check_gradient(lambda xs: (xs[0] * xs[1]).sum(), [a, b])


class TestDiv:
    def test_div_grad(self):
        a = Tensor([6.0, 8.0], requires_grad=True)
        b = Tensor([2.0, 4.0], requires_grad=True)
        check_gradient(lambda xs: (xs[0] / xs[1]).sum(), [a, b])


class TestPow:
    def test_pow_grad(self):
        a = Tensor([2.0, 3.0], requires_grad=True)
        check_gradient(lambda xs: (xs[0] ** 2).sum(), [a])

    def test_pow_grad_cube(self):
        a = Tensor([2.0, 3.0], requires_grad=True)
        check_gradient(lambda xs: (xs[0] ** 3).sum(), [a])


class TestNeg:
    def test_neg_grad(self):
        a = Tensor([2.0, -3.0], requires_grad=True)
        check_gradient(lambda xs: (-xs[0]).sum(), [a])


class TestExp:
    def test_exp_grad(self):
        a = Tensor([0.5, 1.0], requires_grad=True)
        check_gradient(lambda xs: xs[0].exp().sum(), [a])


class TestLog:
    def test_log_grad(self):
        a = Tensor([1.0, 2.0], requires_grad=True)
        check_gradient(lambda xs: xs[0].log().sum(), [a])


class TestRelu:
    def test_relu_grad(self):
        a = Tensor([-1.0, 0.5, 2.0], requires_grad=True)
        check_gradient(lambda xs: xs[0].relu().sum(), [a])


class TestSigmoid:
    def test_sigmoid_grad(self):
        a = Tensor([0.0, 1.0, -1.0], requires_grad=True)
        check_gradient(lambda xs: xs[0].sigmoid().sum(), [a])


class TestTanh:
    def test_tanh_grad(self):
        a = Tensor([0.0, 0.5, -0.5], requires_grad=True)
        check_gradient(lambda xs: xs[0].tanh().sum(), [a])


class TestMatmul:
    def test_matmul_grad(self):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        b = Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
        check_gradient(lambda xs: (xs[0] @ xs[1]).sum(), [a, b])

    def test_matmul_non_square(self):
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        b = Tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]], requires_grad=True)
        check_gradient(lambda xs: (xs[0] @ xs[1]).sum(), [a, b])


class TestSum:
    def test_sum_grad(self):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        check_gradient(lambda xs: xs[0].sum(), [a])

    def test_sum_dim_grad(self):
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        check_gradient(lambda xs: xs[0].sum(dim=0).sum(), [a])
        # Reset grad
        a.grad = None
        check_gradient(lambda xs: xs[0].sum(dim=1).sum(), [a])


class TestMean:
    def test_mean_grad(self):
        a = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
        check_gradient(lambda xs: xs[0].mean(), [a])


class TestReshape:
    def test_reshape_grad(self):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        check_gradient(lambda xs: xs[0].reshape(4).sum(), [a])


class TestTranspose:
    def test_transpose_grad(self):
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        check_gradient(lambda xs: xs[0].t().sum(), [a])


# ===========================================================================
# Composition tests
# ===========================================================================
class TestComposed:
    def test_linear_layer(self):
        """Test gradient through a linear layer: y = x @ W + b"""
        x = Tensor([[1.0, 2.0]], requires_grad=True)
        W = Tensor([[0.5, 0.3], [0.7, 0.1]], requires_grad=True)
        b = Tensor([0.1, 0.2], requires_grad=True)

        check_gradient(lambda xs: (xs[0] @ xs[1] + xs[2]).sum(), [x, W, b])

    def test_quadratic(self):
        """Test gradient of x^2 + 2x + 1"""
        x = Tensor([3.0], requires_grad=True)
        check_gradient(
            lambda xs: (xs[0] ** 2 + xs[0] * 2.0 + 1.0).sum(),
            [x],
        )

    def test_mse_loss(self):
        """Test gradient through MSE loss."""
        pred = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        target = Tensor([1.5, 2.5, 3.5])

        def mse(xs):
            diff = xs[0] - target
            return (diff * diff).mean()

        check_gradient(mse, [pred])

    def test_chain_of_ops(self):
        """Test gradient through a chain: relu(x @ W).sum()"""
        x = Tensor([[0.5, -0.3]], requires_grad=True)
        W = Tensor([[0.7, 0.2], [-0.4, 0.6]], requires_grad=True)

        check_gradient(lambda xs: (xs[0] @ xs[1]).relu().sum(), [x, W])

    def test_sigmoid_cross_entropy_like(self):
        """Test gradient through sigmoid + log loss."""
        x = Tensor([0.5, -0.2], requires_grad=True)

        def loss(xs):
            sig = xs[0].sigmoid()
            return (-sig.log()).sum()

        check_gradient(loss, [x])

    def test_multiple_uses(self):
        """Test gradient when a tensor is used multiple times."""
        x = Tensor([2.0, 3.0], requires_grad=True)
        check_gradient(lambda xs: (xs[0] * xs[0]).sum(), [x])

    def test_backward_accumulates(self):
        """Gradients should accumulate when a tensor is used multiple times."""
        x = Tensor([3.0], requires_grad=True)
        y = x + x  # dy/dx = 2
        z = y.sum()
        z.backward()
        # grad should be 2.0 (accumulated from both uses)
        assert abs(x.grad.item() - 2.0) < 1e-5


# ===========================================================================
# In-place ops tests (for optimizer compatibility)
# ===========================================================================
class TestInPlace:
    def test_add_inplace(self):
        a = Tensor([1.0, 2.0, 3.0])
        b = Tensor([10.0, 20.0, 30.0])
        a.add_(b)
        assert a.tolist() == [11.0, 22.0, 33.0]

    def test_mul_inplace(self):
        a = Tensor([2.0, 4.0, 6.0])
        a.mul_(0.5)
        assert a.tolist() == [1.0, 2.0, 3.0]

    def test_zero_inplace(self):
        a = Tensor([1.0, 2.0, 3.0])
        a.zero_()
        assert a.tolist() == [0.0, 0.0, 0.0]

    def test_zeros_like(self):
        a = Tensor([1.0, 2.0, 3.0])
        z = a.zeros_like()
        assert z.shape == [3]
        assert all(v == 0.0 for v in z.tolist())


# ===========================================================================
# View ops tests
# ===========================================================================
class TestViewOps:
    def test_reshape(self):
        t = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        r = t.reshape(3, 2)
        assert r.shape == [3, 2]
        assert r.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    def test_reshape_neg1(self):
        t = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        r = t.reshape(-1)
        assert r.shape == [6]

    def test_transpose(self):
        t = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        tt = t.t()
        assert tt.shape == [3, 2]

    def test_argmax(self):
        t = Tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
        idx = t.argmax(dim=1)
        assert idx.tolist() == [1.0, 2.0]
