"""Tests for CakeLamp autograd (reverse-mode automatic differentiation)."""

import pytest
import math

from cakelamp import Tensor, F


def approx(a, b, tol=1e-4):
    """Check if two floats are approximately equal."""
    return abs(a - b) < tol


class TestBasicAutograd:
    def test_sum_of_squares(self):
        """y = sum(x^2), dy/dx = 2x"""
        x = Tensor([2.0, 3.0], requires_grad=True)
        y = (x * x).sum()
        assert approx(y.item(), 13.0)
        y.backward()
        grads = x.grad.tolist()
        assert approx(grads[0], 4.0)
        assert approx(grads[1], 6.0)

    def test_add_grad(self):
        """y = sum(a + b), dy/da = 1, dy/db = 1"""
        a = Tensor([1.0, 2.0], requires_grad=True)
        b = Tensor([3.0, 4.0], requires_grad=True)
        y = (a + b).sum()
        y.backward()
        assert a.grad.tolist() == [1.0, 1.0]
        assert b.grad.tolist() == [1.0, 1.0]

    def test_sub_grad(self):
        """y = sum(a - b), dy/da = 1, dy/db = -1"""
        a = Tensor([5.0, 6.0], requires_grad=True)
        b = Tensor([1.0, 2.0], requires_grad=True)
        y = (a - b).sum()
        y.backward()
        assert a.grad.tolist() == [1.0, 1.0]
        assert b.grad.tolist() == [-1.0, -1.0]

    def test_mul_grad(self):
        """y = sum(a * b), dy/da = b, dy/db = a"""
        a = Tensor([2.0, 3.0], requires_grad=True)
        b = Tensor([4.0, 5.0], requires_grad=True)
        y = (a * b).sum()
        y.backward()
        assert a.grad.tolist() == [4.0, 5.0]
        assert b.grad.tolist() == [2.0, 3.0]

    def test_neg_grad(self):
        """y = sum(-x), dy/dx = -1"""
        x = Tensor([1.0, 2.0], requires_grad=True)
        y = (-x).sum()
        y.backward()
        assert x.grad.tolist() == [-1.0, -1.0]

    def test_scalar_mul_grad(self):
        """y = sum(3 * x), dy/dx = 3"""
        x = Tensor([1.0, 2.0], requires_grad=True)
        y = (x * 3.0).sum()
        y.backward()
        assert x.grad.tolist() == [3.0, 3.0]

    def test_chain_rule(self):
        """y = sum((x * 2 + 1)^2), check chain rule"""
        x = Tensor([1.0, 2.0], requires_grad=True)
        t = x * 2.0 + 1.0  # [3, 5]
        y = (t * t).sum()   # 9 + 25 = 34
        assert approx(y.item(), 34.0)
        y.backward()
        # dy/dx = 2 * (2x + 1) * 2 = 4 * (2x+1)
        # x=1: 4*3=12, x=2: 4*5=20
        grads = x.grad.tolist()
        assert approx(grads[0], 12.0)
        assert approx(grads[1], 20.0)


class TestMatmulAutograd:
    def test_matmul_grad(self):
        """y = sum(A @ B), check gradients of A and B"""
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        b = Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
        y = (a @ b).sum()
        y.backward()
        # dy/dA = ones @ B^T, dy/dB = A^T @ ones
        # But for sum: dL/d(AB)_ij = 1 for all i,j
        # dL/dA = 1 @ B^T = [[5+6, 7+8], [5+6, 7+8]] = [[11,15],[11,15]]
        a_grad = a.grad.tolist()
        assert approx(a_grad[0], 11.0)
        assert approx(a_grad[1], 15.0)
        assert approx(a_grad[2], 11.0)
        assert approx(a_grad[3], 15.0)

    def test_mv_grad(self):
        """y = sum(A @ x)"""
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        x = Tensor([1.0, 1.0], requires_grad=True)
        y = (a @ x).sum()
        y.backward()
        # A @ x = [3, 7], sum = 10
        assert approx(y.item(), 10.0)
        # dy/dx = A^T @ ones = [4, 6]
        x_grad = x.grad.tolist()
        assert approx(x_grad[0], 4.0)
        assert approx(x_grad[1], 6.0)


class TestReductionAutograd:
    def test_sum_grad(self):
        x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        y = x.sum()
        y.backward()
        assert x.grad.tolist() == [1.0, 1.0, 1.0, 1.0]

    def test_mean_grad(self):
        x = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
        y = x.mean()
        y.backward()
        grads = x.grad.tolist()
        for g in grads:
            assert approx(g, 0.25)

    def test_sum_dim_grad(self):
        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        y = x.sum(dim=1)  # [6, 15]
        z = y.sum()  # 21
        z.backward()
        # Each element contributes 1 to its row sum, then 1 to total
        assert x.grad.tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


class TestActivationAutograd:
    def test_relu_grad(self):
        x = Tensor([-1.0, 0.0, 1.0, 2.0], requires_grad=True)
        y = F.relu(x).sum()
        y.backward()
        assert x.grad.tolist() == [0.0, 0.0, 1.0, 1.0]

    def test_sigmoid_grad(self):
        x = Tensor([0.0], requires_grad=True)
        y = F.sigmoid(x).sum()
        y.backward()
        # sigmoid'(0) = 0.25
        assert approx(x.grad.item(), 0.25)

    def test_exp_grad(self):
        x = Tensor([0.0, 1.0], requires_grad=True)
        y = F.exp(x).sum()
        y.backward()
        # d/dx exp(x) = exp(x)
        grads = x.grad.tolist()
        assert approx(grads[0], 1.0)  # exp(0) = 1
        assert approx(grads[1], math.e)  # exp(1) = e

    def test_log_grad(self):
        x = Tensor([1.0, 2.0], requires_grad=True)
        y = F.log(x).sum()
        y.backward()
        # d/dx ln(x) = 1/x
        grads = x.grad.tolist()
        assert approx(grads[0], 1.0)
        assert approx(grads[1], 0.5)


class TestCrossEntropyAutograd:
    def test_cross_entropy_grad(self):
        """Test that cross-entropy produces valid gradients."""
        logits = Tensor([[2.0, 1.0, 0.1]], requires_grad=True)
        targets = Tensor([0.0])
        loss = F.cross_entropy_loss(logits, targets)
        loss.backward()
        # Gradients should exist and sum to ~0 (softmax property)
        grad = logits.grad.tolist()
        assert len(grad) == 3
        # Softmax grad for correct class should be negative
        assert grad[0] < 0  # correct class
        assert grad[1] > 0
        assert grad[2] > 0
        # Sum should be approximately 0
        assert approx(sum(grad), 0.0, tol=1e-5)


class TestDetach:
    def test_detach(self):
        x = Tensor([1.0, 2.0], requires_grad=True)
        y = x.detach()
        assert not y.requires_grad

    def test_no_grad_propagation(self):
        x = Tensor([1.0, 2.0], requires_grad=True)
        y = x * 2.0
        z = y.detach()
        w = (z + 1.0).sum()
        # This should not track gradients back to x
        assert w.grad_fn is None


class TestViewAutograd:
    def test_reshape_grad(self):
        x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        y = x.reshape(4)
        z = y.sum()
        z.backward()
        assert x.grad.tolist() == [1.0, 1.0, 1.0, 1.0]

    def test_transpose_grad(self):
        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        y = x.t()  # (3, 2)
        z = (y * 2.0).sum()
        z.backward()
        assert x.grad.tolist() == [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
