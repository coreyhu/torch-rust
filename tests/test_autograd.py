"""Tests for the CakeLamp autograd system."""

import cakelamp
from cakelamp import Tensor
from cakelamp._cakelamp_core import Tensor as RawTensor


def _approx(a, b, tol=1e-4):
    """Check two lists are approximately equal."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"length mismatch: {len(a)} vs {len(b)}"
        for x, y in zip(a, b):
            assert abs(x - y) < tol, f"{x} != {y} (tol={tol})"
    else:
        assert abs(a - b) < tol, f"{a} != {b} (tol={tol})"


def test_simple_add_backward():
    """Test gradient of z = x + y."""
    x = Tensor.from_data([2.0, 3.0], [2], requires_grad=True)
    y = Tensor.from_data([4.0, 5.0], [2], requires_grad=True)
    z = (x + y).sum()
    z.backward()
    _approx(x.grad.tolist(), [1.0, 1.0])
    _approx(y.grad.tolist(), [1.0, 1.0])


def test_mul_backward():
    """Test gradient of z = x * y."""
    x = Tensor.from_data([2.0, 3.0], [2], requires_grad=True)
    y = Tensor.from_data([4.0, 5.0], [2], requires_grad=True)
    z = (x * y).sum()
    z.backward()
    # dz/dx = y, dz/dy = x
    _approx(x.grad.tolist(), [4.0, 5.0])
    _approx(y.grad.tolist(), [2.0, 3.0])


def test_sub_backward():
    """Test gradient of z = x - y."""
    x = Tensor.from_data([2.0, 3.0], [2], requires_grad=True)
    y = Tensor.from_data([4.0, 5.0], [2], requires_grad=True)
    z = (x - y).sum()
    z.backward()
    _approx(x.grad.tolist(), [1.0, 1.0])
    _approx(y.grad.tolist(), [-1.0, -1.0])


def test_matmul_backward():
    """Test gradient of z = sum(A @ B)."""
    # A is 2x2, B is 2x2
    a = Tensor.from_data([1.0, 2.0, 3.0, 4.0], [2, 2], requires_grad=True)
    b = Tensor.from_data([5.0, 6.0, 7.0, 8.0], [2, 2], requires_grad=True)
    c = a @ b
    loss = c.sum()
    loss.backward()
    # dL/dA = ones @ B^T = [[11,15],[11,15]]
    # B^T = [[5,7],[6,8]], ones = [[1,1],[1,1]]
    # dL/dA[i,j] = sum_k(1 * B[j,k]^T) ... actually:
    # dL/dA = grad_output @ B^T where grad_output is ones(2,2)
    # = [[1,1],[1,1]] @ [[5,7],[6,8]] = [[11,15],[11,15]]
    _approx(a.grad.tolist(), [11.0, 15.0, 11.0, 15.0])
    # dL/dB = A^T @ grad_output = A^T @ ones(2,2)
    # = [[1,3],[2,4]] @ [[1,1],[1,1]] = [[4,4],[6,6]]
    _approx(b.grad.tolist(), [4.0, 4.0, 6.0, 6.0])


def test_chain_rule():
    """Test chain rule: z = (x * 2 + 3).sum()."""
    x = Tensor.from_data([1.0, 2.0, 3.0], [3], requires_grad=True)
    two = Tensor.from_data([2.0, 2.0, 2.0], [3])
    three = Tensor.from_data([3.0, 3.0, 3.0], [3])
    z = (x * two + three).sum()
    z.backward()
    # dz/dx = 2
    _approx(x.grad.tolist(), [2.0, 2.0, 2.0])


def test_exp_backward():
    """Test gradient of exp."""
    x = Tensor.from_data([0.0, 1.0], [2], requires_grad=True)
    y = x.exp().sum()
    y.backward()
    # d(exp(x))/dx = exp(x)
    import math
    _approx(x.grad.tolist(), [1.0, math.e])


def test_log_backward():
    """Test gradient of log."""
    x = Tensor.from_data([1.0, 2.0], [2], requires_grad=True)
    y = x.log().sum()
    y.backward()
    # d(log(x))/dx = 1/x
    _approx(x.grad.tolist(), [1.0, 0.5])


def test_relu_backward():
    """Test gradient of ReLU."""
    x = Tensor.from_data([-1.0, 0.5, 2.0], [3], requires_grad=True)
    y = x.relu().sum()
    y.backward()
    # relu'(x) = 1 if x > 0, 0 otherwise
    _approx(x.grad.tolist(), [0.0, 1.0, 1.0])


def test_sigmoid_backward():
    """Test gradient of sigmoid."""
    x = Tensor.from_data([0.0], [1], requires_grad=True)
    y = x.sigmoid().sum()
    y.backward()
    # sigmoid(0) = 0.5, sigmoid'(0) = 0.5 * 0.5 = 0.25
    _approx(x.grad.tolist(), [0.25])


def test_mean_backward():
    """Test gradient of mean."""
    x = Tensor.from_data([1.0, 2.0, 3.0, 4.0], [4], requires_grad=True)
    y = x.mean()
    y.backward()
    # d(mean)/dx = 1/n for all elements
    _approx(x.grad.tolist(), [0.25, 0.25, 0.25, 0.25])


def test_neg_backward():
    """Test gradient of negation."""
    x = Tensor.from_data([1.0, 2.0], [2], requires_grad=True)
    y = (-x).sum()
    y.backward()
    _approx(x.grad.tolist(), [-1.0, -1.0])


def test_no_grad_on_constants():
    """Constants shouldn't accumulate gradients."""
    x = Tensor.from_data([2.0], [1], requires_grad=True)
    c = Tensor.from_data([3.0], [1], requires_grad=False)
    z = (x * c).sum()
    z.backward()
    _approx(x.grad.tolist(), [3.0])
    assert c.grad is None


def test_zero_grad():
    """Test gradient zeroing."""
    x = Tensor.from_data([1.0], [1], requires_grad=True)
    y = (x * x).sum()
    y.backward()
    _approx(x.grad.tolist(), [2.0])

    x.zero_grad()
    assert x.grad is None


def test_mlp_forward_backward():
    """Test a simple 2-layer MLP forward and backward pass."""
    # Input: 1x2, W1: 2x3, W2: 3x1
    x = Tensor.from_data([1.0, 2.0], [1, 2])
    w1 = Tensor.from_data([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [2, 3], requires_grad=True)
    w2 = Tensor.from_data([0.7, 0.8, 0.9], [3, 1], requires_grad=True)

    # Forward
    h = (x @ w1).relu()  # 1x3
    out = h @ w2          # 1x1
    loss = out.sum()

    # Backward
    loss.backward()

    # Just verify gradients exist and are the right shape
    assert w1.grad is not None
    assert w2.grad is not None
    assert list(w1.grad.shape) == [2, 3]
    assert list(w2.grad.shape) == [3, 1]


def test_detach():
    """Test detach stops gradient flow."""
    x = Tensor.from_data([1.0, 2.0], [2], requires_grad=True)
    y = (x * x)
    y_det = y.detach()
    assert y_det.requires_grad is False
    assert y_det.grad_fn is None


def test_transpose_backward():
    """Test gradient through transpose."""
    x = Tensor.from_data([1.0, 2.0, 3.0, 4.0], [2, 2], requires_grad=True)
    y = x.t().sum()
    y.backward()
    _approx(x.grad.tolist(), [1.0, 1.0, 1.0, 1.0])


def test_reshape_backward():
    """Test gradient through reshape."""
    x = Tensor.from_data([1.0, 2.0, 3.0, 4.0], [2, 2], requires_grad=True)
    y = x.reshape([4]).sum()
    y.backward()
    _approx(x.grad.tolist(), [1.0, 1.0, 1.0, 1.0])
