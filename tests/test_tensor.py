"""Tests for CakeLamp tensor operations and Python frontend."""

import pytest
import math

from cakelamp import Tensor, F
from cakelamp._cakelamp_core import RustTensor


class TestTensorCreation:
    def test_from_list(self):
        t = Tensor([1.0, 2.0, 3.0])
        assert t.shape == (3,)
        assert t.tolist() == [1.0, 2.0, 3.0]

    def test_from_nested_list(self):
        t = Tensor([[1.0, 2.0], [3.0, 4.0]])
        assert t.shape == (2, 2)
        assert t.tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_from_scalar(self):
        t = Tensor(3.14)
        assert t.shape == (1,)
        assert abs(t.item() - 3.14) < 1e-6

    def test_numel(self):
        t = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        assert t.numel() == 6

    def test_ndim(self):
        t = Tensor([[1.0, 2.0], [3.0, 4.0]])
        assert t.ndim == 2
        assert t.dim() == 2


class TestTensorOps:
    def test_add(self):
        a = Tensor([1.0, 2.0, 3.0])
        b = Tensor([4.0, 5.0, 6.0])
        c = a + b
        assert c.tolist() == [5.0, 7.0, 9.0]

    def test_add_scalar(self):
        a = Tensor([1.0, 2.0, 3.0])
        c = a + 10.0
        assert c.tolist() == [11.0, 12.0, 13.0]

    def test_sub(self):
        a = Tensor([10.0, 20.0, 30.0])
        b = Tensor([1.0, 2.0, 3.0])
        c = a - b
        assert c.tolist() == [9.0, 18.0, 27.0]

    def test_mul(self):
        a = Tensor([2.0, 3.0, 4.0])
        b = Tensor([5.0, 6.0, 7.0])
        c = a * b
        assert c.tolist() == [10.0, 18.0, 28.0]

    def test_mul_scalar(self):
        a = Tensor([1.0, 2.0, 3.0])
        c = a * 2.0
        assert c.tolist() == [2.0, 4.0, 6.0]

    def test_div(self):
        a = Tensor([10.0, 20.0, 30.0])
        b = Tensor([2.0, 4.0, 5.0])
        c = a / b
        assert c.tolist() == [5.0, 5.0, 6.0]

    def test_neg(self):
        a = Tensor([1.0, -2.0, 3.0])
        b = -a
        assert b.tolist() == [-1.0, 2.0, -3.0]

    def test_matmul(self):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]])
        b = Tensor([[5.0, 6.0], [7.0, 8.0]])
        c = a @ b
        assert c.shape == (2, 2)
        assert c.tolist() == [19.0, 22.0, 43.0, 50.0]

    def test_matmul_mv(self):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]])
        b = Tensor([1.0, 1.0])
        c = a @ b
        assert c.shape == (2,)
        assert c.tolist() == [3.0, 7.0]

    def test_pow(self):
        a = Tensor([2.0, 3.0])
        b = a ** 2
        assert b.tolist() == [4.0, 9.0]


class TestReductions:
    def test_sum_all(self):
        t = Tensor([[1.0, 2.0], [3.0, 4.0]])
        s = t.sum()
        assert abs(s.item() - 10.0) < 1e-6

    def test_sum_dim(self):
        t = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        s0 = t.sum(dim=0)
        assert s0.tolist() == [5.0, 7.0, 9.0]
        s1 = t.sum(dim=1)
        assert s1.tolist() == [6.0, 15.0]

    def test_mean_all(self):
        t = Tensor([1.0, 2.0, 3.0, 4.0])
        m = t.mean()
        assert abs(m.item() - 2.5) < 1e-6

    def test_argmax(self):
        t = Tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
        idx = t.argmax(dim=1)
        assert idx.tolist() == [1.0, 2.0]


class TestViewOps:
    def test_reshape(self):
        t = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        r = t.reshape(2, 3)
        assert r.shape == (2, 3)
        assert r.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    def test_transpose(self):
        t = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        tt = t.t()
        assert tt.shape == (3, 2)

    def test_unsqueeze_squeeze(self):
        t = Tensor([1.0, 2.0, 3.0])
        u = t.unsqueeze(0)
        assert u.shape == (1, 3)
        s = u.squeeze(0)
        assert s.shape == (3,)


class TestBroadcasting:
    def test_add_broadcast(self):
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        b = Tensor([10.0, 20.0, 30.0])
        c = a + b
        assert c.shape == (2, 3)
        assert c.tolist() == [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]


class TestFunctional:
    def test_relu(self):
        x = Tensor([-1.0, 0.0, 1.0, 2.0])
        y = F.relu(x)
        assert y.tolist() == [0.0, 0.0, 1.0, 2.0]

    def test_sigmoid(self):
        x = Tensor([0.0])
        y = F.sigmoid(x)
        assert abs(y.item() - 0.5) < 1e-6

    def test_softmax(self):
        x = Tensor([[1.0, 2.0, 3.0]])
        s = F.softmax(x, dim=1)
        data = s.tolist()
        assert abs(sum(data) - 1.0) < 1e-5
        assert data[0] < data[1] < data[2]

    def test_log_softmax(self):
        x = Tensor([[1.0, 2.0, 3.0]])
        ls = F.log_softmax(x, dim=1)
        data = ls.tolist()
        # exp of log_softmax should sum to 1
        exp_sum = sum(math.exp(v) for v in data)
        assert abs(exp_sum - 1.0) < 1e-5

    def test_cross_entropy(self):
        logits = Tensor([[2.0, 1.0, 0.1], [0.1, 2.0, 0.3]])
        targets = Tensor([0.0, 1.0])
        loss = F.cross_entropy_loss(logits, targets)
        assert loss.item() < 1.0  # Should be small since predictions match targets
