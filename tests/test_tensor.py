"""Tests for the cakelamp Python frontend."""

import cakelamp
from cakelamp import Tensor


def test_create_from_data():
    t = Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    assert t.shape == [2, 2]
    assert t.ndim == 2
    assert t.numel == 4
    assert t.tolist() == [1.0, 2.0, 3.0, 4.0]


def test_zeros():
    t = Tensor.zeros([3, 3])
    assert t.shape == [3, 3]
    assert t.tolist() == [0.0] * 9


def test_ones():
    t = Tensor.ones([2, 3])
    assert t.shape == [2, 3]
    assert t.tolist() == [1.0] * 6


def test_full():
    t = Tensor.full([2, 2], 3.14)
    assert all(abs(x - 3.14) < 1e-5 for x in t.tolist())


def test_rand():
    t = Tensor.rand([10])
    assert t.shape == [10]
    assert all(0.0 <= x < 1.0 for x in t.tolist())


def test_randn():
    t = Tensor.randn([100])
    assert t.shape == [100]
    # Just check it doesn't crash and produces reasonable values
    assert len(t.tolist()) == 100


def test_eye():
    t = Tensor.eye(3)
    assert t.shape == [3, 3]
    data = t.tolist()
    assert data == [1, 0, 0, 0, 1, 0, 0, 0, 1]


def test_arange():
    t = Tensor.arange(0.0, 5.0)
    assert t.shape == [5]
    assert t.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_add():
    a = Tensor([1.0, 2.0, 3.0], [3])
    b = Tensor([4.0, 5.0, 6.0], [3])
    c = a + b
    assert c.tolist() == [5.0, 7.0, 9.0]


def test_sub():
    a = Tensor([4.0, 5.0, 6.0], [3])
    b = Tensor([1.0, 2.0, 3.0], [3])
    c = a - b
    assert c.tolist() == [3.0, 3.0, 3.0]


def test_mul():
    a = Tensor([2.0, 3.0], [2])
    b = Tensor([4.0, 5.0], [2])
    c = a * b
    assert c.tolist() == [8.0, 15.0]


def test_div():
    a = Tensor([6.0, 10.0], [2])
    b = Tensor([2.0, 5.0], [2])
    c = a / b
    assert c.tolist() == [3.0, 2.0]


def test_neg():
    a = Tensor([1.0, -2.0, 3.0], [3])
    b = -a
    assert b.tolist() == [-1.0, 2.0, -3.0]


def test_matmul():
    a = Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    b = Tensor([5.0, 6.0, 7.0, 8.0], [2, 2])
    c = a @ b
    assert c.shape == [2, 2]
    assert c.tolist() == [19.0, 22.0, 43.0, 50.0]


def test_transpose():
    t = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
    tr = t.t()
    assert tr.shape == [3, 2]
    assert not tr.is_contiguous()


def test_reshape():
    t = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
    r = t.reshape([3, 2])
    assert r.shape == [3, 2]
    assert r.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_sum():
    t = Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    s = t.sum()
    assert abs(s.item() - 10.0) < 1e-6


def test_sum_dim():
    t = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
    s = t.sum(dim=0)
    assert s.tolist() == [5.0, 7.0, 9.0]
    s = t.sum(dim=1)
    assert s.tolist() == [6.0, 15.0]


def test_mean():
    t = Tensor([1.0, 2.0, 3.0, 4.0], [4])
    m = t.mean()
    assert abs(m.item() - 2.5) < 1e-6


def test_exp():
    t = Tensor([0.0, 1.0], [2])
    e = t.exp()
    data = e.tolist()
    assert abs(data[0] - 1.0) < 1e-6
    assert abs(data[1] - 2.718281828) < 1e-4


def test_relu():
    t = Tensor([-2.0, -1.0, 0.0, 1.0, 2.0], [5])
    r = t.relu()
    assert r.tolist() == [0.0, 0.0, 0.0, 1.0, 2.0]


def test_broadcasting():
    a = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
    b = Tensor([10.0, 20.0, 30.0], [3])
    c = a + b
    assert c.shape == [2, 3]
    assert c.tolist() == [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]


def test_inplace_add():
    a = Tensor([1.0, 2.0, 3.0], [3])
    b = Tensor([10.0, 20.0, 30.0], [3])
    a.add_(b)
    assert a.tolist() == [11.0, 22.0, 33.0]


def test_mul_scalar_inplace():
    a = Tensor([1.0, 2.0, 3.0], [3])
    a.mul_scalar_(2.0)
    assert a.tolist() == [2.0, 4.0, 6.0]


def test_unsqueeze_squeeze():
    t = Tensor([1.0, 2.0, 3.0], [3])
    u = t.unsqueeze(0)
    assert u.shape == [1, 3]
    s = u.squeeze()
    assert s.shape == [3]


def test_argmax():
    t = Tensor([1.0, 5.0, 3.0, 4.0, 2.0, 6.0], [2, 3])
    idx = t.argmax(1)
    assert idx.tolist() == [1.0, 2.0]


def test_repr():
    t = Tensor([1.0, 2.0], [2])
    r = repr(t)
    assert "Tensor" in r


def test_module_functions():
    a = Tensor([1.0, 2.0], [2])
    b = Tensor([3.0, 4.0], [2])
    assert cakelamp.add(a, b).tolist() == [4.0, 6.0]
    assert cakelamp.mul(a, b).tolist() == [3.0, 8.0]

    m = Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    n = Tensor([5.0, 6.0, 7.0, 8.0], [2, 2])
    result = cakelamp.matmul(m, n)
    assert result.tolist() == [19.0, 22.0, 43.0, 50.0]
