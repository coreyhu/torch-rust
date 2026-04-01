"""Tests for cakelamp.optim module."""

from cakelamp import Tensor
from cakelamp.optim import SGD, Adam


class TestSGD:
    def test_minimize_quadratic(self):
        """SGD should minimize x^2 to near 0."""
        x = Tensor([5.0], [1], requires_grad=True)
        opt = SGD([x], lr=0.1)

        for _ in range(100):
            opt.zero_grad()
            loss = x * x
            loss.backward()
            opt.step()

        assert abs(x.data.tolist()[0]) < 0.01

    def test_zero_grad(self):
        x = Tensor([1.0], [1], requires_grad=True)
        opt = SGD([x], lr=0.01)
        loss = x * x
        loss.backward()
        assert x.grad is not None
        opt.zero_grad()
        assert x.grad is None

    def test_momentum(self):
        """SGD with momentum should converge."""
        x = Tensor([5.0], [1], requires_grad=True)
        opt = SGD([x], lr=0.01, momentum=0.9)

        for _ in range(200):
            opt.zero_grad()
            loss = x * x
            loss.backward()
            opt.step()

        assert abs(x.data.tolist()[0]) < 0.5


class TestAdam:
    def test_minimize_quadratic(self):
        """Adam should minimize x^2 to near 0."""
        x = Tensor([5.0], [1], requires_grad=True)
        opt = Adam([x], lr=0.1)

        for _ in range(200):
            opt.zero_grad()
            loss = x * x
            loss.backward()
            opt.step()

        assert abs(x.data.tolist()[0]) < 0.5

    def test_zero_grad(self):
        x = Tensor([1.0], [1], requires_grad=True)
        opt = Adam([x], lr=0.01)
        loss = x * x
        loss.backward()
        assert x.grad is not None
        opt.zero_grad()
        assert x.grad is None

    def test_multiple_params(self):
        """Adam should handle multiple parameters."""
        x = Tensor([3.0], [1], requires_grad=True)
        y = Tensor([4.0], [1], requires_grad=True)
        opt = Adam([x, y], lr=0.1)

        for _ in range(200):
            opt.zero_grad()
            loss = x * x + y * y
            loss.backward()
            opt.step()

        assert abs(x.data.tolist()[0]) < 1.0
        assert abs(y.data.tolist()[0]) < 1.0
