"""Tests for CakeLamp optimizers.

Uses a mock Tensor class that simulates the expected CakeLamp tensor API
so optimizers can be tested independently of the Rust backend.
"""

from __future__ import annotations

import math
import sys
import os

import pytest

# Add the python directory to path so we can import cakelamp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))


# ---------------------------------------------------------------------------
# Mock Tensor for testing optimizers without the Rust backend
# ---------------------------------------------------------------------------
class MockTensor:
    """Minimal tensor mock that supports the ops optimizers need:
    add_, mul_, clone, sqrt, zeros_like, and arithmetic (+, *, /).
    """

    def __init__(self, values: list[float]) -> None:
        self.values = list(values)
        self.grad: MockTensor | None = None
        self.data: MockTensor = self

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, idx: int) -> float:
        return self.values[idx]

    def clone(self) -> MockTensor:
        t = MockTensor(list(self.values))
        return t

    def zeros_like(self) -> MockTensor:
        return MockTensor([0.0] * len(self.values))

    def add_(self, other: MockTensor | float) -> MockTensor:
        if isinstance(other, MockTensor):
            for i in range(len(self.values)):
                self.values[i] += other.values[i]
        else:
            for i in range(len(self.values)):
                self.values[i] += other
        return self

    def mul_(self, scalar: float) -> MockTensor:
        for i in range(len(self.values)):
            self.values[i] *= scalar
        return self

    def sqrt(self) -> MockTensor:
        return MockTensor([math.sqrt(v) for v in self.values])

    def __add__(self, other: MockTensor | float) -> MockTensor:
        if isinstance(other, MockTensor):
            return MockTensor([a + b for a, b in zip(self.values, other.values)])
        return MockTensor([v + other for v in self.values])

    def __radd__(self, other: float) -> MockTensor:
        return self.__add__(other)

    def __mul__(self, scalar: float | MockTensor) -> MockTensor:
        if isinstance(scalar, MockTensor):
            return MockTensor([a * b for a, b in zip(self.values, scalar.values)])
        return MockTensor([v * scalar for v in self.values])

    def __rmul__(self, scalar: float) -> MockTensor:
        return self.__mul__(scalar)

    def __truediv__(self, other: MockTensor | float) -> MockTensor:
        if isinstance(other, MockTensor):
            return MockTensor([a / b for a, b in zip(self.values, other.values)])
        return MockTensor([v / other for v in self.values])

    def __repr__(self) -> str:
        return f"MockTensor({self.values})"


class MockParameter:
    """Mock parameter that mimics a CakeLamp Parameter (has .data and .grad)."""

    def __init__(self, values: list[float]) -> None:
        self.data = MockTensor(values)
        self.grad: MockTensor | None = None


# ---------------------------------------------------------------------------
# Import optimizers
# ---------------------------------------------------------------------------
from cakelamp.optim.optimizer import Optimizer
from cakelamp.optim.sgd import SGD
from cakelamp.optim.adam import Adam


# ===========================================================================
# Base Optimizer tests
# ===========================================================================
class TestOptimizer:
    def test_empty_params_raises(self):
        with pytest.raises(ValueError, match="empty parameter list"):
            Optimizer([], defaults={})

    def test_dict_params_raises(self):
        with pytest.raises(TypeError, match="should be an iterable"):
            Optimizer({"params": []}, defaults={})

    def test_param_groups_created(self):
        p1 = MockParameter([1.0])
        p2 = MockParameter([2.0])
        opt = SGD([p1, p2], lr=0.1)
        assert len(opt.param_groups) == 1
        assert len(opt.param_groups[0]["params"]) == 2

    def test_multiple_param_groups(self):
        p1 = MockParameter([1.0])
        p2 = MockParameter([2.0])
        opt = SGD(
            [{"params": [p1], "lr": 0.01}, {"params": [p2], "lr": 0.1}],
            lr=0.001,
        )
        assert len(opt.param_groups) == 2
        assert opt.param_groups[0]["lr"] == 0.01
        assert opt.param_groups[1]["lr"] == 0.1

    def test_duplicate_params_raises(self):
        p = MockParameter([1.0])
        with pytest.raises(ValueError, match="more than one parameter group"):
            SGD([{"params": [p]}, {"params": [p]}], lr=0.1)

    def test_zero_grad(self):
        p = MockParameter([1.0, 2.0])
        p.grad = MockTensor([0.5, 0.5])
        opt = SGD([p], lr=0.1)
        opt.zero_grad()
        assert p.grad is None

    def test_base_step_raises(self):
        p = MockParameter([1.0])
        opt = Optimizer([p], defaults={})
        with pytest.raises(NotImplementedError):
            opt.step()


# ===========================================================================
# SGD tests
# ===========================================================================
class TestSGD:
    def test_basic_sgd_step(self):
        """param = param - lr * grad"""
        p = MockParameter([4.0, 6.0])
        p.grad = MockTensor([2.0, 3.0])
        opt = SGD([p], lr=0.1)
        opt.step()
        assert abs(p.data[0] - 3.8) < 1e-7  # 4.0 - 0.1*2.0
        assert abs(p.data[1] - 5.7) < 1e-7  # 6.0 - 0.1*3.0

    def test_sgd_skips_no_grad(self):
        """Parameters without grad should be left unchanged."""
        p = MockParameter([4.0])
        p.grad = None
        opt = SGD([p], lr=0.1)
        opt.step()
        assert p.data[0] == 4.0

    def test_sgd_momentum(self):
        """Test SGD with momentum over two steps."""
        p = MockParameter([1.0])
        opt = SGD([p], lr=0.1, momentum=0.9)

        # Step 1: grad=1.0, buf=1.0, param=1.0-0.1*1.0=0.9
        p.grad = MockTensor([1.0])
        opt.step()
        assert abs(p.data[0] - 0.9) < 1e-7

        # Step 2: grad=1.0, buf=0.9*1.0+1.0=1.9, param=0.9-0.1*1.9=0.71
        p.grad = MockTensor([1.0])
        opt.step()
        assert abs(p.data[0] - 0.71) < 1e-7

    def test_sgd_weight_decay(self):
        """Test SGD with weight decay (L2 regularization)."""
        p = MockParameter([2.0])
        p.grad = MockTensor([1.0])
        opt = SGD([p], lr=0.1, weight_decay=0.01)
        opt.step()
        # grad_with_decay = 1.0 + 0.01 * 2.0 = 1.02
        # param = 2.0 - 0.1 * 1.02 = 1.898
        assert abs(p.data[0] - 1.898) < 1e-7

    def test_sgd_invalid_lr(self):
        p = MockParameter([1.0])
        with pytest.raises(ValueError, match="Invalid learning rate"):
            SGD([p], lr=-0.1)

    def test_sgd_invalid_momentum(self):
        p = MockParameter([1.0])
        with pytest.raises(ValueError, match="Invalid momentum"):
            SGD([p], lr=0.1, momentum=-1.0)

    def test_sgd_nesterov_requires_momentum(self):
        p = MockParameter([1.0])
        with pytest.raises(ValueError, match="Nesterov momentum requires"):
            SGD([p], lr=0.1, nesterov=True)

    def test_sgd_nesterov(self):
        """Test Nesterov momentum update."""
        p = MockParameter([1.0])
        opt = SGD([p], lr=0.1, momentum=0.9, nesterov=True)

        p.grad = MockTensor([1.0])
        opt.step()
        # First step: buf=1.0, nesterov_grad = 1.0 + 0.9*1.0 = 1.9
        # param = 1.0 - 0.1 * 1.9 = 0.81
        assert abs(p.data[0] - 0.81) < 1e-7

    def test_sgd_multiple_steps_converge(self):
        """Simple convergence test: minimize f(x) = x^2, grad = 2x."""
        p = MockParameter([5.0])
        opt = SGD([p], lr=0.1)

        for _ in range(50):
            p.grad = MockTensor([2.0 * p.data[0]])
            opt.step()

        assert abs(p.data[0]) < 0.01  # Should converge near 0


# ===========================================================================
# Adam tests
# ===========================================================================
class TestAdam:
    def test_basic_adam_step(self):
        """Verify Adam updates parameter in correct direction."""
        p = MockParameter([5.0])
        p.grad = MockTensor([2.0])
        opt = Adam([p], lr=0.1)
        opt.step()
        # After one step, param should decrease (grad is positive)
        assert p.data[0] < 5.0

    def test_adam_skips_no_grad(self):
        p = MockParameter([5.0])
        p.grad = None
        opt = Adam([p], lr=0.1)
        opt.step()
        assert p.data[0] == 5.0

    def test_adam_manual_first_step(self):
        """Manually verify Adam's first step computation."""
        p = MockParameter([0.0])
        p.grad = MockTensor([1.0])
        lr = 0.001
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        opt = Adam([p], lr=lr, betas=(beta1, beta2), eps=eps)
        opt.step()

        # Manual computation for step 1:
        m = (1 - beta1) * 1.0  # 0.1
        v = (1 - beta2) * 1.0  # 0.001
        m_hat = m / (1 - beta1)  # 0.1 / 0.1 = 1.0
        v_hat = v / (1 - beta2)  # 0.001 / 0.001 = 1.0
        expected = 0.0 - lr * m_hat / (math.sqrt(v_hat) + eps)

        assert abs(p.data[0] - expected) < 1e-7

    def test_adam_weight_decay(self):
        """Verify weight decay adds L2 penalty to gradient."""
        p = MockParameter([2.0])
        p.grad = MockTensor([1.0])
        opt = Adam([p], lr=0.001, weight_decay=0.1)
        opt.step()
        # With weight decay, effective grad = 1.0 + 0.1*2.0 = 1.2
        # Should move more than without weight decay
        assert p.data[0] < 2.0

    def test_adam_convergence(self):
        """Test Adam converges on x^2 minimization."""
        p = MockParameter([5.0])
        opt = Adam([p], lr=0.1)

        for _ in range(200):
            p.grad = MockTensor([2.0 * p.data[0]])
            opt.step()

        assert abs(p.data[0]) < 0.1

    def test_adam_invalid_lr(self):
        p = MockParameter([1.0])
        with pytest.raises(ValueError, match="Invalid learning rate"):
            Adam([p], lr=-0.1)

    def test_adam_invalid_beta(self):
        p = MockParameter([1.0])
        with pytest.raises(ValueError, match="Invalid beta"):
            Adam([p], lr=0.1, betas=(1.0, 0.999))

    def test_adam_invalid_eps(self):
        p = MockParameter([1.0])
        with pytest.raises(ValueError, match="Invalid epsilon"):
            Adam([p], lr=0.1, eps=-1.0)

    def test_adam_state_initialized(self):
        """Verify Adam state is created on first step."""
        p = MockParameter([1.0])
        p.grad = MockTensor([1.0])
        opt = Adam([p], lr=0.001)
        assert len(opt.state) == 0
        opt.step()
        assert len(opt.state) == 1
        state = opt.state[id(p)]
        assert "step" in state
        assert "exp_avg" in state
        assert "exp_avg_sq" in state
        assert state["step"] == 1

    def test_adam_multidim(self):
        """Test Adam with multi-element tensors."""
        p = MockParameter([3.0, -2.0, 0.5])
        opt = Adam([p], lr=0.05)

        for _ in range(300):
            p.grad = MockTensor([2.0 * v for v in p.data.values])
            opt.step()

        for v in p.data.values:
            assert abs(v) < 0.5


# ===========================================================================
# State dict tests
# ===========================================================================
class TestStateDict:
    def test_sgd_state_dict_roundtrip(self):
        p = MockParameter([1.0])
        opt = SGD([p], lr=0.1, momentum=0.9)
        p.grad = MockTensor([1.0])
        opt.step()

        sd = opt.state_dict()
        assert "state" in sd
        assert "param_groups" in sd
        assert len(sd["param_groups"]) == 1
        assert sd["param_groups"][0]["lr"] == 0.1
        assert sd["param_groups"][0]["momentum"] == 0.9

    def test_adam_state_dict_roundtrip(self):
        p = MockParameter([1.0])
        opt = Adam([p], lr=0.01)
        p.grad = MockTensor([1.0])
        opt.step()
        opt.step()

        sd = opt.state_dict()
        assert len(sd["state"]) == 1

    def test_load_state_dict_restores_lr(self):
        p = MockParameter([1.0])
        opt = SGD([p], lr=0.1)
        sd = {"state": {}, "param_groups": [{"lr": 0.5, "momentum": 0.0,
              "weight_decay": 0.0, "dampening": 0.0, "nesterov": False,
              "params": [0]}]}
        opt.load_state_dict(sd)
        assert opt.param_groups[0]["lr"] == 0.5


# ===========================================================================
# Integration-style test
# ===========================================================================
class TestIntegration:
    def test_sgd_two_params(self):
        """Optimize two separate parameters simultaneously."""
        w = MockParameter([3.0])
        b = MockParameter([1.0])
        opt = SGD([w, b], lr=0.1)

        for _ in range(50):
            # Minimize (w-1)^2 + (b-0.5)^2
            w.grad = MockTensor([2.0 * (w.data[0] - 1.0)])
            b.grad = MockTensor([2.0 * (b.data[0] - 0.5)])
            opt.step()

        assert abs(w.data[0] - 1.0) < 0.01
        assert abs(b.data[0] - 0.5) < 0.01

    def test_adam_two_params(self):
        """Optimize two separate parameters with Adam."""
        w = MockParameter([3.0])
        b = MockParameter([1.0])
        opt = Adam([w, b], lr=0.1)

        for _ in range(200):
            w.grad = MockTensor([2.0 * (w.data[0] - 1.0)])
            b.grad = MockTensor([2.0 * (b.data[0] - 0.5)])
            opt.step()

        assert abs(w.data[0] - 1.0) < 0.1
        assert abs(b.data[0] - 0.5) < 0.1

    def test_param_groups_different_lr(self):
        """Different learning rates for different parameter groups."""
        slow = MockParameter([5.0])
        fast = MockParameter([5.0])
        opt = SGD(
            [{"params": [slow], "lr": 0.01}, {"params": [fast], "lr": 0.5}],
            lr=0.1,
        )

        for _ in range(10):
            slow.grad = MockTensor([2.0 * slow.data[0]])
            fast.grad = MockTensor([2.0 * fast.data[0]])
            opt.step()

        # Fast should converge much quicker than slow
        assert abs(fast.data[0]) < abs(slow.data[0])
