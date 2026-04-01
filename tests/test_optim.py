"""Tests for CakeLamp optimizers.

Tests use the actual Rust-backed Tensor and autograd system.
"""

from __future__ import annotations

import math

import pytest

from cakelamp import Tensor
from cakelamp.optim import Optimizer, SGD, Adam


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
        p1 = Tensor.randn([3], requires_grad=True)
        p2 = Tensor.randn([3], requires_grad=True)
        opt = SGD([p1, p2], lr=0.1)
        assert len(opt.param_groups) == 1
        assert len(opt.param_groups[0]["params"]) == 2

    def test_multiple_param_groups(self):
        p1 = Tensor.randn([3], requires_grad=True)
        p2 = Tensor.randn([3], requires_grad=True)
        opt = SGD(
            [{"params": [p1], "lr": 0.01}, {"params": [p2], "lr": 0.1}],
            lr=0.001,
        )
        assert len(opt.param_groups) == 2
        assert opt.param_groups[0]["lr"] == 0.01
        assert opt.param_groups[1]["lr"] == 0.1

    def test_duplicate_params_raises(self):
        p = Tensor.randn([3], requires_grad=True)
        with pytest.raises(ValueError, match="more than one parameter group"):
            SGD([{"params": [p]}, {"params": [p]}], lr=0.1)

    def test_zero_grad(self):
        p = Tensor.from_data([1.0, 2.0], [2], requires_grad=True)
        # Create a simple computation to get gradients
        loss = (p * p).sum()
        loss.backward()
        assert p.grad is not None

        opt = SGD([p], lr=0.1)
        opt.zero_grad()
        assert p.grad is None

    def test_base_step_raises(self):
        p = Tensor.randn([3], requires_grad=True)
        opt = Optimizer([p], defaults={})
        with pytest.raises(NotImplementedError):
            opt.step()


# ===========================================================================
# SGD tests
# ===========================================================================
class TestSGD:
    def test_basic_sgd_step(self):
        """param = param - lr * grad"""
        p = Tensor.from_data([4.0, 6.0], [2], requires_grad=True)
        loss = p.sum()
        loss.backward()
        # grad = [1.0, 1.0]

        opt = SGD([p], lr=0.1)
        opt.step()

        result = p.data.tolist()
        assert abs(result[0] - 3.9) < 1e-5  # 4.0 - 0.1*1.0
        assert abs(result[1] - 5.9) < 1e-5  # 6.0 - 0.1*1.0

    def test_sgd_skips_no_grad(self):
        """Parameters without grad should be left unchanged."""
        p = Tensor.from_data([4.0], [1], requires_grad=True)
        # Don't compute any gradient
        opt = SGD([p], lr=0.1)
        opt.step()
        assert p.data.tolist() == [4.0]

    def test_sgd_invalid_lr(self):
        p = Tensor.randn([3], requires_grad=True)
        with pytest.raises(ValueError, match="Invalid learning rate"):
            SGD([p], lr=-0.1)

    def test_sgd_invalid_momentum(self):
        p = Tensor.randn([3], requires_grad=True)
        with pytest.raises(ValueError, match="Invalid momentum"):
            SGD([p], lr=0.1, momentum=-1.0)

    def test_sgd_nesterov_requires_momentum(self):
        p = Tensor.randn([3], requires_grad=True)
        with pytest.raises(ValueError, match="Nesterov momentum requires"):
            SGD([p], lr=0.1, nesterov=True)

    def test_sgd_converges(self):
        """Minimize f(x) = sum(x^2), grad = 2x."""
        p = Tensor.from_data([5.0, -3.0], [2], requires_grad=True)
        opt = SGD([p], lr=0.1)

        for _ in range(50):
            opt.zero_grad()
            loss = (p * p).sum()
            loss.backward()
            opt.step()

        vals = p.data.tolist()
        assert abs(vals[0]) < 0.05
        assert abs(vals[1]) < 0.05

    def test_sgd_momentum(self):
        """SGD with momentum should converge."""
        p = Tensor.from_data([5.0], [1], requires_grad=True)
        opt = SGD([p], lr=0.01, momentum=0.9)

        for _ in range(100):
            opt.zero_grad()
            loss = (p * p).sum()
            loss.backward()
            opt.step()

        assert abs(p.data.tolist()[0]) < 0.1

    def test_sgd_weight_decay(self):
        """SGD with weight decay should still converge."""
        p = Tensor.from_data([3.0], [1], requires_grad=True)
        opt = SGD([p], lr=0.1, weight_decay=0.01)

        for _ in range(50):
            opt.zero_grad()
            loss = (p * p).sum()
            loss.backward()
            opt.step()

        assert abs(p.data.tolist()[0]) < 0.1


# ===========================================================================
# Adam tests
# ===========================================================================
class TestAdam:
    def test_basic_adam_step(self):
        """Verify Adam updates parameter in correct direction."""
        p = Tensor.from_data([5.0], [1], requires_grad=True)
        opt = Adam([p], lr=0.1)

        loss = (p * p).sum()
        loss.backward()
        opt.step()

        # After one step, param should decrease (grad is positive at x=5)
        assert p.data.tolist()[0] < 5.0

    def test_adam_skips_no_grad(self):
        p = Tensor.from_data([5.0], [1], requires_grad=True)
        opt = Adam([p], lr=0.1)
        opt.step()
        assert p.data.tolist() == [5.0]

    def test_adam_convergence(self):
        """Test Adam converges on x^2 minimization."""
        p = Tensor.from_data([5.0, -3.0], [2], requires_grad=True)
        opt = Adam([p], lr=0.1)

        for _ in range(200):
            opt.zero_grad()
            loss = (p * p).sum()
            loss.backward()
            opt.step()

        vals = p.data.tolist()
        for v in vals:
            assert abs(v) < 0.2

    def test_adam_invalid_lr(self):
        p = Tensor.randn([3], requires_grad=True)
        with pytest.raises(ValueError, match="Invalid learning rate"):
            Adam([p], lr=-0.1)

    def test_adam_invalid_beta(self):
        p = Tensor.randn([3], requires_grad=True)
        with pytest.raises(ValueError, match="Invalid beta"):
            Adam([p], lr=0.1, betas=(1.0, 0.999))

    def test_adam_invalid_eps(self):
        p = Tensor.randn([3], requires_grad=True)
        with pytest.raises(ValueError, match="Invalid epsilon"):
            Adam([p], lr=0.1, eps=-1.0)

    def test_adam_state_initialized(self):
        """Verify Adam state is created on first step."""
        p = Tensor.from_data([1.0], [1], requires_grad=True)
        opt = Adam([p], lr=0.001)

        loss = p.sum()
        loss.backward()
        assert len(opt.state) == 0

        opt.step()
        assert len(opt.state) == 1
        state = opt.state[id(p)]
        assert "step" in state
        assert "exp_avg" in state
        assert "exp_avg_sq" in state
        assert state["step"] == 1

    def test_adam_weight_decay(self):
        """Adam with weight decay should converge."""
        p = Tensor.from_data([3.0], [1], requires_grad=True)
        opt = Adam([p], lr=0.1, weight_decay=0.01)

        for _ in range(200):
            opt.zero_grad()
            loss = (p * p).sum()
            loss.backward()
            opt.step()

        assert abs(p.data.tolist()[0]) < 0.2


# ===========================================================================
# State dict tests
# ===========================================================================
class TestStateDict:
    def test_sgd_state_dict(self):
        p = Tensor.from_data([1.0], [1], requires_grad=True)
        opt = SGD([p], lr=0.1, momentum=0.9)

        loss = p.sum()
        loss.backward()
        opt.step()

        sd = opt.state_dict()
        assert "state" in sd
        assert "param_groups" in sd
        assert len(sd["param_groups"]) == 1
        assert sd["param_groups"][0]["lr"] == 0.1
        assert sd["param_groups"][0]["momentum"] == 0.9

    def test_load_state_dict_restores_lr(self):
        p = Tensor.from_data([1.0], [1], requires_grad=True)
        opt = SGD([p], lr=0.1)
        sd = {
            "state": {},
            "param_groups": [
                {
                    "lr": 0.5,
                    "momentum": 0.0,
                    "weight_decay": 0.0,
                    "dampening": 0.0,
                    "nesterov": False,
                    "params": [0],
                }
            ],
        }
        opt.load_state_dict(sd)
        assert opt.param_groups[0]["lr"] == 0.5


# ===========================================================================
# Integration tests
# ===========================================================================
class TestIntegration:
    def test_sgd_two_params(self):
        """Optimize two separate parameters simultaneously."""
        w = Tensor.from_data([3.0], [1], requires_grad=True)
        b = Tensor.from_data([2.0], [1], requires_grad=True)
        opt = SGD([w, b], lr=0.1)

        target_w, target_b = 1.0, 0.5
        for _ in range(100):
            opt.zero_grad()
            # Minimize (w - target_w)^2 + (b - target_b)^2
            w_target = Tensor.from_data([target_w], [1])
            b_target = Tensor.from_data([target_b], [1])
            loss = ((w - w_target) * (w - w_target) + (b - b_target) * (b - b_target)).sum()
            loss.backward()
            opt.step()

        assert abs(w.data.tolist()[0] - target_w) < 0.1
        assert abs(b.data.tolist()[0] - target_b) < 0.1

    def test_adam_two_params(self):
        """Optimize two parameters with Adam."""
        w = Tensor.from_data([3.0], [1], requires_grad=True)
        b = Tensor.from_data([2.0], [1], requires_grad=True)
        opt = Adam([w, b], lr=0.1)

        target_w, target_b = 1.0, 0.5
        for _ in range(200):
            opt.zero_grad()
            w_target = Tensor.from_data([target_w], [1])
            b_target = Tensor.from_data([target_b], [1])
            loss = ((w - w_target) * (w - w_target) + (b - b_target) * (b - b_target)).sum()
            loss.backward()
            opt.step()

        assert abs(w.data.tolist()[0] - target_w) < 0.2
        assert abs(b.data.tolist()[0] - target_b) < 0.2

    def test_param_groups_different_lr(self):
        """Different learning rates for different parameter groups."""
        slow = Tensor.from_data([5.0], [1], requires_grad=True)
        fast = Tensor.from_data([5.0], [1], requires_grad=True)
        opt = SGD(
            [{"params": [slow], "lr": 0.01}, {"params": [fast], "lr": 0.5}],
            lr=0.1,
        )

        for _ in range(20):
            opt.zero_grad()
            loss = (slow * slow).sum() + (fast * fast).sum()
            loss.backward()
            opt.step()

        # Fast should converge much quicker than slow
        assert abs(fast.data.tolist()[0]) < abs(slow.data.tolist()[0])

    def test_mlp_backward_with_sgd(self):
        """Test SGD on a simple MLP-like computation."""
        # Simple: y = relu(x @ W) . sum()
        W = Tensor.from_data(
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            [2, 3],
            requires_grad=True,
        )
        opt = SGD([W], lr=0.01)

        for _ in range(10):
            opt.zero_grad()
            x = Tensor.from_data([1.0, 2.0], [1, 2])
            h = (x @ W).relu()
            loss = h.sum()
            loss.backward()
            opt.step()

        # Just verify it ran without errors and W changed
        w_vals = W.data.tolist()
        assert w_vals != [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
