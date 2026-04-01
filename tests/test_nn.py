"""Tests for cakelamp.nn module.

Uses a pure-Python Tensor stub so nn module tests run without the Rust backend.
This allows nn development to proceed independently.
"""

import sys
import os
import math
import unittest.mock

# Import the pure-Python tensor stub for testing nn modules
# without requiring the Rust backend to be compiled.
from tests.tensor_stub import Tensor

# Mock cakelamp module so nn.Linear can do `from cakelamp import Tensor`
# and get our stub Tensor instead of the Rust-backed one.
import cakelamp

_orig_Tensor = getattr(cakelamp, "Tensor", None)
cakelamp.Tensor = Tensor

from cakelamp.nn.module import Module
from cakelamp.nn.parameter import Parameter
from cakelamp.nn.linear import Linear
from cakelamp.nn.activation import ReLU, Sigmoid, Tanh, Softmax, LogSoftmax
from cakelamp.nn.container import Sequential
from cakelamp.nn.loss import MSELoss, CrossEntropyLoss, NLLLoss
from cakelamp.nn.dropout import Dropout
from cakelamp.nn.flatten import Flatten


# ======================================================================
# Parameter tests
# ======================================================================


class TestParameter:
    def test_create_parameter(self):
        data = Tensor.zeros(3, 4)
        p = Parameter(data)
        assert p.data.requires_grad is True
        assert p.shape == (3, 4)

    def test_parameter_no_grad(self):
        data = Tensor.zeros(2, 2)
        p = Parameter(data, requires_grad=False)
        assert p.data.requires_grad is False

    def test_zero_grad(self):
        data = Tensor.zeros(3)
        p = Parameter(data)
        p.grad = Tensor.ones(3)
        p.zero_grad()
        assert p.grad is None

    def test_repr(self):
        data = Tensor.zeros(3, 4)
        p = Parameter(data)
        r = repr(p)
        assert "Parameter" in r
        assert "(3, 4)" in r


# ======================================================================
# Module tests
# ======================================================================


class TestModule:
    def test_base_module_forward_raises(self):
        m = Module()
        try:
            m(Tensor.zeros(2))
            assert False, "Should have raised NotImplementedError"
        except NotImplementedError:
            pass

    def test_custom_module(self):
        class MyModule(Module):
            def __init__(self):
                super().__init__()
                self.weight = Parameter(Tensor.ones(3))

            def forward(self, x):
                return x + self.weight.data

        m = MyModule()
        params = list(m.parameters())
        assert len(params) == 1
        assert params[0].shape == (3,)

    def test_nested_modules(self):
        class Inner(Module):
            def __init__(self):
                super().__init__()
                self.w = Parameter(Tensor.zeros(2))

            def forward(self, x):
                return x

        class Outer(Module):
            def __init__(self):
                super().__init__()
                self.inner1 = Inner()
                self.inner2 = Inner()

            def forward(self, x):
                return self.inner2(self.inner1(x))

        m = Outer()
        params = list(m.parameters())
        assert len(params) == 2

    def test_named_parameters(self):
        class Net(Module):
            def __init__(self):
                super().__init__()
                self.w = Parameter(Tensor.zeros(2))
                self.b = Parameter(Tensor.zeros(1))

            def forward(self, x):
                return x

        n = Net()
        names = dict(n.named_parameters())
        assert "w" in names
        assert "b" in names

    def test_children(self):
        m = Sequential(ReLU(), Sigmoid())
        children = list(m.children())
        assert len(children) == 2

    def test_modules_recursive(self):
        m = Sequential(Sequential(ReLU()), Sigmoid())
        all_modules = list(m.modules())
        # Sequential -> Sequential -> ReLU, Sigmoid
        assert len(all_modules) == 4

    def test_train_eval_mode(self):
        m = Sequential(ReLU(), Sigmoid())
        assert m.training is True
        m.eval()
        assert m.training is False
        for child in m.children():
            assert child.training is False
        m.train()
        assert m.training is True

    def test_zero_grad(self):
        class Net(Module):
            def __init__(self):
                super().__init__()
                self.w = Parameter(Tensor.zeros(3))

            def forward(self, x):
                return x

        n = Net()
        n.w.grad = Tensor.ones(3)
        n.zero_grad()
        assert n.w.grad is None

    def test_repr(self):
        m = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
        r = repr(m)
        assert "Sequential" in r
        assert "Linear" in r
        assert "ReLU" in r


# ======================================================================
# Linear tests
# ======================================================================


class TestLinear:
    def test_shape(self):
        layer = Linear(10, 5)
        x = Tensor.zeros(3, 10)
        out = layer(x)
        assert out.shape == (3, 5)

    def test_no_bias(self):
        layer = Linear(4, 2, bias=False)
        assert layer.bias is None
        params = list(layer.parameters())
        assert len(params) == 1  # only weight

    def test_with_bias(self):
        layer = Linear(4, 2, bias=True)
        assert layer.bias is not None
        params = list(layer.parameters())
        assert len(params) == 2  # weight + bias

    def test_weight_shape(self):
        layer = Linear(10, 5)
        assert layer.weight.shape == (5, 10)

    def test_bias_shape(self):
        layer = Linear(10, 5)
        assert layer.bias.shape == (5,)

    def test_repr(self):
        layer = Linear(10, 5)
        r = repr(layer)
        assert "in_features=10" in r
        assert "out_features=5" in r


# ======================================================================
# Activation tests
# ======================================================================


class TestActivations:
    def test_relu(self):
        x = Tensor([-1.0, 0.0, 1.0, -0.5, 2.0], shape=(5,))
        out = ReLU()(x)
        expected = [0.0, 0.0, 1.0, 0.0, 2.0]
        for a, b in zip(out._data, expected):
            assert abs(a - b) < 1e-6

    def test_sigmoid(self):
        x = Tensor([0.0], shape=(1,))
        out = Sigmoid()(x)
        assert abs(out._data[0] - 0.5) < 1e-6

    def test_tanh(self):
        x = Tensor([0.0], shape=(1,))
        out = Tanh()(x)
        assert abs(out._data[0] - 0.0) < 1e-6

    def test_softmax(self):
        x = Tensor([1.0, 2.0, 3.0], shape=(3,))
        out = Softmax(dim=0)(x)
        # Should sum to 1
        assert abs(sum(out._data) - 1.0) < 1e-6
        # Values should be ordered
        assert out._data[0] < out._data[1] < out._data[2]

    def test_softmax_2d(self):
        x = Tensor([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
        out = Softmax(dim=-1)(x)
        # Each row should sum to 1
        assert abs(out._data[0] + out._data[1] - 1.0) < 1e-6
        assert abs(out._data[2] + out._data[3] - 1.0) < 1e-6

    def test_log_softmax(self):
        x = Tensor([1.0, 2.0, 3.0], shape=(3,))
        out = LogSoftmax(dim=0)(x)
        # log_softmax values should be negative
        for v in out._data:
            assert v < 0
        # exp(log_softmax) should sum to ~1
        exp_sum = sum(math.exp(v) for v in out._data)
        assert abs(exp_sum - 1.0) < 1e-6


# ======================================================================
# Sequential tests
# ======================================================================


class TestSequential:
    def test_basic(self):
        model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
        x = Tensor.zeros(2, 4)
        out = model(x)
        assert out.shape == (2, 2)

    def test_len(self):
        model = Sequential(ReLU(), Sigmoid(), Tanh())
        assert len(model) == 3

    def test_getitem(self):
        r = ReLU()
        s = Sigmoid()
        model = Sequential(r, s)
        assert model[0] is r
        assert model[1] is s

    def test_getitem_negative(self):
        r = ReLU()
        s = Sigmoid()
        model = Sequential(r, s)
        assert model[-1] is s

    def test_iter(self):
        layers = [ReLU(), Sigmoid(), Tanh()]
        model = Sequential(*layers)
        for orig, from_model in zip(layers, model):
            assert orig is from_model

    def test_parameters_collected(self):
        model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
        params = list(model.parameters())
        # Linear(4,3): weight + bias = 2, Linear(3,2): weight + bias = 2
        assert len(params) == 4

    def test_ordered_dict(self):
        from collections import OrderedDict

        model = Sequential(
            OrderedDict([("fc1", Linear(4, 3)), ("relu", ReLU()), ("fc2", Linear(3, 2))])
        )
        assert len(model) == 3
        x = Tensor.zeros(2, 4)
        out = model(x)
        assert out.shape == (2, 2)


# ======================================================================
# Loss function tests
# ======================================================================


class TestMSELoss:
    def test_basic(self):
        pred = Tensor([1.0, 2.0, 3.0], shape=(3,))
        target = Tensor([1.0, 2.0, 3.0], shape=(3,))
        loss = MSELoss()(pred, target)
        assert abs(loss.item()) < 1e-6

    def test_nonzero_loss(self):
        pred = Tensor([1.0, 2.0, 3.0], shape=(3,))
        target = Tensor([0.0, 0.0, 0.0], shape=(3,))
        loss = MSELoss()(pred, target)
        # (1+4+9)/3 = 14/3 ≈ 4.667
        assert abs(loss.item() - 14.0 / 3.0) < 1e-6

    def test_reduction_sum(self):
        pred = Tensor([1.0, 2.0], shape=(2,))
        target = Tensor([0.0, 0.0], shape=(2,))
        loss = MSELoss(reduction="sum")(pred, target)
        assert abs(loss.item() - 5.0) < 1e-6

    def test_reduction_none(self):
        pred = Tensor([1.0, 2.0], shape=(2,))
        target = Tensor([0.0, 0.0], shape=(2,))
        loss = MSELoss(reduction="none")(pred, target)
        assert loss.shape == (2,)
        assert abs(loss._data[0] - 1.0) < 1e-6
        assert abs(loss._data[1] - 4.0) < 1e-6

    def test_invalid_reduction(self):
        try:
            MSELoss(reduction="invalid")
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


class TestCrossEntropyLoss:
    def test_basic(self):
        # logits for 2 samples, 3 classes
        logits = Tensor([2.0, 1.0, 0.1, 0.1, 1.0, 2.0], shape=(2, 3))
        targets = Tensor([0.0, 2.0], shape=(2,))
        loss = CrossEntropyLoss()(logits, targets)
        assert loss.item() > 0  # loss should be positive

    def test_perfect_prediction(self):
        # Large logit for correct class should give low loss
        logits = Tensor([100.0, 0.0, 0.0, 0.0, 100.0, 0.0], shape=(2, 3))
        targets = Tensor([0.0, 1.0], shape=(2,))
        loss = CrossEntropyLoss()(logits, targets)
        assert loss.item() < 0.01

    def test_reduction_sum(self):
        logits = Tensor([2.0, 1.0, 0.1, 0.1, 1.0, 2.0], shape=(2, 3))
        targets = Tensor([0.0, 2.0], shape=(2,))
        loss_mean = CrossEntropyLoss(reduction="mean")(logits, targets)
        loss_sum = CrossEntropyLoss(reduction="sum")(logits, targets)
        # sum should be 2x mean for 2 samples
        assert abs(loss_sum.item() - loss_mean.item() * 2) < 1e-5


class TestNLLLoss:
    def test_basic(self):
        # log_probs for 2 samples, 3 classes
        log_probs = Tensor(
            [math.log(0.7), math.log(0.2), math.log(0.1),
             math.log(0.1), math.log(0.2), math.log(0.7)],
            shape=(2, 3),
        )
        targets = Tensor([0.0, 2.0], shape=(2,))
        loss = NLLLoss()(log_probs, targets)
        # -log(0.7) ≈ 0.357
        expected = -math.log(0.7)
        assert abs(loss.item() - expected) < 1e-5


# ======================================================================
# Dropout tests
# ======================================================================


class TestDropout:
    def test_eval_mode_passthrough(self):
        d = Dropout(p=0.5)
        d.eval()
        x = Tensor.ones(100)
        out = d(x)
        assert all(abs(v - 1.0) < 1e-6 for v in out._data)

    def test_train_mode(self):
        d = Dropout(p=0.5)
        d.train()
        x = Tensor.ones(1000)
        out = d(x)
        # Some values should be zero, some should be scaled
        zeros = sum(1 for v in out._data if abs(v) < 1e-6)
        assert 200 < zeros < 800  # roughly 50% should be zero

    def test_invalid_p(self):
        try:
            Dropout(p=1.5)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


# ======================================================================
# Flatten tests
# ======================================================================


class TestFlatten:
    def test_basic(self):
        x = Tensor.zeros(2, 3, 4)
        f = Flatten()
        out = f(x)
        assert out.shape == (2, 12)

    def test_full_flatten(self):
        x = Tensor.zeros(2, 3, 4)
        f = Flatten(start_dim=0)
        out = f(x)
        assert out.shape == (24,)


# ======================================================================
# Integration test: MLP
# ======================================================================


class TestMLPIntegration:
    def test_mlp_forward(self):
        """Test a simple 2-layer MLP forward pass."""
        model = Sequential(
            Linear(4, 8),
            ReLU(),
            Linear(8, 3),
        )
        x = Tensor.randn(2, 4)
        out = model(x)
        assert out.shape == (2, 3)

    def test_mlp_with_loss(self):
        """Test MLP forward + loss computation."""
        model = Sequential(
            Linear(4, 8),
            ReLU(),
            Linear(8, 3),
        )
        criterion = CrossEntropyLoss()
        x = Tensor.randn(2, 4)
        targets = Tensor([1.0, 0.0], shape=(2,))
        logits = model(x)
        loss = criterion(logits, targets)
        assert loss.numel() == 1
        assert loss.item() > 0

    def test_mnist_like_architecture(self):
        """Test the architecture that will be used for MNIST: 784 -> 128 -> 10."""
        model = Sequential(
            Flatten(),
            Linear(784, 128),
            ReLU(),
            Linear(128, 10),
        )
        # Simulate a batch of 4 flattened 28x28 images
        x = Tensor.randn(4, 1, 784)
        out = model(x)
        assert out.shape == (4, 10)

        # Check parameter count
        params = list(model.parameters())
        # Linear(784, 128): weight(128, 784) + bias(128) = 2
        # Linear(128, 10): weight(10, 128) + bias(10) = 2
        assert len(params) == 4

    def test_parameter_count(self):
        """Verify total parameter count for MNIST MLP."""
        model = Sequential(
            Linear(784, 128),
            ReLU(),
            Linear(128, 10),
        )
        total_params = 0
        for p in model.parameters():
            total_params += p.data.numel()
        # 784*128 + 128 + 128*10 + 10 = 100480 + 128 + 1280 + 10 = 101898
        expected = 784 * 128 + 128 + 128 * 10 + 10
        assert total_params == expected
