"""Tests for CakeLamp neural network modules."""

import pytest

from cakelamp import Tensor, F
from cakelamp import nn
from cakelamp.optim import SGD, Adam


class TestLinear:
    def test_forward_shape(self):
        layer = nn.Linear(3, 5)
        x = Tensor([[1.0, 2.0, 3.0]])
        y = layer(x)
        assert y.shape == (1, 5)

    def test_forward_batch(self):
        layer = nn.Linear(4, 2)
        x = Tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
        y = layer(x)
        assert y.shape == (2, 2)

    def test_no_bias(self):
        layer = nn.Linear(3, 2, bias=False)
        assert layer.bias is None
        x = Tensor([[1.0, 2.0, 3.0]])
        y = layer(x)
        assert y.shape == (1, 2)

    def test_backward(self):
        layer = nn.Linear(2, 1)
        x = Tensor([[1.0, 2.0]], requires_grad=True)
        y = layer(x).sum()
        y.backward()
        assert x.grad is not None
        assert layer.weight.grad is not None
        assert layer.bias.grad is not None

    def test_parameters(self):
        layer = nn.Linear(3, 2)
        params = list(layer.parameters())
        assert len(params) == 2  # weight + bias
        assert params[0].shape == (2, 3)
        assert params[1].shape == (2,)


class TestActivationModules:
    def test_relu_module(self):
        relu = nn.ReLU()
        x = Tensor([-1.0, 0.0, 1.0])
        y = relu(x)
        assert y.tolist() == [0.0, 0.0, 1.0]

    def test_sigmoid_module(self):
        sig = nn.Sigmoid()
        x = Tensor([0.0])
        y = sig(x)
        assert abs(y.item() - 0.5) < 1e-6


class TestLoss:
    def test_cross_entropy(self):
        loss_fn = nn.CrossEntropyLoss()
        logits = Tensor([[2.0, 1.0, 0.1], [0.1, 2.0, 0.3]], requires_grad=True)
        targets = Tensor([0.0, 1.0])
        loss = loss_fn(logits, targets)
        assert loss.item() < 1.0
        loss.backward()
        assert logits.grad is not None

    def test_mse_loss(self):
        loss_fn = nn.MSELoss()
        pred = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        target = Tensor([1.0, 2.0, 3.0])
        loss = loss_fn(pred, target)
        assert abs(loss.item()) < 1e-6


class TestModule:
    def test_nested_modules(self):
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(2, 4)
                self.relu = nn.ReLU()
                self.fc2 = nn.Linear(4, 1)

            def forward(self, x):
                x = self.fc1(x)
                x = self.relu(x)
                x = self.fc2(x)
                return x

        model = MLP()
        params = list(model.parameters())
        # fc1: weight(4,2) + bias(4), fc2: weight(1,4) + bias(1)
        assert len(params) == 4

        x = Tensor([[1.0, 2.0]])
        y = model(x)
        assert y.shape == (1, 1)

    def test_zero_grad(self):
        layer = nn.Linear(2, 1)
        x = Tensor([[1.0, 2.0]])
        y = layer(x).sum()
        y.backward()
        assert layer.weight.grad is not None
        layer.zero_grad()
        assert layer.weight.grad is None


class TestSGD:
    def test_sgd_step(self):
        layer = nn.Linear(2, 1)
        optimizer = SGD(layer.parameters(), lr=0.1)

        # Save initial weights
        initial_w = layer.weight.tolist().copy()

        x = Tensor([[1.0, 2.0]])
        y = layer(x).sum()
        y.backward()
        optimizer.step()

        # Weights should have changed
        new_w = layer.weight.tolist()
        assert new_w != initial_w

    def test_sgd_zero_grad(self):
        layer = nn.Linear(2, 1)
        optimizer = SGD(layer.parameters(), lr=0.1)

        x = Tensor([[1.0, 2.0]])
        y = layer(x).sum()
        y.backward()
        optimizer.zero_grad()
        assert layer.weight.grad is None


class TestAdam:
    def test_adam_step(self):
        layer = nn.Linear(2, 1)
        optimizer = Adam(layer.parameters(), lr=0.01)

        initial_w = layer.weight.tolist().copy()

        x = Tensor([[1.0, 2.0]])
        y = layer(x).sum()
        y.backward()
        optimizer.step()

        new_w = layer.weight.tolist()
        assert new_w != initial_w


class TestTrainingLoop:
    def test_simple_training(self):
        """Test that a simple model can learn a pattern."""
        # Learn: y = 2*x1 + 3*x2
        layer = nn.Linear(2, 1, bias=False)
        optimizer = SGD(layer.parameters(), lr=0.01)

        for _ in range(100):
            # Simple data: x = [1, 1], target = 5.0
            x = Tensor([[1.0, 1.0]])
            target = Tensor([5.0])
            y = layer(x).reshape(1)
            loss = ((y - target) * (y - target)).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # After training, should be close to target
        x = Tensor([[1.0, 1.0]])
        y = layer(x).reshape(1)
        assert abs(y.item() - 5.0) < 1.0  # Rough convergence
