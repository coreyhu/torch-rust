"""Tests for cakelamp.nn module."""

import cakelamp
from cakelamp import Tensor, nn, F


class TestParameter:
    def test_parameter_requires_grad(self):
        t = Tensor.rand([3, 2])
        p = nn.Parameter(t)
        assert p.requires_grad is True

    def test_parameter_shape(self):
        t = Tensor.rand([4, 3])
        p = nn.Parameter(t)
        assert list(p.shape) == [4, 3]


class TestLinear:
    def test_creation(self):
        linear = nn.Linear(3, 2)
        assert list(linear.weight.shape) == [2, 3]
        assert list(linear.bias.shape) == [2]

    def test_no_bias(self):
        linear = nn.Linear(3, 2, bias=False)
        assert linear.bias is None

    def test_forward(self):
        linear = nn.Linear(3, 2)
        x = Tensor.rand([4, 3])
        y = linear(x)
        assert list(y.shape) == [4, 2]

    def test_backward(self):
        linear = nn.Linear(3, 2)
        x = Tensor.rand([4, 3])
        y = linear(x)
        loss = y.sum()
        loss.backward()
        assert linear.weight.grad is not None
        assert linear.bias.grad is not None
        assert list(linear.weight.grad.shape) == [2, 3]
        assert list(linear.bias.grad.shape) == [2]

    def test_parameters(self):
        linear = nn.Linear(3, 2)
        params = list(linear.parameters())
        assert len(params) == 2  # weight + bias


class TestActivations:
    def test_relu(self):
        relu = nn.ReLU()
        x = Tensor([-1.0, 0.0, 1.0, 2.0], [4])
        y = relu(x)
        assert y.tolist() == [0.0, 0.0, 1.0, 2.0]

    def test_sigmoid(self):
        sig = nn.Sigmoid()
        x = Tensor([0.0], [1])
        y = sig(x)
        assert abs(y.item() - 0.5) < 1e-5

    def test_tanh(self):
        tanh = nn.Tanh()
        x = Tensor([0.0], [1])
        y = tanh(x)
        assert abs(y.item()) < 1e-5


class TestSequential:
    def test_forward(self):
        model = nn.Sequential(
            nn.Linear(3, 4),
            nn.ReLU(),
            nn.Linear(4, 2),
        )
        x = Tensor.rand([4, 3])
        y = model(x)
        assert list(y.shape) == [4, 2]

    def test_parameters(self):
        model = nn.Sequential(
            nn.Linear(3, 4),
            nn.Linear(4, 2),
        )
        params = list(model.parameters())
        assert len(params) == 4  # 2 weights + 2 biases

    def test_backward(self):
        model = nn.Sequential(
            nn.Linear(3, 4),
            nn.ReLU(),
            nn.Linear(4, 2),
        )
        x = Tensor.rand([4, 3])
        y = model(x)
        loss = y.sum()
        loss.backward()
        for param in model.parameters():
            assert param.grad is not None


class TestFlatten:
    def test_flatten(self):
        flat = nn.Flatten()
        # Simulate a batch of 2D inputs: (2, 3, 4)
        x = Tensor.rand([2, 3, 4])
        y = flat(x)
        assert list(y.shape) == [2, 12]


class TestFunctional:
    def test_cross_entropy(self):
        logits = Tensor([2.0, 1.0, 0.1, 0.1, 2.0, 1.0], [2, 3], requires_grad=True)
        targets = Tensor([0.0, 1.0], [2])
        loss = F.cross_entropy(logits, targets)
        assert loss.item() > 0
        loss.backward()
        assert logits.grad is not None

    def test_mse_loss(self):
        pred = Tensor([1.0, 2.0, 3.0], [3], requires_grad=True)
        target = Tensor([1.0, 2.0, 3.0], [3])
        loss = F.mse_loss(pred, target)
        assert abs(loss.item()) < 1e-5

    def test_softmax(self):
        x = Tensor([1.0, 2.0, 3.0], [1, 3])
        probs = F.softmax(x, dim=1)
        data = probs.tolist()
        # Softmax should sum to 1
        assert abs(sum(data) - 1.0) < 1e-4
        # Should be in sorted order
        assert data[0] < data[1] < data[2]


class TestLossModules:
    def test_cross_entropy_loss(self):
        criterion = nn.CrossEntropyLoss()
        logits = Tensor([1.0, 2.0, 3.0, 3.0, 2.0, 1.0], [2, 3])
        targets = Tensor([2.0, 0.0], [2])
        loss = criterion(logits, targets)
        assert loss.item() > 0

    def test_mse_loss(self):
        criterion = nn.MSELoss()
        pred = Tensor([1.0, 2.0], [2])
        target = Tensor([1.5, 2.5], [2])
        loss = criterion(pred, target)
        assert abs(loss.item() - 0.25) < 1e-5


class TestTrainingLoop:
    def test_simple_training(self):
        """Test that a simple model can reduce loss over training."""
        model = nn.Sequential(
            nn.Linear(2, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
        )
        from cakelamp.optim import SGD
        optimizer = SGD(model.parameters(), lr=0.01)
        criterion = nn.MSELoss()

        x = Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
        y_true = Tensor([3.0, 7.0], [2, 1])

        losses = []
        for _ in range(30):
            model.zero_grad()
            y_pred = model(x)
            loss = criterion(y_pred, y_true)
            losses.append(loss.item())
            loss.backward()
            optimizer.step()

        # Loss should decrease
        assert losses[-1] < losses[0]
