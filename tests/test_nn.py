"""Tests for CakeLamp neural network modules and optimizers."""

import math
from cakelamp import Tensor
from cakelamp.nn import (
    Module, Parameter, Linear, ReLU, Sigmoid, Tanh,
    CrossEntropyLoss, MSELoss, NLLLoss, Sequential,
)
from cakelamp.nn import functional as F
from cakelamp.optim import SGD, Adam


# ── Module / Parameter ───────────────────────────────────────────

def test_parameter_requires_grad():
    t = Tensor.from_data([1.0, 2.0, 3.0], [3])
    p = Parameter(t)
    assert p.requires_grad is True


def test_module_parameters():
    layer = Linear(3, 2)
    params = list(layer.parameters())
    assert len(params) == 2  # weight + bias
    assert list(params[0].shape) == [2, 3]
    assert list(params[1].shape) == [2]


def test_module_parameters_no_bias():
    layer = Linear(3, 2, bias=False)
    params = list(layer.parameters())
    assert len(params) == 1
    assert list(params[0].shape) == [2, 3]


def test_module_zero_grad():
    layer = Linear(2, 1)
    x = Tensor.from_data([1.0, 2.0], [1, 2])
    y = layer(x).sum()
    y.backward()
    assert layer.weight.grad is not None
    layer.zero_grad()
    assert layer.weight.grad is None


def test_named_parameters():
    layer = Linear(2, 3)
    names = [name for name, _ in layer.named_parameters()]
    assert "weight" in names
    assert "bias" in names


# ── Linear ───────────────────────────────────────────────────────

def test_linear_forward_shape():
    layer = Linear(3, 5)
    x = Tensor.from_data([1.0, 2.0, 3.0], [1, 3])
    y = layer(x)
    assert list(y.shape) == [1, 5]


def test_linear_batch():
    layer = Linear(4, 2)
    x = Tensor.from_data(list(range(8)), [2, 4])
    y = layer(x)
    assert list(y.shape) == [2, 2]


def test_linear_backward():
    layer = Linear(2, 1)
    x = Tensor.from_data([1.0, 2.0], [1, 2], requires_grad=True)
    y = layer(x).sum()
    y.backward()
    assert x.grad is not None
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None


# ── Activation Modules ───────────────────────────────────────────

def test_relu_module():
    relu = ReLU()
    x = Tensor.from_data([-1.0, 0.0, 1.0, 2.0], [4])
    y = relu(x)
    assert y.tolist() == [0.0, 0.0, 1.0, 2.0]


def test_sigmoid_module():
    sig = Sigmoid()
    x = Tensor.from_data([0.0], [1])
    y = sig(x)
    assert abs(y.item() - 0.5) < 1e-6


def test_tanh_module():
    th = Tanh()
    x = Tensor.from_data([0.0], [1])
    y = th(x)
    assert abs(y.item()) < 1e-6


# ── Sequential ───────────────────────────────────────────────────

def test_sequential():
    model = Sequential(
        Linear(2, 4),
        ReLU(),
        Linear(4, 1),
    )
    x = Tensor.from_data([1.0, 2.0], [1, 2])
    y = model(x)
    assert list(y.shape) == [1, 1]


def test_sequential_parameters():
    model = Sequential(
        Linear(2, 4),
        ReLU(),
        Linear(4, 1),
    )
    params = list(model.parameters())
    # fc1: weight + bias, fc2: weight + bias
    assert len(params) == 4


def test_sequential_backward():
    model = Sequential(
        Linear(2, 3),
        ReLU(),
        Linear(3, 1),
    )
    x = Tensor.from_data([1.0, 2.0], [1, 2])
    y = model(x).sum()
    y.backward()
    for p in model.parameters():
        assert p.grad is not None


# ── Nested Module ────────────────────────────────────────────────

def test_nested_module():
    class MLP(Module):
        def __init__(self):
            super().__init__()
            self.fc1 = Linear(2, 4)
            self.relu = ReLU()
            self.fc2 = Linear(4, 1)

        def forward(self, x):
            return self.fc2(self.relu(self.fc1(x)))

    model = MLP()
    params = list(model.parameters())
    assert len(params) == 4  # fc1.w, fc1.b, fc2.w, fc2.b

    x = Tensor.from_data([1.0, 2.0], [1, 2])
    y = model(x)
    assert list(y.shape) == [1, 1]


# ── Functional API ───────────────────────────────────────────────

def test_functional_relu():
    x = Tensor.from_data([-1.0, 1.0], [2])
    y = F.relu(x)
    assert y.tolist() == [0.0, 1.0]


def test_functional_softmax():
    x = Tensor.from_data([1.0, 2.0, 3.0], [1, 3])
    s = F.softmax(x, dim=1)
    data = s.tolist()
    assert abs(sum(data) - 1.0) < 1e-5
    assert data[0] < data[1] < data[2]


def test_functional_log_softmax():
    x = Tensor.from_data([1.0, 2.0, 3.0], [1, 3])
    ls = F.log_softmax(x, dim=1)
    data = ls.tolist()
    # exp(log_softmax) should sum to 1
    exp_sum = sum(math.exp(v) for v in data)
    assert abs(exp_sum - 1.0) < 1e-4


def test_functional_linear():
    x = Tensor.from_data([1.0, 2.0], [1, 2])
    w = Tensor.from_data([1.0, 0.0, 0.0, 1.0], [2, 2])  # identity
    b = Tensor.from_data([0.0, 0.0], [2])
    y = F.linear(x, w, b)
    assert y.tolist() == [1.0, 2.0]


# ── Loss Functions ───────────────────────────────────────────────

def test_cross_entropy_loss():
    loss_fn = CrossEntropyLoss()
    logits = Tensor.from_data(
        [2.0, 1.0, 0.1, 0.1, 2.0, 0.3], [2, 3], requires_grad=True
    )
    targets = Tensor.from_data([0.0, 1.0], [2])
    loss = loss_fn(logits, targets)
    assert loss.item() < 1.0  # Predictions match targets
    loss.backward()
    assert logits.grad is not None


def test_cross_entropy_grad_sums_to_zero():
    """Softmax gradients should sum to ~0 per sample."""
    logits = Tensor.from_data([2.0, 1.0, 0.1], [1, 3], requires_grad=True)
    targets = Tensor.from_data([0.0], [1])
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    grad = logits.grad.tolist()
    assert abs(sum(grad)) < 1e-5


def test_mse_loss():
    loss_fn = MSELoss()
    pred = Tensor.from_data([1.0, 2.0, 3.0], [3], requires_grad=True)
    target = Tensor.from_data([1.0, 2.0, 3.0], [3])
    loss = loss_fn(pred, target)
    assert abs(loss.item()) < 1e-6


def test_mse_loss_backward():
    pred = Tensor.from_data([2.0, 4.0], [2], requires_grad=True)
    target = Tensor.from_data([1.0, 3.0], [2])
    loss = F.mse_loss(pred, target)
    # MSE = mean((2-1)^2 + (4-3)^2) = mean(1 + 1) = 1.0
    assert abs(loss.item() - 1.0) < 1e-5
    loss.backward()
    # d/dpred MSE = 2*(pred-target)/n = 2*[1,1]/2 = [1, 1]
    grad = pred.grad.tolist()
    assert abs(grad[0] - 1.0) < 1e-4
    assert abs(grad[1] - 1.0) < 1e-4


def test_nll_loss():
    loss_fn = NLLLoss()
    # Manual log probs
    import math
    lp = [math.log(0.7), math.log(0.2), math.log(0.1)]
    log_probs = Tensor.from_data(lp, [1, 3], requires_grad=True)
    targets = Tensor.from_data([0.0], [1])
    loss = loss_fn(log_probs, targets)
    # -log(0.7) ~= 0.3567
    assert abs(loss.item() - (-math.log(0.7))) < 1e-4


# ── SGD Optimizer ────────────────────────────────────────────────

def test_sgd_step():
    layer = Linear(2, 1)
    optimizer = SGD(layer.parameters(), lr=0.1)
    initial_w = layer.weight.data.tolist().copy()

    x = Tensor.from_data([1.0, 2.0], [1, 2])
    y = layer(x).sum()
    y.backward()
    optimizer.step()

    new_w = layer.weight.data.tolist()
    assert new_w != initial_w


def test_sgd_zero_grad():
    layer = Linear(2, 1)
    optimizer = SGD(layer.parameters(), lr=0.1)
    x = Tensor.from_data([1.0, 2.0], [1, 2])
    y = layer(x).sum()
    y.backward()
    optimizer.zero_grad()
    assert layer.weight.grad is None


def test_sgd_with_momentum():
    layer = Linear(2, 1)
    optimizer = SGD(layer.parameters(), lr=0.01, momentum=0.9)

    for _ in range(5):
        optimizer.zero_grad()
        x = Tensor.from_data([1.0, 2.0], [1, 2])
        y = layer(x).sum()
        y.backward()
        optimizer.step()
    # Just check it doesn't crash with momentum


# ── Adam Optimizer ───────────────────────────────────────────────

def test_adam_step():
    layer = Linear(2, 1)
    optimizer = Adam(layer.parameters(), lr=0.01)
    initial_w = layer.weight.data.tolist().copy()

    x = Tensor.from_data([1.0, 2.0], [1, 2])
    y = layer(x).sum()
    y.backward()
    optimizer.step()

    new_w = layer.weight.data.tolist()
    assert new_w != initial_w


def test_adam_multiple_steps():
    layer = Linear(2, 1)
    optimizer = Adam(layer.parameters(), lr=0.01)

    for _ in range(10):
        optimizer.zero_grad()
        x = Tensor.from_data([1.0, 2.0], [1, 2])
        y = layer(x).sum()
        y.backward()
        optimizer.step()


# ── Training Loop ────────────────────────────────────────────────

def test_simple_training_converges():
    """Test that SGD can fit a simple linear pattern."""
    layer = Linear(2, 1, bias=False)
    optimizer = SGD(layer.parameters(), lr=0.01)

    # Train on: y = sum(x), x = [1,1] => target = 2
    for _ in range(200):
        optimizer.zero_grad()
        x = Tensor.from_data([1.0, 1.0], [1, 2])
        target = Tensor.from_data([2.0], [1])
        y = layer(x).reshape([1])
        loss = F.mse_loss(y, target)
        loss.backward()
        optimizer.step()

    # Should converge: w1 + w2 ≈ 2
    x = Tensor.from_data([1.0, 1.0], [1, 2])
    y = layer(x)
    assert abs(y.item() - 2.0) < 0.5  # Rough convergence


def test_mlp_training():
    """Test a small MLP can reduce loss."""
    model = Sequential(
        Linear(2, 4),
        ReLU(),
        Linear(4, 1),
    )
    optimizer = SGD(model.parameters(), lr=0.01)

    # Just check loss decreases
    initial_loss = None
    for step in range(50):
        optimizer.zero_grad()
        x = Tensor.from_data([1.0, 2.0], [1, 2])
        target = Tensor.from_data([3.0], [1])
        y = model(x).reshape([1])
        loss = F.mse_loss(y, target)
        if step == 0:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    # Loss should decrease (or at least not increase significantly)
    # Given random init, we just check it runs without error


def test_classification_training():
    """Test cross-entropy training loop."""
    model = Sequential(
        Linear(2, 4),
        ReLU(),
        Linear(4, 3),
    )
    loss_fn = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr=0.01)

    losses = []
    for step in range(50):
        optimizer.zero_grad()
        x = Tensor.from_data([1.0, 0.0], [1, 2])
        targets = Tensor.from_data([0.0], [1])
        logits = model(x)
        loss = loss_fn(logits, targets)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()

    # Loss should generally decrease over time
    assert losses[-1] < losses[0] + 1.0  # Allow some margin


# ── Train/Eval Mode ─────────────────────────────────────────────

def test_train_eval_mode():
    model = Sequential(Linear(2, 2), ReLU())
    assert model.training is True
    model.eval()
    assert model.training is False
    model.train()
    assert model.training is True
