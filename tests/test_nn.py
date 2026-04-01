"""Tests for CakeLamp nn modules."""

from cakelamp import Tensor, nn


def test_linear_forward():
    """Test Linear layer forward pass."""
    layer = nn.Linear(3, 2)
    x = Tensor.from_data([1.0, 2.0, 3.0], [1, 3])
    y = layer(x)
    assert y.shape == [1, 2]


def test_linear_backward():
    """Test gradient flow through Linear."""
    layer = nn.Linear(2, 3)
    x = Tensor.from_data([1.0, 2.0], [1, 2], requires_grad=True)
    y = layer(x)
    loss = y.sum()
    loss.backward()
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None
    assert list(layer.weight.grad.shape) == [3, 2]
    assert list(layer.bias.grad.shape) == [3]


def test_relu_module():
    """Test ReLU module."""
    relu = nn.ReLU()
    x = Tensor.from_data([-1.0, 0.0, 1.0, 2.0], [4], requires_grad=True)
    y = relu(x)
    assert y.tolist() == [0.0, 0.0, 1.0, 2.0]


def test_sequential():
    """Test Sequential container."""
    model = nn.Sequential(
        nn.Linear(2, 4),
        nn.ReLU(),
        nn.Linear(4, 1),
    )
    x = Tensor.from_data([1.0, 2.0], [1, 2])
    y = model(x)
    assert y.shape == [1, 1]


def test_sequential_backward():
    """Test backward through Sequential."""
    model = nn.Sequential(
        nn.Linear(2, 4),
        nn.ReLU(),
        nn.Linear(4, 1),
    )
    x = Tensor.from_data([1.0, 2.0], [1, 2])
    y = model(x)
    loss = y.sum()
    loss.backward()
    # All parameters should have gradients
    for p in model.parameters():
        assert p.grad is not None


def test_mse_loss():
    """Test MSELoss."""
    loss_fn = nn.MSELoss()
    pred = Tensor.from_data([1.0, 2.0, 3.0], [3], requires_grad=True)
    target = Tensor.from_data([1.0, 2.0, 3.0], [3])
    loss = loss_fn(pred, target)
    assert abs(loss.item()) < 1e-6  # Perfect prediction = 0 loss


def test_cross_entropy_loss():
    """Test CrossEntropyLoss."""
    loss_fn = nn.CrossEntropyLoss()
    # 2 samples, 3 classes
    logits = Tensor.from_data(
        [10.0, 1.0, 1.0,   # sample 0: class 0 has highest logit
         1.0, 1.0, 10.0],  # sample 1: class 2 has highest logit
        [2, 3],
        requires_grad=True
    )
    targets = Tensor.from_data([0.0, 2.0], [2])  # correct classes
    loss = loss_fn(logits, targets)
    # Loss should be small since predictions are confident and correct
    assert loss.item() < 0.1
    loss.backward()
    assert logits.grad is not None


def test_zero_grad():
    """Test module zero_grad."""
    layer = nn.Linear(2, 2)
    x = Tensor.from_data([1.0, 2.0], [1, 2])
    y = layer(x).sum()
    y.backward()
    assert layer.weight.grad is not None
    layer.zero_grad()
    assert layer.weight.grad is None


def test_parameters():
    """Test parameter iteration."""
    model = nn.Sequential(
        nn.Linear(2, 3),
        nn.ReLU(),
        nn.Linear(3, 1),
    )
    params = list(model.parameters())
    # 2 Linear layers × 2 params each (weight + bias) = 4
    assert len(params) == 4
