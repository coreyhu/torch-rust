"""Tests for CakeLamp optimizers."""

from cakelamp import Tensor, nn, optim


def test_sgd_step():
    """Test SGD optimizer takes a step."""
    layer = nn.Linear(2, 1, bias=False)
    x = Tensor.from_data([1.0, 2.0], [1, 2])

    optimizer = optim.SGD(layer.parameters(), lr=0.1)

    # Get initial weights
    w_before = layer.weight.data.tolist()[:]

    # Forward + backward + step
    y = layer(x).sum()
    y.backward()
    optimizer.step()

    w_after = layer.weight.data.tolist()
    # Weights should have changed
    assert w_before != w_after


def test_sgd_convergence():
    """Test SGD can minimize a simple loss."""
    # Minimize (x - 3)^2 starting from x=0
    x = Tensor.from_data([0.0], [1], requires_grad=True)
    target = Tensor.from_data([3.0], [1])
    optimizer = optim.SGD([x], lr=0.1)

    for _ in range(100):
        optimizer.zero_grad()
        loss = (x - target) * (x - target)
        loss_val = loss.sum()
        loss_val.backward()
        optimizer.step()

    assert abs(x.data.tolist()[0] - 3.0) < 0.1


def test_adam_step():
    """Test Adam optimizer takes a step."""
    layer = nn.Linear(2, 1, bias=False)
    x = Tensor.from_data([1.0, 2.0], [1, 2])

    optimizer = optim.Adam(layer.parameters(), lr=0.01)

    w_before = layer.weight.data.tolist()[:]

    y = layer(x).sum()
    y.backward()
    optimizer.step()

    w_after = layer.weight.data.tolist()
    assert w_before != w_after


def test_adam_convergence():
    """Test Adam can minimize a simple loss."""
    x = Tensor.from_data([0.0], [1], requires_grad=True)
    target = Tensor.from_data([3.0], [1])
    optimizer = optim.Adam([x], lr=0.1)

    for _ in range(200):
        optimizer.zero_grad()
        loss = (x - target) * (x - target)
        loss_val = loss.sum()
        loss_val.backward()
        optimizer.step()

    assert abs(x.data.tolist()[0] - 3.0) < 0.2


def test_zero_grad():
    """Test optimizer zero_grad."""
    x = Tensor.from_data([1.0], [1], requires_grad=True)
    optimizer = optim.SGD([x], lr=0.1)

    y = (x * x).sum()
    y.backward()
    assert x.grad is not None

    optimizer.zero_grad()
    assert x.grad is None
