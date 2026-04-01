"""Tests for MNIST training pipeline.

Note: Full MNIST training test requires downloading data,
so we test the pipeline with synthetic data.
"""

from cakelamp import Tensor, nn, optim
from cakelamp._cakelamp_core import Tensor as RawTensor


def test_mlp_trains_on_synthetic():
    """Test that a small MLP can learn a simple classification task."""
    # Create synthetic data: 10 samples, 4 features, 3 classes
    # Class 0: features ~[1,0,0,0], Class 1: ~[0,1,0,0], Class 2: ~[0,0,1,0]
    images = [
        [0.9, 0.1, 0.1, 0.1],
        [0.8, 0.2, 0.1, 0.1],
        [0.1, 0.9, 0.1, 0.1],
        [0.1, 0.8, 0.2, 0.1],
        [0.1, 0.1, 0.9, 0.1],
        [0.1, 0.1, 0.8, 0.2],
        [0.9, 0.1, 0.2, 0.1],
        [0.2, 0.9, 0.1, 0.1],
        [0.1, 0.2, 0.9, 0.1],
        [0.8, 0.1, 0.1, 0.2],
    ]
    labels = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 1.0, 2.0, 0.0]

    model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 3),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    # Train for 50 steps
    flat_images = [v for row in images for v in row]
    x = Tensor(RawTensor(flat_images, [10, 4]))
    y = Tensor(RawTensor(labels, [10]))

    initial_loss = None
    final_loss = None
    for step in range(50):
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        if step == 0:
            initial_loss = loss_val
        final_loss = loss_val

    # Loss should decrease
    assert final_loss < initial_loss, (
        f"Loss did not decrease: {initial_loss:.4f} -> {final_loss:.4f}"
    )

    # Check predictions
    logits = model(x)
    predictions = logits.data.argmax(1).tolist()
    correct = sum(1 for p, l in zip(predictions, labels) if int(p) == int(l))
    accuracy = correct / len(labels)
    print(f"Synthetic accuracy: {accuracy*100:.0f}%")
    assert accuracy >= 0.7, f"Accuracy too low: {accuracy*100:.0f}%"


def test_cross_entropy_gradient_flow():
    """Test that gradients flow correctly through cross-entropy loss."""
    model = nn.Linear(4, 3)
    loss_fn = nn.CrossEntropyLoss()

    x = Tensor(RawTensor([1.0, 0.0, 0.0, 0.0], [1, 4]))
    y = Tensor(RawTensor([0.0], [1]))  # Class 0

    logits = model(x)
    loss = loss_fn(logits, y)
    loss.backward()

    assert model.weight.grad is not None
    assert model.bias.grad is not None
    # Gradients should be finite
    w_grad = model.weight.grad.tolist()
    assert all(abs(g) < 100 for g in w_grad), f"Gradients too large: {w_grad}"
