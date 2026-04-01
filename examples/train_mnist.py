#!/usr/bin/env python3
"""Train a 2-layer MLP on MNIST to achieve >=95% accuracy.

Architecture: 784 -> 128 -> 10
Optimizer: SGD with lr=0.1
Loss: CrossEntropyLoss
"""

import time
import random
from cakelamp import Tensor
from cakelamp._cakelamp_core import Tensor as RawTensor
from cakelamp import nn, optim
from cakelamp.data import load_mnist


def create_batches(images, labels, batch_size):
    """Create mini-batches from data."""
    indices = list(range(len(images)))
    random.shuffle(indices)
    batches = []
    for start in range(0, len(indices), batch_size):
        end = min(start + batch_size, len(indices))
        batch_idx = indices[start:end]
        batch_images = []
        batch_labels = []
        for i in batch_idx:
            batch_images.extend(images[i])
            batch_labels.append(float(labels[i]))
        bs = end - start
        batches.append((
            Tensor(RawTensor(batch_images, [bs, 784])),
            Tensor(RawTensor(batch_labels, [bs]))
        ))
    return batches


def evaluate(model, images, labels, batch_size=1000):
    """Evaluate model accuracy."""
    correct = 0
    total = 0
    for start in range(0, len(images), batch_size):
        end = min(start + batch_size, len(images))
        batch_images = []
        batch_labels_list = []
        for i in range(start, end):
            batch_images.extend(images[i])
            batch_labels_list.append(labels[i])
        bs = end - start
        x = Tensor(RawTensor(batch_images, [bs, 784]))
        logits = model(x)
        # Get predictions
        pred_data = logits.data.argmax(1).tolist()
        for j in range(bs):
            if int(pred_data[j]) == batch_labels_list[j]:
                correct += 1
            total += 1
    return correct / total


def main():
    print("Loading MNIST...")
    train_images, train_labels, test_images, test_labels = load_mnist()
    print(f"Train: {len(train_images)} samples, Test: {len(test_images)} samples")

    # Build model: 784 -> 128 -> 10
    model = nn.Sequential(
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    batch_size = 64
    num_epochs = 5

    print(f"\nTraining MLP (784->128->10) with SGD lr=0.1, batch_size={batch_size}")
    print("=" * 60)

    start_time = time.time()
    for epoch in range(num_epochs):
        epoch_start = time.time()
        batches = create_batches(train_images, train_labels, batch_size)
        total_loss = 0.0
        num_batches = 0

        for batch_x, batch_y in batches:
            # Forward
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)

            # Backward
            loss.backward()

            # Update
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        epoch_time = time.time() - epoch_start
        avg_loss = total_loss / num_batches

        # Evaluate on test set
        test_acc = evaluate(model, test_images, test_labels)
        print(f"Epoch {epoch+1}/{num_epochs} | Loss: {avg_loss:.4f} | "
              f"Test Acc: {test_acc:.4f} ({test_acc*100:.1f}%) | Time: {epoch_time:.1f}s")

        if test_acc >= 0.95:
            print(f"\n✓ Reached {test_acc*100:.1f}% accuracy! Target of 95% achieved.")
            break

    total_time = time.time() - start_time
    print(f"\nTotal training time: {total_time:.1f}s")

    # Final evaluation
    final_acc = evaluate(model, test_images, test_labels)
    print(f"Final test accuracy: {final_acc*100:.1f}%")
    return final_acc


if __name__ == "__main__":
    acc = main()
    assert acc >= 0.95, f"Failed to reach 95% accuracy: {acc*100:.1f}%"
