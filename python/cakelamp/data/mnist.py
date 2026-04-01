"""MNIST data loader - pure Python IDX file parser.

Downloads and parses the MNIST dataset in IDX format.
"""

from __future__ import annotations
import gzip
import os
import struct
import urllib.request
from typing import Tuple, List


MNIST_URLS = {
    "train_images": "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
    "test_images": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
    "test_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
}


def _download(url: str, path: str) -> None:
    """Download a file if it doesn't exist."""
    if os.path.exists(path):
        return
    print(f"Downloading {url} -> {path}")
    urllib.request.urlretrieve(url, path)


def _parse_idx_images(path: str) -> List[List[float]]:
    """Parse IDX image file into list of flat float vectors."""
    with gzip.open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051
        data = f.read()
    pixels_per_image = rows * cols
    images = []
    for i in range(num):
        start = i * pixels_per_image
        raw = data[start : start + pixels_per_image]
        # Normalize to [0, 1]
        images.append([b / 255.0 for b in raw])
    return images


def _parse_idx_labels(path: str) -> List[int]:
    """Parse IDX label file."""
    with gzip.open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        assert magic == 2049
        data = f.read()
    return list(data[:num])


def load_mnist(data_dir: str = "./mnist_data") -> Tuple:
    """Load MNIST dataset.

    Returns:
        (train_images, train_labels, test_images, test_labels)
        - train_images: list of 60000 lists, each 784 floats [0,1]
        - train_labels: list of 60000 ints (0-9)
        - test_images: list of 10000 lists, each 784 floats [0,1]
        - test_labels: list of 10000 ints (0-9)
    """
    os.makedirs(data_dir, exist_ok=True)

    files = {}
    for key, url in MNIST_URLS.items():
        fname = os.path.join(data_dir, os.path.basename(url))
        _download(url, fname)
        files[key] = fname

    train_images = _parse_idx_images(files["train_images"])
    train_labels = _parse_idx_labels(files["train_labels"])
    test_images = _parse_idx_images(files["test_images"])
    test_labels = _parse_idx_labels(files["test_labels"])

    return train_images, train_labels, test_images, test_labels
