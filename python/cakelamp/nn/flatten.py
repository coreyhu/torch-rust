"""Flatten module."""

from cakelamp.nn.module import Module


class Flatten(Module):
    """Flatten tensor from dim start_dim to end_dim.

    Default flattens all dims except batch (dim 0).
    """

    def __init__(self, start_dim: int = 1, end_dim: int = -1):
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x):
        shape = list(x.shape)
        ndim = x.ndim
        start = self.start_dim if self.start_dim >= 0 else ndim + self.start_dim
        end = self.end_dim if self.end_dim >= 0 else ndim + self.end_dim

        new_shape = shape[:start]
        flat_size = 1
        for i in range(start, end + 1):
            flat_size *= shape[i]
        new_shape.append(flat_size)
        new_shape.extend(shape[end + 1:])

        return x.reshape(new_shape)

    def __repr__(self):
        return f"Flatten(start_dim={self.start_dim}, end_dim={self.end_dim})"
