"""Activation function modules."""

from cakelamp.nn.module import Module


class ReLU(Module):
    """ReLU activation: max(0, x)."""

    def forward(self, x):
        return x.relu()


class Sigmoid(Module):
    """Sigmoid activation."""

    def forward(self, x):
        return x.sigmoid()


class Tanh(Module):
    """Tanh activation."""

    def forward(self, x):
        return x.tanh()
