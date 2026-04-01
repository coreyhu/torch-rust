"""Activation function modules."""

from cakelamp.nn.module import Module


class ReLU(Module):
    """ReLU activation: max(0, x)."""

    def forward(self, x):
        return x.relu()

    def __repr__(self):
        return "ReLU()"


class Sigmoid(Module):
    """Sigmoid activation."""

    def forward(self, x):
        return x.sigmoid()

    def __repr__(self):
        return "Sigmoid()"


class Tanh(Module):
    """Tanh activation."""

    def forward(self, x):
        return x.tanh()

    def __repr__(self):
        return "Tanh()"
