"""CakeLamp Autograd - Reverse-mode automatic differentiation.

The computation graph is built dynamically (like PyTorch). Each
differentiable op creates a Function node. Tensor.backward() does
topological sort + reverse traversal to compute gradients.
"""

from cakelamp.autograd.function import Function
from cakelamp.autograd.engine import backward

__all__ = ["Function", "backward"]
