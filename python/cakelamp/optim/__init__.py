"""CakeLamp Optimizers - mirrors torch.optim.

Pure Python optimizers that read .grad from parameters and update .data
in-place using tensor ops (add_, mul_scalar_).
"""

from cakelamp.optim.optimizer import Optimizer
from cakelamp.optim.sgd import SGD
from cakelamp.optim.adam import Adam

__all__ = ["Optimizer", "SGD", "Adam"]
