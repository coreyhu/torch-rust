"""Loss function modules."""

from cakelamp.tensor import Tensor
from cakelamp.nn.module import Module
import cakelamp.functional as F


class CrossEntropyLoss(Module):
    """Cross-entropy loss (combines log_softmax + nll_loss)."""

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.cross_entropy_loss(logits, targets)

    def __repr__(self) -> str:
        return "CrossEntropyLoss()"


class MSELoss(Module):
    """Mean squared error loss."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return F.mse_loss(prediction, target)

    def __repr__(self) -> str:
        return "MSELoss()"
