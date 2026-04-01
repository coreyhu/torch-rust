"""Loss function modules."""

from cakelamp.autograd import AutogradTensor
from cakelamp.nn.module import Module
import cakelamp.nn.functional as F


class CrossEntropyLoss(Module):
    """Cross-entropy loss (combines log_softmax + nll_loss)."""

    def forward(self, logits: AutogradTensor, targets: AutogradTensor) -> AutogradTensor:
        return F.cross_entropy(logits, targets)

    def __repr__(self) -> str:
        return "CrossEntropyLoss()"


class MSELoss(Module):
    """Mean squared error loss."""

    def forward(self, prediction: AutogradTensor, target: AutogradTensor) -> AutogradTensor:
        return F.mse_loss(prediction, target)

    def __repr__(self) -> str:
        return "MSELoss()"


class NLLLoss(Module):
    """Negative log-likelihood loss."""

    def forward(self, log_probs: AutogradTensor, targets: AutogradTensor) -> AutogradTensor:
        return F.nll_loss(log_probs, targets)

    def __repr__(self) -> str:
        return "NLLLoss()"
