"""Loss function modules."""

from cakelamp.nn.module import Module
from cakelamp import functional as F


class CrossEntropyLoss(Module):
    """Cross-entropy loss (log_softmax + NLL)."""

    def forward(self, input, target):
        return F.cross_entropy(input, target)

    def __repr__(self):
        return "CrossEntropyLoss()"


class MSELoss(Module):
    """Mean squared error loss."""

    def forward(self, input, target):
        return F.mse_loss(input, target)

    def __repr__(self):
        return "MSELoss()"


class NLLLoss(Module):
    """Negative log-likelihood loss."""

    def forward(self, input, target):
        return F.nll_loss(input, target)

    def __repr__(self):
        return "NLLLoss()"
