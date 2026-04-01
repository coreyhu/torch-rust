"""Loss function modules."""

from __future__ import annotations

from cakelamp.nn.module import Module


class MSELoss(Module):
    """Mean Squared Error loss.

    Computes: loss = mean((prediction - target)^2)

    Mirrors torch.nn.MSELoss with reduction='mean'.

    Args:
        reduction: Specifies the reduction to apply: 'mean' | 'sum' | 'none'.
            Default: 'mean'.
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                f"Invalid reduction mode: {reduction}. "
                "Expected 'mean', 'sum', or 'none'."
            )
        self.reduction = reduction

    def forward(self, prediction, target):
        diff = prediction - target
        sq = diff * diff
        if self.reduction == "mean":
            return sq.mean()
        elif self.reduction == "sum":
            return sq.sum()
        else:  # 'none'
            return sq

    def _extra_repr(self) -> str:
        return f"reduction='{self.reduction}'"


class CrossEntropyLoss(Module):
    """Cross entropy loss combining log_softmax and NLL loss.

    Input: raw logits of shape (N, C) where C = number of classes.
    Target: class indices of shape (N,) with values in [0, C).

    Computes: loss = -mean(log_softmax(logits)[i, target[i]])

    Mirrors torch.nn.CrossEntropyLoss with reduction='mean'.

    Args:
        reduction: Specifies the reduction to apply: 'mean' | 'sum' | 'none'.
            Default: 'mean'.
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                f"Invalid reduction mode: {reduction}. "
                "Expected 'mean', 'sum', or 'none'."
            )
        self.reduction = reduction

    def forward(self, logits, target):
        """Compute cross-entropy loss.

        Args:
            logits: Raw predictions of shape (N, C).
            target: Ground truth class indices of shape (N,).

        Returns:
            Scalar loss tensor (if reduction is 'mean' or 'sum'),
            or per-sample losses of shape (N,) if reduction is 'none'.
        """
        # log_softmax for numerical stability
        log_probs = logits.log_softmax(dim=-1)

        # Gather the log probabilities for the correct classes
        # nll_loss = -log_probs[i, target[i]] for each i
        nll = log_probs.nll_loss(target)

        if self.reduction == "mean":
            return nll.mean()
        elif self.reduction == "sum":
            return nll.sum()
        else:  # 'none'
            return nll

    def _extra_repr(self) -> str:
        return f"reduction='{self.reduction}'"


class NLLLoss(Module):
    """Negative log likelihood loss.

    Input: log-probabilities of shape (N, C).
    Target: class indices of shape (N,).

    Computes: loss = -mean(input[i, target[i]])

    Mirrors torch.nn.NLLLoss with reduction='mean'.

    Args:
        reduction: Specifies the reduction to apply: 'mean' | 'sum' | 'none'.
            Default: 'mean'.
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                f"Invalid reduction mode: {reduction}. "
                "Expected 'mean', 'sum', or 'none'."
            )
        self.reduction = reduction

    def forward(self, log_probs, target):
        nll = log_probs.nll_loss(target)
        if self.reduction == "mean":
            return nll.mean()
        elif self.reduction == "sum":
            return nll.sum()
        else:
            return nll

    def _extra_repr(self) -> str:
        return f"reduction='{self.reduction}'"
