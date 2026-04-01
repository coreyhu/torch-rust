"""Parameter class - a Tensor that is always a leaf with requires_grad=True."""

from __future__ import annotations
from cakelamp.autograd import AutogradTensor
from cakelamp._cakelamp_core import Tensor as _RawTensor


class Parameter(AutogradTensor):
    """A tensor that is automatically registered as a model parameter.

    Parameters always have requires_grad=True and are leaf tensors.
    """

    def __init__(self, data: AutogradTensor):
        if isinstance(data, AutogradTensor):
            raw = data.data
        elif isinstance(data, _RawTensor):
            raw = data
        else:
            raise TypeError(f"Parameter requires AutogradTensor or RawTensor, got {type(data)}")
        super().__init__(raw, requires_grad=True)

    def __repr__(self):
        return f"Parameter(shape={list(self.shape)})"
