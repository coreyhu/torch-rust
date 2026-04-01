"""Container modules."""

from __future__ import annotations
from typing import List

from cakelamp.autograd import AutogradTensor
from cakelamp.nn.module import Module


class Sequential(Module):
    """A sequential container that chains modules in order.

    Args:
        *modules: Modules to add.
    """

    def __init__(self, *modules: Module):
        super().__init__()
        for i, module in enumerate(modules):
            # Register as submodule
            self._modules[str(i)] = module
            self.__dict__[str(i)] = module

    def forward(self, input: AutogradTensor) -> AutogradTensor:
        x = input
        for module in self._modules.values():
            x = module(x)
        return x

    def __repr__(self) -> str:
        lines = ["Sequential("]
        for key, module in self._modules.items():
            lines.append(f"  ({key}): {module}")
        lines.append(")")
        return "\n".join(lines)
