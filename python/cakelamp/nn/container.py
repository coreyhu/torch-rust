"""Container modules."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterator, TYPE_CHECKING

from cakelamp.nn.module import Module

if TYPE_CHECKING:
    from cakelamp.tensor import Tensor


class Sequential(Module):
    """A sequential container that passes input through a sequence of modules.

    Mirrors torch.nn.Sequential.

    Modules are added in the order they are passed and executed in that order.

    Example::

        model = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )
        output = model(x)
    """

    def __init__(self, *args: Module) -> None:
        super().__init__()
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for key, module in args[0].items():
                self._modules[key] = module
                object.__setattr__(self, key, module)
        else:
            for idx, module in enumerate(args):
                key = str(idx)
                self._modules[key] = module
                object.__setattr__(self, key, module)

    def forward(self, x: "Tensor") -> "Tensor":
        """Pass input through each module sequentially."""
        for module in self._modules.values():
            x = module(x)
        return x

    def __len__(self) -> int:
        return len(self._modules)

    def __getitem__(self, idx: int) -> Module:
        if isinstance(idx, int):
            if idx < 0:
                idx += len(self)
            if idx < 0 or idx >= len(self):
                raise IndexError(f"index {idx} is out of range for Sequential with {len(self)} modules")
            return list(self._modules.values())[idx]
        raise TypeError(f"indices must be integers, not {type(idx).__name__}")

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())
