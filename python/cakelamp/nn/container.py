"""Container modules for CakeLamp nn."""

from __future__ import annotations
from collections import OrderedDict
from typing import Iterator
from cakelamp.nn.module import Module


class Sequential(Module):
    """Sequential container: modules are applied in order.

    Mirrors torch.nn.Sequential.
    """

    def __init__(self, *args):
        super().__init__()
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for key, module in args[0].items():
                self._modules[key] = module
                object.__setattr__(self, key, module)
        else:
            for i, mod in enumerate(args):
                self._modules[str(i)] = mod
                object.__setattr__(self, str(i), mod)

    def forward(self, x):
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

    def __repr__(self):
        lines = ["Sequential("]
        for name, mod in self._modules.items():
            lines.append(f"  ({name}): {mod}")
        lines.append(")")
        return "\n".join(lines)
