"""Base Module and Parameter classes for CakeLamp nn."""

from __future__ import annotations
from typing import Iterator, Tuple
from cakelamp.autograd import AutogradTensor
from cakelamp._cakelamp_core import Tensor as _RawTensor


class Parameter(AutogradTensor):
    """A tensor that is always a leaf with requires_grad=True.

    Mirrors torch.nn.Parameter.
    """

    def __init__(self, data, shape=None, requires_grad=True):
        super().__init__(data, shape=shape, requires_grad=requires_grad)

    def __repr__(self):
        return f"Parameter(shape={self.shape}, requires_grad={self.requires_grad})"


class Module:
    """Base class for all neural network modules, mirroring torch.nn.Module.

    Subclasses must implement forward().
    """

    def __init__(self):
        self._modules = {}
        self._parameters = {}
        self.training = True

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            f"{type(self).__name__} must implement forward()"
        )

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def __setattr__(self, name, value):
        if isinstance(value, Parameter):
            if '_parameters' not in self.__dict__:
                object.__setattr__(self, '_parameters', {})
            self._parameters[name] = value
        elif isinstance(value, Module):
            if '_modules' not in self.__dict__:
                object.__setattr__(self, '_modules', {})
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def parameters(self) -> Iterator[Parameter]:
        """Iterate over all parameters in this module and submodules."""
        for p in self._parameters.values():
            yield p
        for m in self._modules.values():
            yield from m.parameters()

    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Parameter]]:
        """Return an iterator over module parameters, yielding (name, Parameter) pairs."""
        for name, param in self._parameters.items():
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, param
        for mod_name, module in self._modules.items():
            sub_prefix = f"{prefix}.{mod_name}" if prefix else mod_name
            yield from module.named_parameters(prefix=sub_prefix)

    def children(self) -> Iterator[Module]:
        """Return an iterator over immediate child modules."""
        yield from self._modules.values()

    def modules(self) -> Iterator[Module]:
        """Return an iterator over all modules (self + all descendants)."""
        yield self
        for child in self._modules.values():
            yield from child.modules()

    def zero_grad(self):
        """Zero all parameter gradients."""
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode=True):
        """Set training mode."""
        self.training = mode
        for m in self._modules.values():
            m.train(mode)
        return self

    def eval(self):
        """Set evaluation mode."""
        return self.train(False)

    def _extra_repr(self) -> str:
        return ""

    def __repr__(self) -> str:
        lines = [f"{type(self).__name__}({self._extra_repr()}"]
        for name, module in self._modules.items():
            mod_str = repr(module).replace("\n", "\n  ")
            lines.append(f"  ({name}): {mod_str}")
        if len(lines) == 1:
            return lines[0] + ")"
        lines.append(")")
        return "\n".join(lines)
