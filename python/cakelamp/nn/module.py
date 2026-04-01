"""Base Module class for neural networks."""

from __future__ import annotations
from typing import Iterator, Tuple
from cakelamp.nn.parameter import Parameter


class Module:
    """Base class for all neural network modules (mirrors torch.nn.Module).

    Subclasses must implement forward().
    """

    def __init__(self):
        self._parameters: dict[str, Parameter] = {}
        self._modules: dict[str, Module] = {}
        self.training: bool = True

    def __setattr__(self, name: str, value):
        if isinstance(value, Parameter):
            if '_parameters' not in self.__dict__:
                object.__setattr__(self, '_parameters', {})
            self._parameters[name] = value
        elif isinstance(value, Module) and name not in ('_parameters', '_modules'):
            if '_modules' not in self.__dict__:
                object.__setattr__(self, '_modules', {})
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self) -> Iterator[Parameter]:
        """Iterate over all parameters (own + children)."""
        for param in self._parameters.values():
            yield param
        for module in self._modules.values():
            yield from module.parameters()

    def named_parameters(self, prefix: str = '') -> Iterator[Tuple[str, Parameter]]:
        """Iterate over named parameters."""
        for name, param in self._parameters.items():
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, param
        for name, module in self._modules.items():
            full_name = f"{prefix}.{name}" if prefix else name
            yield from module.named_parameters(full_name)

    def children(self) -> Iterator[Module]:
        for module in self._modules.values():
            yield module

    def train(self, mode: bool = True) -> Module:
        self.training = mode
        for m in self._modules.values():
            m.train(mode)
        return self

    def eval(self) -> Module:
        return self.train(False)

    def zero_grad(self):
        """Zero out all parameter gradients."""
        for param in self.parameters():
            param.grad = None

    def __repr__(self):
        lines = [f"{self.__class__.__name__}("]
        for name, module in self._modules.items():
            lines.append(f"  ({name}): {module}")
        for name, param in self._parameters.items():
            lines.append(f"  ({name}): {param}")
        lines.append(")")
        return "\n".join(lines)
