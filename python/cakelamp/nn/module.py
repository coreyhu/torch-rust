"""Base Module and Parameter classes for CakeLamp neural networks."""

from __future__ import annotations
from typing import Iterator, Tuple
import math

from cakelamp.autograd import AutogradTensor
from cakelamp._cakelamp_core import Tensor as _RawTensor


class Parameter(AutogradTensor):
    """A Tensor that is automatically a module parameter (requires_grad=True).

    Parameters are AutogradTensors that default to requires_grad=True
    and register themselves when assigned to a Module attribute.
    """

    def __init__(self, data: AutogradTensor = None, requires_grad: bool = True):
        if data is None:
            raise ValueError("Parameter requires data")
        if isinstance(data, AutogradTensor):
            raw = data.data
        elif isinstance(data, _RawTensor):
            raw = data
        else:
            raise TypeError(f"Parameter expects AutogradTensor or RawTensor, got {type(data)}")
        super().__init__(raw, requires_grad=requires_grad)


class Module:
    """Base class for all neural network modules.

    Mirrors the PyTorch Module API. Subclasses should implement forward().
    Parameters are registered via assignment to attributes.
    """

    def __init__(self):
        self._parameters: dict[str, Parameter] = {}
        self._modules: dict[str, Module] = {}
        self.training = True

    def __setattr__(self, name: str, value):
        if isinstance(value, Parameter):
            params = self.__dict__.get('_parameters', {})
            params[name] = value
            self.__dict__['_parameters'] = params
            self.__dict__[name] = value
        elif isinstance(value, Module) and name not in ('_parameters', '_modules'):
            modules = self.__dict__.get('_modules', {})
            modules[name] = value
            self.__dict__['_modules'] = modules
            self.__dict__[name] = value
        else:
            object.__setattr__(self, name, value)

    def forward(self, *args, **kwargs) -> AutogradTensor:
        raise NotImplementedError

    def __call__(self, *args, **kwargs) -> AutogradTensor:
        return self.forward(*args, **kwargs)

    def parameters(self) -> Iterator[Parameter]:
        """Yield all parameters (own + submodule)."""
        for param in self._parameters.values():
            yield param
        for module in self._modules.values():
            yield from module.parameters()

    def named_parameters(self, prefix: str = '') -> Iterator[Tuple[str, Parameter]]:
        """Yield (name, param) pairs."""
        for name, param in self._parameters.items():
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, param
        for mod_name, module in self._modules.items():
            mod_prefix = f"{prefix}.{mod_name}" if prefix else mod_name
            yield from module.named_parameters(mod_prefix)

    def zero_grad(self):
        """Zero out gradients for all parameters."""
        for param in self.parameters():
            param.grad = None

    def train(self, mode: bool = True) -> Module:
        """Set training mode."""
        self.training = mode
        for module in self._modules.values():
            module.train(mode)
        return self

    def eval(self) -> Module:
        """Set evaluation mode."""
        return self.train(False)

    def children(self) -> Iterator[Module]:
        """Yield immediate child modules."""
        yield from self._modules.values()

    def modules(self) -> Iterator[Module]:
        """Yield all modules (self + descendants)."""
        yield self
        for module in self._modules.values():
            yield from module.modules()
