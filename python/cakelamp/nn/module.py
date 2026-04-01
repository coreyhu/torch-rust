"""Base Module and Parameter classes."""

from __future__ import annotations
from typing import Iterator, Tuple, List
import math

from cakelamp.tensor import Tensor
from cakelamp._cakelamp_core import RustTensor


class Parameter(Tensor):
    """A Tensor that is automatically treated as a module parameter.
    Always requires_grad=True by default.
    """

    def __init__(self, data: Tensor):
        super().__init__(data._data, requires_grad=True)
        self._is_leaf = True


class Module:
    """Base class for all neural network modules."""

    def __init__(self):
        self._parameters: dict[str, Parameter] = {}
        self._modules: dict[str, Module] = {}
        self.training = True

    def __setattr__(self, name: str, value):
        if isinstance(value, Parameter):
            # Don't use object.__setattr__ for _parameters since it may not exist yet
            params = self.__dict__.get('_parameters', {})
            params[name] = value
            self.__dict__['_parameters'] = params
            # Also store in __dict__ for attribute access
            self.__dict__[name] = value
        elif isinstance(value, Module):
            modules = self.__dict__.get('_modules', {})
            modules[name] = value
            self.__dict__['_modules'] = modules
            self.__dict__[name] = value
        else:
            object.__setattr__(self, name, value)

    def forward(self, *args, **kwargs) -> Tensor:
        raise NotImplementedError

    def __call__(self, *args, **kwargs) -> Tensor:
        return self.forward(*args, **kwargs)

    def parameters(self) -> Iterator[Parameter]:
        """Yield all parameters of this module and its submodules."""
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

    def train(self, mode: bool = True):
        self.training = mode
        for module in self._modules.values():
            module.train(mode)
        return self

    def eval(self):
        return self.train(False)
