"""Base Module class for all neural network modules."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterator, Tuple

from cakelamp.nn.parameter import Parameter


class Module:
    """Base class for all neural network modules.

    All custom models should subclass this class. Mirrors torch.nn.Module.

    Modules can contain other Modules (allowing nesting) and Parameters.
    Assign them as regular attributes and they will be automatically registered.

    Example::

        class MLP(nn.Module):
            def __init__(self, in_features, hidden, out_features):
                super().__init__()
                self.fc1 = nn.Linear(in_features, hidden)
                self.relu = nn.ReLU()
                self.fc2 = nn.Linear(hidden, out_features)

            def forward(self, x):
                x = self.fc1(x)
                x = self.relu(x)
                x = self.fc2(x)
                return x
    """

    _training: bool

    def __init__(self) -> None:
        # Use object.__setattr__ to avoid triggering our custom __setattr__
        # before _modules and _parameters dicts exist.
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_training", True)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Define the computation performed at every call.

        Should be overridden by all subclasses.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement forward()"
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call forward(). This is the main entry point for inference."""
        return self.forward(*args, **kwargs)

    def __setattr__(self, name: str, value: Any) -> None:
        """Auto-register Parameters and sub-Modules when assigned as attributes."""
        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    # ------------------------------------------------------------------
    # Parameter and module traversal
    # ------------------------------------------------------------------

    def parameters(self) -> Iterator[Parameter]:
        """Return an iterator over all Parameters in the module (recursive).

        Yields:
            Parameter: Each parameter in the module and its children.
        """
        # Own parameters
        for param in self._parameters.values():
            yield param
        # Child module parameters (recursive)
        for module in self._modules.values():
            yield from module.parameters()

    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Parameter]]:
        """Return an iterator over module parameters, yielding (name, Parameter) pairs.

        Args:
            prefix: String prefix for parameter names.
        """
        for name, param in self._parameters.items():
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, param
        for mod_name, module in self._modules.items():
            sub_prefix = f"{prefix}.{mod_name}" if prefix else mod_name
            yield from module.named_parameters(prefix=sub_prefix)

    def children(self) -> Iterator["Module"]:
        """Return an iterator over immediate child modules."""
        yield from self._modules.values()

    def named_children(self) -> Iterator[Tuple[str, "Module"]]:
        """Return an iterator over immediate child modules, yielding (name, Module) pairs."""
        yield from self._modules.items()

    def modules(self) -> Iterator["Module"]:
        """Return an iterator over all modules (self + all descendants)."""
        yield self
        for child in self._modules.values():
            yield from child.modules()

    def named_modules(self, prefix: str = "") -> Iterator[Tuple[str, "Module"]]:
        """Return an iterator over all modules, yielding (name, Module) pairs."""
        yield prefix, self
        for name, module in self._modules.items():
            sub_prefix = f"{prefix}.{name}" if prefix else name
            yield from module.named_modules(prefix=sub_prefix)

    # ------------------------------------------------------------------
    # Training / eval mode
    # ------------------------------------------------------------------

    @property
    def training(self) -> bool:
        return self._training

    def train(self, mode: bool = True) -> "Module":
        """Set the module in training mode.

        Args:
            mode: Whether to set training (True) or evaluation (False) mode.

        Returns:
            self
        """
        self._training = mode
        for module in self._modules.values():
            module.train(mode)
        return self

    def eval(self) -> "Module":
        """Set the module in evaluation mode. Equivalent to ``self.train(False)``."""
        return self.train(False)

    # ------------------------------------------------------------------
    # Gradient management
    # ------------------------------------------------------------------

    def zero_grad(self) -> None:
        """Zero out gradients for all parameters."""
        for param in self.parameters():
            param.zero_grad()

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def _extra_repr(self) -> str:
        """Override this to add extra info to the module's repr."""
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
