"""Sequential container module."""

from cakelamp.nn.module import Module


class Sequential(Module):
    """Sequential container that chains modules in order."""

    def __init__(self, *modules: Module):
        super().__init__()
        for i, module in enumerate(modules):
            key = str(i)
            self._modules[key] = module
            object.__setattr__(self, key, module)

    def forward(self, x):
        for module in self._modules.values():
            x = module(x)
        return x

    def __repr__(self):
        lines = ["Sequential("]
        for name, module in self._modules.items():
            lines.append(f"  ({name}): {module}")
        lines.append(")")
        return "\n".join(lines)
