"""Base Optimizer class for CakeLamp, mirroring torch.optim.Optimizer."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


class Optimizer:
    """Base class for all optimizers.

    Parameters are organized into param_groups, each of which can have
    different hyperparameters (e.g., different learning rates per layer).

    Args:
        params: An iterable of parameters or dicts defining parameter groups.
        defaults: Default hyperparameters for all param groups.
    """

    def __init__(self, params: Any, defaults: Dict[str, Any]) -> None:
        self.defaults = defaults
        self.state: Dict[int, Dict[str, Any]] = {}
        self.param_groups: List[Dict[str, Any]] = []

        if isinstance(params, dict):
            raise TypeError(
                "params argument should be an iterable of Tensors or dicts, "
                "but got " + type(params).__name__
            )

        param_groups = list(params)
        if len(param_groups) == 0:
            raise ValueError("optimizer got an empty parameter list")

        # If first element is not a dict, wrap all params in a single group
        if not isinstance(param_groups[0], dict):
            param_groups = [{"params": param_groups}]

        for group in param_groups:
            self.add_param_group(group)

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        """Add a param group to the optimizer's param_groups.

        Args:
            param_group: Dict with key 'params' (iterable of parameters)
                and optional hyperparameter overrides.
        """
        if not isinstance(param_group, dict):
            raise TypeError("param group must be a dict")

        params = list(param_group.get("params", []))
        if len(params) == 0:
            raise ValueError("optimizer got an empty parameter list")
        param_group["params"] = params

        # Fill in defaults for missing keys
        for key, default in self.defaults.items():
            param_group.setdefault(key, default)

        # Validate no duplicate params
        param_set = set()
        for group in self.param_groups:
            for p in group["params"]:
                param_set.add(id(p))
        for p in params:
            if id(p) in param_set:
                raise ValueError("some parameters appear in more than one parameter group")

        self.param_groups.append(param_group)

    def zero_grad(self) -> None:
        """Clear the gradients of all optimized parameters.

        Sets .grad to None for each parameter, matching PyTorch's
        set_to_none=True behavior (more memory efficient).
        """
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.grad = None

    def step(self) -> None:
        """Perform a single optimization step.

        Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement step()")

    def state_dict(self) -> Dict[str, Any]:
        """Return the state of the optimizer as a dict.

        Contains two entries:
        - state: per-parameter optimization state (e.g., momentum buffers)
        - param_groups: list of param group dicts (without the params themselves)
        """
        # Map param id -> index for serialization
        param_to_idx = {}
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                param_to_idx[id(p)] = idx
                idx += 1

        # Pack state with integer keys
        packed_state = {}
        for param_id, s in self.state.items():
            if param_id in param_to_idx:
                packed_state[param_to_idx[param_id]] = s

        # Pack param_groups without actual param references
        packed_groups = []
        for group in self.param_groups:
            packed = {k: v for k, v in group.items() if k != "params"}
            packed["params"] = [param_to_idx[id(p)] for p in group["params"]]
            packed_groups.append(packed)

        return {"state": packed_state, "param_groups": packed_groups}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load optimizer state from a state_dict.

        Args:
            state_dict: Optimizer state as returned by state_dict().
        """
        # Build idx -> param mapping
        idx_to_param = {}
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                idx_to_param[idx] = id(p)
                idx += 1

        # Restore state
        self.state = {}
        for idx_str, s in state_dict["state"].items():
            idx = int(idx_str) if isinstance(idx_str, str) else idx_str
            if idx in idx_to_param:
                self.state[idx_to_param[idx]] = s

        # Restore param_group hyperparameters (not params themselves)
        for group, saved_group in zip(self.param_groups, state_dict["param_groups"]):
            for key, value in saved_group.items():
                if key != "params":
                    group[key] = value
