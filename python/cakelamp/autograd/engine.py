"""Autograd engine: backward pass via topological sort."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cakelamp.tensor import Tensor


def backward(tensor: Tensor) -> None:
    """Compute gradients via reverse-mode autodiff.

    Performs topological sort on the computation graph, then traverses
    in reverse order, calling each Function's backward() method.

    Args:
        tensor: The output tensor to differentiate (must be scalar).
    """
    from cakelamp.tensor import Tensor
    from cakelamp._tensor_backend import RawTensor, raw_add

    assert tensor._data.numel == 1, "backward() requires a scalar tensor"

    # Seed gradient: d(loss)/d(loss) = 1.0
    tensor.grad = Tensor._from_raw(RawTensor.ones([1]), requires_grad=False)

    # Topological sort via DFS
    order: list[Tensor] = []
    visited: set[int] = set()

    def _topo_sort(t: Tensor) -> None:
        tid = id(t)
        if tid in visited:
            return
        visited.add(tid)
        if t.grad_fn is not None:
            for inp in t.grad_fn.inputs:
                if inp is not None and inp.requires_grad:
                    _topo_sort(inp)
        order.append(t)

    _topo_sort(tensor)

    # Reverse traversal: compute gradients
    for t in reversed(order):
        if t.grad_fn is None:
            continue

        # Get the gradient flowing into this node
        assert t.grad is not None, "grad not set for node in backward pass"
        grad_output = t.grad._data

        # Call backward on the function
        input_grads = t.grad_fn.backward(grad_output)
        if not isinstance(input_grads, tuple):
            input_grads = (input_grads,)

        # Distribute gradients to inputs
        for inp, g in zip(t.grad_fn.inputs, input_grads):
            if inp is None or not inp.requires_grad or g is None:
                continue
            grad_tensor = Tensor._from_raw(g, requires_grad=False)
            if inp.grad is None:
                inp.grad = grad_tensor
            else:
                # Accumulate gradients
                inp.grad = Tensor._from_raw(
                    raw_add(inp.grad._data, grad_tensor._data),
                    requires_grad=False,
                )
