"""Bind a semantic graph's symbolic shapes to the concrete values of one step.

The semantic graph writes symbolic dimensions such as ``("tokens", "hidden")`` so one graph
serves many batch shapes. Binding replaces those names with the numbers a `StepBatch` and the
model config actually produce, and fails loud when a dimension is left unresolved. A consumer
that keeps a concrete shape without a binding would silently conflate two different batch
shapes, which is the bug the design exists to prevent.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache

from .model_graph import ModelGraph


@dataclass(frozen=True)
class Binding:
    """A mapping from symbolic dimension names to concrete values.

    Args:
        dims (dict[str, int]): Symbolic dimension name to concrete value, such as
            ``{"tokens": 16, "hidden": 2560}``.
    """

    dims: dict[str, int]

    def __post_init__(self) -> None:
        for name, value in self.dims.items():
            if not name:
                raise ValueError("Binding dimension name must be a non-empty string.")
            if type(value) is not int or value < 0:
                raise ValueError(f"Binding dimension {name!r} must be non-negative, got {value!r}.")

    def expression(self, dimension: str) -> int:
        """Evaluate a recorded integer tensor dimension without running compiler text."""
        if dimension in self.dims:
            return self.dims[dimension]
        value = _evaluate(_parse(dimension), self.dims)
        if value < 0:
            raise ValueError(f"Negative bound tensor dimension {dimension!r}.")
        return value

    def resolve(self, shape: tuple[str, ...]) -> tuple[int, ...]:
        """Return the concrete shape, raising when a dimension is missing.

        Args:
            shape (tuple[str, ...]): The symbolic shape to resolve.

        Returns:
            tuple[int, ...]: The concrete shape in the same order.

        Raises:
            ValueError: If a symbolic dimension has no value in this binding.
        """
        return tuple(self.expression(dim) for dim in shape)


@lru_cache(maxsize=2048)
def _parse(text: str):
    if not isinstance(text, str) or len(text) > 256:
        raise ValueError("Invalid FX dimension.")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid FX dimension {text!r}.") from exc
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("FX dimension expression is too complex.")
    return tree.body


def _evaluate(node, dims):
    if isinstance(node, ast.Name):
        if node.id not in dims:
            raise ValueError(f"Binding is missing dimensions {[node.id]!r}.")
        return dims[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left, dims)
        right = _evaluate(node.right, dims)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv) and right > 0:
            return left // right
        if isinstance(node.op, ast.Mod) and right > 0:
            return left % right
    raise ValueError("Unsupported FX dimension expression or invalid divisor.")


def bound_shapes(graph: ModelGraph, binding: Binding) -> dict[str, tuple[int, ...]]:
    """Return each op's concrete shape under the binding.

    Args:
        graph (ModelGraph): The semantic graph.
        binding (Binding): The symbolic-to-concrete mapping.

    Returns:
        dict[str, tuple[int, ...]]: Op name to its concrete output shape.
    """
    return {op.name: binding.resolve(op.shape) for op in graph.ops}
