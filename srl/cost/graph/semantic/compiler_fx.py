"""Read the data dependencies of the FX graph received by a torch.compile backend."""

from __future__ import annotations

import operator

from .model_graph import ModelGraph, OpNode, StateRef, TensorRef


def _value(value):
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        return {"dtype": str(value.dtype).removeprefix("torch."), "shape": list(map(str, value.shape))}
    if isinstance(value, (tuple, list)):
        return [_value(item) for item in value]
    return None


def compiler_graph(module):
    """Capture dependencies including keyword inputs, mutations and module provenance."""
    from torch.fx import Node
    from torch.fx.node import map_arg

    rows = []
    for node in module.graph.nodes:
        schema = getattr(node.target, "_schema", None)
        target = str(node.target)
        if schema is not None:
            target = str(schema.name)
        elif node.target is operator.getitem:
            target = "operator.getitem"
        elif callable(node.target):
            target = getattr(node.target, "__qualname__", str(node.target))
        writes = []
        if schema is None and hasattr(node.target, "default"):
            schema = getattr(node.target.default, "_schema", None)
            if schema is not None:
                target = str(schema.name)
        if node.target is operator.setitem or (node.op == "call_method" and str(node.target).endswith("_")):
            if node.args and isinstance(node.args[0], Node):
                writes.append(node.args[0].name)
        if schema is not None:
            for index, arg in enumerate(schema.arguments):
                if arg.alias_info is not None and arg.alias_info.is_write:
                    value = node.args[index] if index < len(node.args) else node.kwargs.get(arg.name)
                    map_arg(value, lambda n: writes.append(n.name))

        def encode(value):
            if isinstance(value, Node):
                return {"node": value.name}
            if isinstance(value, (tuple, list)):
                return [encode(v) for v in value]
            if isinstance(value, dict):
                return {str(k): encode(v) for k, v in value.items()}
            return value if isinstance(value, (int, float, str, bool, type(None))) else str(value)

        rows.append(
            dict(
                name=node.name,
                op=node.op,
                target=target,
                inputs=[n.name for n in node.all_input_nodes],
                args=encode(node.args),
                kwargs=encode(node.kwargs),
                writes=writes,
                module=[str(path) for path, _ in node.meta.get("nn_module_stack", {}).values()],
                value=_value(node.meta.get("example_value", node.meta.get("val"))),
            )
        )
    return rows


def import_compiler_graph(rows, *, resolve_op=None):
    """Build a semantic graph and reject references outside the recorded program."""
    ops = []
    known = set()
    mutable = {name for row in rows for name in row["writes"]}
    for row in rows:
        name = row["name"]
        if name in known or set(row["inputs"]) - known or set(row["writes"]) - set(row["inputs"]):
            raise ValueError(f"Invalid FX producer or mutation at {name!r}.")
        known.add(name)
        value = row["value"] if isinstance(row["value"], dict) else {}
        family, implicit_reads, implicit_writes = resolve_op(row) if resolve_op else (row["target"], [], [])
        ops.append(
            OpNode(
                name,
                family,
                tuple(TensorRef(i) for i in row["inputs"]),
                state_reads=tuple([StateRef(0, i) for i in row["inputs"] if i in mutable] + implicit_reads),
                state_writes=tuple([StateRef(0, i) for i in dict.fromkeys(row["writes"])] + implicit_writes),
                outputs=(TensorRef(name),),
                dtype=value.get("dtype", "unknown"),
                shape=tuple(value.get("shape", ())),
            )
        )
    if not rows or rows[-1]["op"] != "output":
        raise ValueError("Incomplete compiler graph.")
    return ModelGraph(tuple(ops))
