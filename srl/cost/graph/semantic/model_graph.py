"""The device-agnostic semantic graph of one forward pass.

`ModelGraph` records what the model computes, not how a device executes it: operator
nodes with their tensor inputs and outputs, their persistent-state reads and writes, and
the parameters they touch. A tensor view aliases its base tensor's storage, so a consumer
of a view depends on the producer of the base. A state read depends on the previous write
of the same state, which is how one decode step chains onto the KV cache or the recurrent
state the previous step wrote back.

Shapes are symbolic until a `StepBatch` binds them. The same `ModelGraph` serves many
batch shapes and deployments; the device layer adds stream order, submission and cross-rank
synchronization on top of these edges.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum


class ParallelKind(Enum):
    """How tensor parallelism splits one operator.

    The split decides whether a reduction follows, so it belongs to the operator rather than
    to its name. A row-parallel projection shards the input, each rank holds a partial output,
    and one all-reduce reassembles it. A column-parallel projection shards the output and
    needs no reduce. A replicated operator runs whole on every rank. A local one is a per-rank
    copy that tensor parallelism never touches.
    """

    COLUMN = "column"
    ROW = "row"
    REPLICATED = "replicated"
    LOCAL = "local"

    @property
    def requires_reduce(self) -> bool:
        """Return whether a collective reassembles this operator's output."""
        return self is ParallelKind.ROW


@dataclass(frozen=True)
class TensorRef:
    """A named tensor value in the graph.

    Args:
        name (str): Unique value name.
        storage (str): The storage this value aliases. A view carries its base's
            storage, so two values that share storage share a producer dependency.
            Defaults to the name itself for a value that owns its storage.
    """

    name: str
    storage: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Tensor name must be a non-empty string.")
        if self.storage is None:
            object.__setattr__(self, "storage", self.name)


@dataclass(frozen=True)
class StateRef:
    """A persistent state slot the model reads and writes across steps.

    Args:
        layer (int): The layer that owns this state.
        kind (str): The state family, such as ``"kv"``, ``"conv"`` or ``"recurrent"``.
    """

    layer: int
    kind: str

    def __post_init__(self) -> None:
        if self.layer < 0:
            raise ValueError(f"State layer must be non-negative, got {self.layer!r}.")
        if not self.kind:
            raise ValueError("State kind must be a non-empty string.")


@dataclass(frozen=True)
class OperandRef:
    """A parameter tensor one operator reads.

    Args:
        layer (int): The layer that owns the parameter.
        parameter (str): The parameter name within the layer, such as ``"qkvz.weight"``.
    """

    layer: int
    parameter: str

    def __post_init__(self) -> None:
        if self.layer < 0:
            raise ValueError(f"Operand layer must be non-negative, got {self.layer!r}.")
        if not self.parameter:
            raise ValueError("Operand parameter must be a non-empty string.")


@dataclass(frozen=True)
class OpNode:
    """One operator in the semantic graph.

    Args:
        name (str): Unique node name.
        family (str): The operator family, normalized from the exporter, such as
            ``"matmul"``, ``"rms_norm"``, ``"silu"``, ``"causal_conv"`` or
            ``"recurrent"``.
        inputs (tuple[TensorRef, ...]): Tensor inputs, in positional order.
        state_reads (tuple[StateRef, ...]): Persistent states this op reads.
        state_writes (tuple[StateRef, ...]): Persistent states this op writes.
        operands (tuple[OperandRef, ...]): Parameters this op reads.
        outputs (tuple[TensorRef, ...]): Tensor outputs, in positional order.
        dtype (str): Activation dtype.
        shape (tuple[str, ...]): Symbolic shape of the primary output, one token per
            dimension such as ``("tokens", "hidden")``. Concrete at bind time.
        parallel (ParallelKind): How tensor parallelism splits this op. `LOCAL` means the op
            runs per rank without a reduction, which is the case for the convolution and the
            recurrent core in a hybrid model.
    """

    name: str
    family: str
    inputs: tuple[TensorRef, ...] = ()
    state_reads: tuple[StateRef, ...] = ()
    state_writes: tuple[StateRef, ...] = ()
    operands: tuple[OperandRef, ...] = ()
    outputs: tuple[TensorRef, ...] = ()
    dtype: str = "bfloat16"
    shape: tuple[str, ...] = ()
    parallel: ParallelKind = ParallelKind.LOCAL

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Op name must be a non-empty string.")
        if not self.family:
            raise ValueError("Op family must be a non-empty string.")
        if not isinstance(self.parallel, ParallelKind):
            raise ValueError(f"Op {self.name!r} parallel kind must be a `ParallelKind`, got {self.parallel!r}.")


@dataclass(frozen=True)
class ModelGraph:
    """A validated operator DAG with data and state edges.

    Edges are derived, not stored: a data edge runs from the op that produces a tensor to
    the op that consumes it (matching on the storage a view aliases), and a state edge runs
    from the last write of a state to its next read.

    Args:
        ops (tuple[OpNode, ...]): The operators, in no required order. A topological
            order is derived on demand.
    """

    ops: tuple[OpNode, ...]

    def __post_init__(self) -> None:
        names = [op.name for op in self.ops]
        if len(set(names)) != len(names):
            duplicates = sorted(name for name in set(names) if names.count(name) > 1)
            raise ValueError(f"Model graph op names must be unique, got duplicates: {duplicates}.")

    def by_name(self) -> dict[str, OpNode]:
        """Return the ops keyed by name."""
        return {op.name: op for op in self.ops}

    def producers(self) -> dict[str, str]:
        """Map each storage identity to the op that produced it, by op name.

        A view and its base share a storage, so a consumer of a view resolves to the
        producer of the base.
        """
        produced: dict[str, str] = {}
        for op in self.ops:
            for tensor in op.outputs:
                if tensor.storage in produced:
                    raise ValueError(
                        f"Storage {tensor.storage!r} is produced by both {produced[tensor.storage]!r} and {op.name!r}."
                    )
                produced[tensor.storage] = op.name
        return produced

    def data_dependencies(self) -> dict[str, tuple[str, ...]]:
        """Map each op name to the ops that produce its tensor inputs.

        A view input resolves to the producer of its base storage, so slicing a weight
        still creates the dependency on the projection that wrote it.
        """
        produced = self.producers()
        deps: dict[str, tuple[str, ...]] = {}
        for op in self.ops:
            edges: list[str] = []
            for tensor in op.inputs:
                if tensor.storage in produced:
                    edges.append(produced[tensor.storage])
            deps[op.name] = tuple(dict.fromkeys(edges))
        return deps

    def state_dependencies(self) -> dict[str, tuple[str, ...]]:
        """Map each op name to the ops that last wrote a state this op reads.

        Reads and writes are ordered by the op sequence, so a read depends on the most
        recent preceding write of the same state.
        """
        last_write: dict[StateRef, str] = {}
        deps: dict[str, tuple[str, ...]] = defaultdict(tuple)
        for op in self.ops:
            edges: list[str] = []
            for state in op.state_reads:
                if state in last_write:
                    edges.append(last_write[state])
            deps[op.name] = tuple(dict.fromkeys(edges))
            for state in op.state_writes:
                last_write[state] = op.name
        return dict(deps)

    def topological_order(self) -> tuple[OpNode, ...]:
        """Return the ops with every dependency first, preserving declaration order.

        Ties break on the op's position in `ops` rather than on its name. The physical issue
        order follows this order, and a backend launches independent projections in the order
        the checkpoint declares them, so reordering them would change the replay the price
        was measured against.

        Raises:
            ValueError: If the data or state edges contain a cycle.
        """
        data = self.data_dependencies()
        state = self.state_dependencies()
        position = {op.name: index for index, op in enumerate(self.ops)}
        indegree = {op.name: 0 for op in self.ops}
        dependents: dict[str, list[str]] = {op.name: [] for op in self.ops}
        for op in self.ops:
            for dependency in (*data[op.name], *state[op.name]):
                indegree[op.name] += 1
                dependents[dependency].append(op.name)
        by_name = self.by_name()
        ready = [op.name for op in self.ops if indegree[op.name] == 0]
        ordered: list[OpNode] = []
        while ready:
            name = ready.pop(0)
            ordered.append(by_name[name])
            for dependent in dependents[name]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    ready.append(dependent)
            ready.sort(key=position.__getitem__)
        if len(ordered) != len(self.ops):
            remaining = sorted(name for name, degree in indegree.items() if degree > 0)
            raise ValueError(f"Model graph contains a cycle among: {remaining}.")
        return tuple(ordered)
