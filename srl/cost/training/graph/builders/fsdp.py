"""
Compose one pure-FSDP training step as a kernel graph.

Each transformer block is its own unit. Its parameters are all-gathered on the communication stream,
its kernels run on the compute stream, and its gradients are reduce-scattered back. The builder emits
nodes in issue order and `TrainingGraph` chains every stream, so overlap between a gather and the
previous block's compute exists only where a node's dependencies leave it free.

Per microbatch the order is the root gather (first microbatch only), the forward of every block, the
loss head, then the backward of every block in reverse. A backward block replays its forward first
under full recompute. The optimizer runs once on the host after the last communication node.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from srl.cost.kernel.database import CommQuery
from srl.cost.training.base import TrainingParallelism, TrainingWorkload
from srl.cost.training.fsdp_ops import FsdpTrainingOps
from srl.cost.training.graph.nodes import KernelNode, Phase, Stream, TrainingGraph
from srl.cost.training.inventory import dtype_bytes
from srl.cost.training.microbatch import BatchingMode, MicrobatchPlanner
from srl.profiler.schema import SequenceStats

_PACKING_MODES = ("thd", "bshd")
_PREFETCH_DISTANCES = (0, 1)


def _message_bytes(parameters: int, dtype: str) -> int:
    """Return the collective payload of `parameters` elements stored as `dtype`."""
    return max(parameters * dtype_bytes(dtype), 1)


@dataclass(frozen=True)
class _MicrobatchShape:
    """The token count and per-sequence lengths one microbatch is priced with."""

    suffix: str
    tokens: int
    lengths: tuple[int, ...]


class FsdpGraphBuilder:
    """Build the kernel graph of one FSDP training step on one rank."""

    def __init__(
        self,
        ops: FsdpTrainingOps,
        *,
        world_size: int,
        reshard_after_forward: bool = True,
        packing: str = "thd",
        prefetch_distance: int = 0,
        charge_optimizer: bool = True,
    ) -> None:
        """
        Configure the graph shape.

        Args:
            ops (FsdpTrainingOps): Per-block kernel inventory, which also fixes the recompute mode.
            world_size (int): Ranks the parameters are sharded over, which sizes every collective.
            reshard_after_forward (bool): Free each block after its forward, so backward gathers it again.
            packing (str): ``"thd"`` prices true tokens with attention per sequence. ``"bshd"`` prices the
                padded batch.
            prefetch_distance (int): How many blocks ahead a parameter all-gather may run. Zero issues each
                gather only after the previous block's compute, and one lets it overlap that compute.
            charge_optimizer (bool): Whether the step ends with an optimizer node.

        Raises:
            ValueError: If `world_size` is not positive, `packing` is unknown, or `prefetch_distance` is
                not 0 or 1.
        """
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size!r}.")
        if packing not in _PACKING_MODES:
            raise ValueError(f"packing must be one of {_PACKING_MODES}, got {packing!r}.")
        if prefetch_distance not in _PREFETCH_DISTANCES:
            raise ValueError(f"prefetch_distance must be one of {_PREFETCH_DISTANCES}, got {prefetch_distance!r}.")
        self._ops = ops
        self._world_size = world_size
        self._reshard = reshard_after_forward
        self._packing = packing
        self._prefetch_distance = prefetch_distance
        self._charge_optimizer = charge_optimizer
        # Full recompute replays the forward once, which adds one phase to every repeated kernel.
        self._replays = 1 if ops.recompute == "full" else 0

    def build(self, workload: TrainingWorkload, parallelism: TrainingParallelism) -> TrainingGraph:
        """
        Plan the critical rank's microbatches and build the step graph.

        Args:
            workload (TrainingWorkload): The global batch's sequence lengths and micro-batch size.
            parallelism (TrainingParallelism): Mesh to build for. Must be pure data parallel.

        Returns:
            TrainingGraph: The validated step graph.

        Raises:
            ValueError: If the mesh is not pure FSDP over `world_size` ranks, or the batch cannot fill it.
        """
        self._check_parallelism(parallelism)
        planner = MicrobatchPlanner(
            BatchingMode.PAD_TO_MAX,
            packed_layout=self._packing == "thd",
        )
        microbatches = planner.plan(
            workload.sequence_lengths,
            parallelism.dp,
            micro_batch_size=workload.micro_batch_size,
        )
        return self.build_microbatches(microbatches, parallelism)

    def build_microbatches(
        self,
        microbatches: Sequence[SequenceStats],
        parallelism: TrainingParallelism,
    ) -> TrainingGraph:
        """
        Build the step graph for an explicit microbatch plan.

        Args:
            microbatches (Sequence[SequenceStats]): The critical rank's microbatches in execution order.
            parallelism (TrainingParallelism): Mesh to build for. Must be pure data parallel.

        Returns:
            TrainingGraph: The validated step graph.

        Raises:
            ValueError: If the mesh is not pure FSDP over `world_size` ranks, the plan is empty, or THD
                packing is asked to price a microbatch that carries no per-sequence lengths.
        """
        self._check_parallelism(parallelism)
        if not microbatches:
            raise ValueError("An FSDP graph needs at least one microbatch.")
        block_parameters, root_parameters = self._ops.block_and_root_parameter_counts()
        nodes: list[KernelNode] = []
        for index, stats in enumerate(microbatches):
            self._emit_microbatch(nodes, index, stats, block_parameters, root_parameters)
        if self._charge_optimizer:
            total_parameters = block_parameters * self._ops.num_layers + root_parameters
            last_comm = next((node.name for node in reversed(nodes) if node.stream == Stream.COMM), None)
            nodes.append(
                KernelNode(
                    name="optimizer",
                    stream=Stream.HOST,
                    phase=Phase.OPTIMIZER,
                    query=self._ops.optimizer_query(total_parameters, self._world_size),
                    family="optimizer",
                    depends_on=() if last_comm is None else (last_comm,),
                )
            )
        return TrainingGraph(tuple(nodes))

    def _check_parallelism(self, parallelism: TrainingParallelism) -> None:
        """Raise unless `parallelism` is pure data parallel over `world_size` ranks."""
        for field in ("tp", "pp", "cp"):
            if getattr(parallelism, field) != 1:
                raise ValueError(
                    f"FSDP graph supports only {field}=1, got {field}={getattr(parallelism, field)!r}."
                )
        if parallelism.dp != self._world_size:
            raise ValueError(
                f"FSDP world_size {self._world_size!r} must equal parallelism.dp {parallelism.dp!r}."
            )

    def _shape(self, index: int, stats: SequenceStats) -> _MicrobatchShape:
        """Return the token count and attention lengths `stats` is priced with."""
        suffix = f"mb{index}"
        if self._packing == "bshd":
            return _MicrobatchShape(suffix, stats.count * stats.max_tokens, (stats.max_tokens,) * stats.count)
        if not stats.lengths:
            raise ValueError(f"THD packing needs per-sequence lengths, microbatch {index!r} carries none.")
        return _MicrobatchShape(suffix, stats.sum_tokens, stats.lengths)

    def _emit_microbatch(
        self,
        nodes: list[KernelNode],
        index: int,
        stats: SequenceStats,
        block_parameters: int,
        root_parameters: int,
    ) -> None:
        """Append one microbatch's forward, loss head and backward in issue order."""
        shape = self._shape(index, stats)
        if index == 0 and root_parameters > 0:
            nodes.append(self._all_gather(f"root.ag.{shape.suffix}", root_parameters, ()))
        forward_tails: list[str] = []
        for block in range(self._ops.num_layers):
            gate = block - 1 - self._prefetch_distance
            gather = f"block{block}.ag_fwd.{shape.suffix}"
            nodes.append(
                self._all_gather(gather, block_parameters, (forward_tails[gate],) if gate >= 0 else ())
            )
            section = self._forward_section(block, shape)
            nodes.extend(self._gated(section, gather))
            forward_tails.append(section[-1].name)
        loss = self._loss_section(shape)
        nodes.extend(loss)
        self._emit_backward(nodes, shape, block_parameters, loss[-1].name)

    def _emit_backward(
        self,
        nodes: list[KernelNode],
        shape: _MicrobatchShape,
        block_parameters: int,
        loss_tail: str,
    ) -> None:
        """
        Append the backward of every block in reverse order.

        A backward gather waits for the compute `prefetch_distance` blocks ahead of it, which mirrors the
        forward rule. Gathers are issued ahead of their block's compute so the communication stream sees
        them before the reduce-scatter of the block in flight.
        """
        layers = self._ops.num_layers
        distance = self._prefetch_distance
        backward_tails: dict[int, str] = {}
        gathers: dict[int, str] = {}
        next_gather = layers - 1
        for block in reversed(range(layers)):
            while self._reshard and next_gather >= max(block - distance, 0):
                gate = next_gather + 1 + distance
                tail = loss_tail if gate >= layers else backward_tails[gate]
                name = f"block{next_gather}.ag_bwd.{shape.suffix}"
                nodes.append(self._all_gather(name, block_parameters, (tail,)))
                gathers[next_gather] = name
                next_gather -= 1
            section = self._backward_section(block, shape)
            nodes.extend(self._gated(section, gathers.get(block)))
            backward_tails[block] = section[-1].name
            nodes.append(
                KernelNode(
                    name=f"block{block}.rs.{shape.suffix}",
                    stream=Stream.COMM,
                    phase=Phase.SYNC,
                    query=CommQuery(
                        op="reduce_scatter",
                        world_size=self._world_size,
                        nodes=1,
                        message_bytes=_message_bytes(block_parameters, self._ops.gradient_dtype),
                    ),
                    family="rs_grad",
                    depends_on=(section[-1].name,),
                )
            )

    def _forward_section(self, block: int, shape: _MicrobatchShape) -> list[KernelNode]:
        """Return block `block`'s forward kernels, with the gated delta net as one aggregate node."""
        nodes = self._forward_kernels(block, shape, stage="fwd", phase=Phase.FORWARD)
        # The gated delta net query already folds its forward, replay and backward into one multiplier.
        for query, multiplier in self._ops.gdn_queries(block, shape.lengths):
            nodes.append(
                self._compute(
                    f"block{block}.gdn.{shape.suffix}", Phase.FORWARD, query, "gdn", multiplier
                )
            )
        nodes.extend(self._elementwise(block, shape, stage="fwd", phase=Phase.FORWARD))
        return nodes

    def _backward_section(self, block: int, shape: _MicrobatchShape) -> list[KernelNode]:
        """Return block `block`'s replay, when recomputing, followed by its backward kernels."""
        nodes: list[KernelNode] = []
        if self._replays:
            nodes.extend(self._forward_kernels(block, shape, stage="recompute", phase=Phase.RECOMPUTE))
            nodes.extend(self._elementwise(block, shape, stage="recompute", phase=Phase.RECOMPUTE))
        for k, (query, multiplier) in enumerate(self._ops.backward_gemm_queries(block, shape.tokens)):
            name = f"block{block}.bwd.gemm{k}.{shape.suffix}"
            nodes.append(self._compute(name, Phase.BACKWARD, query, "gemm_bwd", multiplier))
        for k, (query, repeats) in enumerate(self._ops.attention_queries(block, shape.lengths, "backward")):
            name = f"block{block}.bwd.attn{k}.{shape.suffix}"
            nodes.append(self._compute(name, Phase.BACKWARD, query, "attn_bwd", repeats))
        nodes.extend(self._elementwise(block, shape, stage="bwd", phase=Phase.BACKWARD))
        return nodes

    def _forward_kernels(
        self,
        block: int,
        shape: _MicrobatchShape,
        *,
        stage: str,
        phase: Phase,
    ) -> list[KernelNode]:
        """Return the forward GEMM and attention nodes, shared by the forward pass and the replay."""
        nodes: list[KernelNode] = []
        for k, (query, multiplier) in enumerate(self._ops.forward_gemm_queries(block, shape.tokens)):
            name = f"block{block}.{stage}.gemm{k}.{shape.suffix}"
            nodes.append(self._compute(name, phase, query, "gemm_fwd", self._per_phase(name, multiplier, 1)))
        for k, (query, repeats) in enumerate(self._ops.attention_queries(block, shape.lengths, "forward")):
            nodes.append(
                self._compute(f"block{block}.{stage}.attn{k}.{shape.suffix}", phase, query, "attn_fwd", repeats)
            )
        return nodes

    def _elementwise(
        self,
        block: int,
        shape: _MicrobatchShape,
        *,
        stage: str,
        phase: Phase,
    ) -> list[KernelNode]:
        """Return one pointwise node per kernel for a single pass of block `block`."""
        nodes: list[KernelNode] = []
        for k, (query, multiplier) in enumerate(self._ops.elementwise_queries(block, shape.tokens)):
            name = f"block{block}.{stage}.ew{k}.{shape.suffix}"
            nodes.append(self._compute(name, phase, query, "elementwise", self._per_phase(name, multiplier, 2)))
        return nodes

    def _loss_section(self, shape: _MicrobatchShape) -> list[KernelNode]:
        """Return the logits head nodes of one microbatch."""
        return [
            self._compute(f"loss.gemm{k}.{shape.suffix}", Phase.FORWARD, query, "logits", multiplier)
            for k, (query, multiplier) in enumerate(self._ops.logits_queries(shape.tokens))
        ]

    def _per_phase(self, name: str, multiplier: int, base_phases: int) -> int:
        """
        Split an inventory multiplier over the phases the graph emits as separate nodes.

        Args:
            name (str): Node name, for the error message.
            multiplier (int): Per-step multiplier from the inventory.
            base_phases (int): Phases that run without recompute, which is one for a GEMM kernel and two
                for a pointwise kernel. A replay adds one more.

        Returns:
            int: The multiplier each phase's node carries.

        Raises:
            ValueError: If the inventory multiplier does not divide evenly over the emitted phases.
        """
        phases = base_phases + self._replays
        if multiplier % phases != 0:
            raise ValueError(f"Node {name!r} multiplier {multiplier!r} does not split over {phases!r} phases.")
        return multiplier // phases

    @staticmethod
    def _compute(name: str, phase: Phase, query: object, family: str, multiplier: int) -> KernelNode:
        """Return a compute stream node."""
        return KernelNode(
            name=name,
            stream=Stream.COMPUTE,
            phase=phase,
            query=query,
            family=family,
            multiplier=multiplier,
        )

    def _all_gather(self, name: str, parameters: int, depends_on: tuple[str, ...]) -> KernelNode:
        """Return a parameter all-gather node on the communication stream."""
        return KernelNode(
            name=name,
            stream=Stream.COMM,
            phase=Phase.SYNC,
            query=CommQuery(
                op="all_gather",
                world_size=self._world_size,
                nodes=1,
                message_bytes=_message_bytes(parameters, self._ops.dtype),
            ),
            family="ag_param",
            depends_on=depends_on,
        )

    @staticmethod
    def _gated(section: list[KernelNode], dependency: str | None) -> list[KernelNode]:
        """Return `section` with its first node waiting for `dependency`."""
        if dependency is None:
            return section
        first = replace(section[0], depends_on=(*section[0].depends_on, dependency))
        return [first, *section[1:]]
