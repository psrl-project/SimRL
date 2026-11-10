"""
Compose one pure-FSDP training step as a kernel graph.

Each transformer block is its own unit. Its parameters are all-gathered on the communication stream,
its kernels run on the compute stream, and its gradients are reduce-scattered back. The builder emits
nodes in issue order and `TrainingGraph` chains every stream, so overlap between a gather and the
previous block's compute exists only where a node's dependencies leave it free.

Per microbatch the order is the root gather (first microbatch only), the forward of every block, the
loss head, then the backward of every block in reverse followed by the root reduce-scatter. A backward
block replays its forward first under full recompute. The optimizer runs once on the host after the
last communication node.
"""

from __future__ import annotations

import math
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
_SCHEDULE = "fsdp"
# FSDP collectives run on NCCL, not on vLLM's custom all-reduce, which is the query default.
_COLLECTIVE_BACKEND = "nccl"


def _message_bytes(parameters: int, world_size: int, dtype: str) -> int:
    """Return one rank's contribution to a collective over `parameters` elements stored as `dtype`."""
    shard = -(-parameters // world_size)
    return max(shard * dtype_bytes(dtype), 1)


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
        gpus_per_node: int = 8,
        replicate_size: int = 1,
        sequence_parallel: int = 1,
        reshard_after_forward: bool = True,
        packing: str = "thd",
        prefetch_distance: int = 0,
        charge_optimizer: bool = True,
        fixed_plumbing_s: float = 0.0,
        fixed_comm_exposure_s: float = 0.0,
        planner: MicrobatchPlanner | None = None,
    ) -> None:
        """
        Configure the graph shape.

        Args:
            ops (FsdpTrainingOps): Per-block kernel inventory, which also fixes the recompute mode.
            world_size (int): Ranks the parameters are sharded over, which sizes every collective.
            gpus_per_node (int): Ranks that share one node. The node count of every collective is
                ``ceil(world_size / gpus_per_node)``, which selects the intra-node or cross-node table.
            replicate_size (int): Hybrid-sharding groups. Parameters are sharded across
                ``world_size / replicate_size`` ranks and replicated across the groups, so the
                all-gathers and reduce-scatters use the shard group and each gradient is
                additionally all-reduced across the replicas. One is pure FSDP.
            sequence_parallel (int): Ulysses degree. Attention runs with ``heads / sp`` on the global
                sequence, and an all-to-all pair is charged around every attention pass. Degree one
                disables the Ulysses nodes.
            reshard_after_forward (bool): Free each block after its forward, so backward gathers it again.
            packing (str): ``"thd"`` prices true tokens with attention per sequence. ``"bshd"`` prices the
                padded batch.
            prefetch_distance (int): How many blocks ahead a parameter all-gather may run. Zero issues each
                gather only after the previous block's compute, and one lets it overlap that compute.
            charge_optimizer (bool): Whether the step ends with an optimizer node.
            fixed_plumbing_s (float): A trace-measured per-step tensor-staging cost that does
                not scale with tokens, such as the weight and optimizer-state concatenations.
                Zero omits it.
            fixed_comm_exposure_s (float): A trace-measured per-step communication cost that
                the perfect-overlap schedule does not expose, such as the residual
                all-gather and reduce-scatter waits at small token counts. Zero omits it.
            planner (MicrobatchPlanner | None): How `build` groups sequences into microbatches. When absent,
                `build` groups by sequence count, or by token budget if the workload sets one.

        Raises:
            ValueError: If `world_size` or `gpus_per_node` is not positive, `packing` is unknown,
                `ops.layout` differs from `packing`, or `prefetch_distance` is not 0 or 1.
        """
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size!r}.")
        if gpus_per_node <= 0:
            raise ValueError(f"gpus_per_node must be positive, got {gpus_per_node!r}.")
        if replicate_size <= 0:
            raise ValueError(f"replicate_size must be positive, got {replicate_size!r}.")
        if world_size % replicate_size:
            raise ValueError(f"replicate_size {replicate_size!r} must divide world_size {world_size!r}.")
        if sequence_parallel <= 0:
            raise ValueError(f"sequence_parallel must be positive, got {sequence_parallel!r}.")
        if world_size % sequence_parallel:
            raise ValueError(f"sequence_parallel {sequence_parallel!r} must divide world_size {world_size!r}.")
        if sequence_parallel > 1 and (world_size // replicate_size) % sequence_parallel:
            raise ValueError(
                f"sequence_parallel {sequence_parallel!r} must divide the shard group "
                f"{world_size // replicate_size!r}: a Ulysses group cannot span replicas, "
                f"which hold different data."
            )
        if ops.sequence_parallel != sequence_parallel:
            raise ValueError(
                f"The ops sequence_parallel {ops.sequence_parallel!r} must equal the builder's {sequence_parallel!r}."
            )
        if packing not in _PACKING_MODES:
            raise ValueError(f"packing must be one of {_PACKING_MODES}, got {packing!r}.")
        if ops.layout != packing:
            raise ValueError(
                f"The ops layout {ops.layout!r} must equal the packing {packing!r}, because the attention "
                f"queries and the token counts are priced from the same layout."
            )
        if prefetch_distance not in _PREFETCH_DISTANCES:
            raise ValueError(f"prefetch_distance must be one of {_PREFETCH_DISTANCES}, got {prefetch_distance!r}.")
        if fixed_plumbing_s < 0.0:
            raise ValueError(f"fixed_plumbing_s must be non-negative, got {fixed_plumbing_s!r}.")
        if fixed_comm_exposure_s < 0.0:
            raise ValueError(f"fixed_comm_exposure_s must be non-negative, got {fixed_comm_exposure_s!r}.")
        self._ops = ops
        self._world_size = world_size
        self._shard_size = world_size // replicate_size
        self._replicate_size = replicate_size
        self._sequence_parallel = sequence_parallel
        self._nodes = max(1, math.ceil(world_size / gpus_per_node))
        self._reshard = reshard_after_forward
        self._packing = packing
        self._prefetch_distance = prefetch_distance
        self._charge_optimizer = charge_optimizer
        self._fixed_plumbing_s = fixed_plumbing_s
        self._fixed_comm_exposure_s = fixed_comm_exposure_s
        self._planner = planner
        # Full recompute replays the forward once, which adds one phase to every repeated kernel.
        self._replays = 1 if ops.recompute == "full" else 0

    def build(self, workload: TrainingWorkload, parallelism: TrainingParallelism) -> TrainingGraph:
        """
        Plan the critical rank's microbatches and build the step graph.

        A planner given to the constructor decides the grouping. Otherwise a workload token budget groups by
        `TOKEN_BUDGET`, with THD packing each group and BSHD padding it. Without a budget, THD concatenates
        each microbatch with no pad tokens (`PACKED_NO_PAD`) and BSHD pads each to its longest sequence
        (`PAD_TO_MAX`).

        Args:
            workload (TrainingWorkload): The global batch's sequence lengths and micro-batch size. Its
                schedule must be ``"fsdp"`` and its recompute mode must match the ops object.
            parallelism (TrainingParallelism): Mesh to build for. Must be pure data parallel.

        Returns:
            TrainingGraph: The validated step graph.

        Raises:
            ValueError: If the mesh is not pure FSDP over `world_size` ranks, the workload's schedule or
                recompute mode disagrees with this builder, or the batch cannot fill the mesh.
        """
        microbatches = self.plan(workload, parallelism)
        return self.build_microbatches(microbatches, parallelism)

    def plan(
        self,
        workload: TrainingWorkload,
        parallelism: TrainingParallelism,
    ) -> tuple[SequenceStats, ...]:
        """Return the critical rank's microbatch plan for `workload`.

        Public so a memory model can price the same microbatches the graph builds: the
        retained checkpoints scale with the largest one, and two plans that disagree
        would describe two different steps.
        """
        self._check_parallelism(parallelism)
        self._check_workload(workload)
        replicas = parallelism.dp // self._sequence_parallel
        if replicas * self._sequence_parallel != parallelism.dp:
            raise ValueError(
                f"sequence_parallel {self._sequence_parallel!r} does not divide dp "
                f"{parallelism.dp!r}: the mesh is (dp//sp, sp)."
            )
        planned = self._planner_for(workload).plan(
            workload.sequence_lengths,
            replicas,
            micro_batch_size=workload.micro_batch_size,
        )
        if self._sequence_parallel == 1:
            return planned
        # Ulysses splits each sequence across the group, so the rank's model body sees a
        # 1/sp slice while the attention query keeps the global length.
        return tuple(
            SequenceStats.from_lengths(
                [max(1, length // self._sequence_parallel) for length in stats.lengths]
            )
            for stats in planned
        )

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
        if self._fixed_plumbing_s > 0.0:
            last_compute = next((node.name for node in reversed(nodes) if node.stream == Stream.COMPUTE), None)
            nodes.append(
                KernelNode(
                    name="plumbing_fixed",
                    stream=Stream.COMPUTE,
                    phase=Phase.FORWARD,
                    duration_s=self._fixed_plumbing_s,
                    family="elementwise",
                    depends_on=() if last_compute is None else (last_compute,),
                )
            )
        if self._fixed_comm_exposure_s > 0.0:
            nodes.append(
                KernelNode(
                    name="comm_exposure",
                    stream=Stream.COMPUTE,
                    phase=Phase.SYNC,
                    duration_s=self._fixed_comm_exposure_s,
                    family="comm_exposure",
                )
            )
        if self._charge_optimizer:
            total_parameters = block_parameters * self._ops.num_layers + root_parameters
            # The last communication node is the root reduce-scatter, or the first block's when the root is empty.
            last_comm = next((node.name for node in reversed(nodes) if node.stream == Stream.COMM), None)
            depends_on = () if last_comm is None else (last_comm,)
            if self._ops.optimizer_offload:
                # The CPU step issues no kernel of its own, so it is a duration rather than a query.
                nodes.append(
                    KernelNode(
                        name="optimizer",
                        stream=Stream.HOST,
                        phase=Phase.OPTIMIZER,
                        duration_s=self._ops.offload_optimizer_s(total_parameters, self._world_size),
                        family="optimizer",
                        depends_on=depends_on,
                    )
                )
            else:
                nodes.append(
                    KernelNode(
                        name="optimizer",
                        stream=Stream.HOST,
                        phase=Phase.OPTIMIZER,
                        query=self._ops.optimizer_query(total_parameters, self._world_size),
                        family="optimizer",
                        depends_on=depends_on,
                    )
                )
        return TrainingGraph(tuple(nodes))

    def _planner_for(self, workload: TrainingWorkload) -> MicrobatchPlanner:
        """Return the planner that groups `workload` into microbatches."""
        if self._planner is not None:
            return self._planner
        packed = self._packing == "thd"
        if workload.max_tokens_per_microbatch is not None:
            return MicrobatchPlanner(
                BatchingMode.TOKEN_BUDGET,
                max_tokens_per_rank=workload.max_tokens_per_microbatch,
                packed_layout=packed,
            )
        return MicrobatchPlanner(BatchingMode.PACKED_NO_PAD if packed else BatchingMode.PAD_TO_MAX)

    def _check_parallelism(self, parallelism: TrainingParallelism) -> None:
        """Raise unless `parallelism` is pure data parallel over `world_size` ranks."""
        for field in ("tp", "pp", "cp", "ep"):
            if getattr(parallelism, field) != 1:
                raise ValueError(f"FSDP graph supports only {field}=1, got {field}={getattr(parallelism, field)!r}.")
        if parallelism.dp != self._world_size:
            raise ValueError(f"FSDP world_size {self._world_size!r} must equal parallelism.dp {parallelism.dp!r}.")

    def _check_workload(self, workload: TrainingWorkload) -> None:
        """Raise unless `workload` describes the FSDP schedule with this builder's recompute mode."""
        if workload.schedule.lower() != _SCHEDULE:
            raise ValueError(f"FSDP graph needs schedule {_SCHEDULE!r}, got {workload.schedule!r}.")
        if workload.recompute != self._ops.recompute:
            raise ValueError(
                f"Workload recompute {workload.recompute!r} disagrees with the ops recompute {self._ops.recompute!r}."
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
            nodes.append(self._all_gather(gather, block_parameters, (forward_tails[gate],) if gate >= 0 else ()))
            section = self._forward_section(block, shape)
            nodes.extend(self._gated(section, gather))
            forward_tails.append(section[-1].name)
        loss = self._loss_section(shape)
        nodes.extend(loss)
        plumbing = self._plumbing(shape)
        nodes.extend(plumbing)
        self._emit_backward(nodes, shape, block_parameters, root_parameters, plumbing[-1].name)
        stall = self._ops.host_stall_s(shape.lengths)
        if stall > 0.0:
            # Host time the GPU waits out, so it belongs on the compute stream after this
            # microbatch rather than on the optimizer's host stream, which overlaps others.
            nodes.append(
                KernelNode(
                    name=f"host_stall.{shape.suffix}",
                    stream=Stream.COMPUTE,
                    phase=Phase.SYNC,
                    duration_s=stall,
                    family="host_stall",
                )
            )

    def _plumbing(self, shape: _MicrobatchShape) -> list[KernelNode]:
        """Return one tensor-staging aggregate node per HF pointwise kind."""
        return [
            self._compute(
                f"plumbing.{kind}.{shape.suffix}",
                Phase.FORWARD,
                query,
                "elementwise",
                launches * self._ops.num_layers,
            )
            for kind, (query, launches) in enumerate(self._ops.plumbing_queries(shape.tokens))
        ]

    def _emit_backward(
        self,
        nodes: list[KernelNode],
        shape: _MicrobatchShape,
        block_parameters: int,
        root_parameters: int,
        loss_tail: str,
    ) -> None:
        """
        Append the backward of every block in reverse order, then the root reduce-scatter.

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
            scatter = f"block{block}.rs.{shape.suffix}"
            nodes.append(self._reduce_scatter(scatter, block_parameters, section[-1].name))
            if self._replicate_size > 1:
                nodes.append(self._all_reduce(f"block{block}.ar.{shape.suffix}", block_parameters, scatter))
        if root_parameters > 0:
            # The embedding gradient is final only once the first block's backward has run.
            nodes.append(self._reduce_scatter(f"root.rs.{shape.suffix}", root_parameters, backward_tails[0]))
            if self._replicate_size > 1:
                nodes.append(
                    self._all_reduce(f"root.ar.{shape.suffix}", root_parameters, f"root.rs.{shape.suffix}")
                )

    def _forward_section(self, block: int, shape: _MicrobatchShape) -> list[KernelNode]:
        """Return block `block`'s forward kernels."""
        nodes = self._forward_kernels(block, shape, stage="fwd", phase=Phase.FORWARD)
        nodes.extend(self._elementwise(block, shape, stage="fwd", phase=Phase.FORWARD))
        return nodes

    def _backward_section(self, block: int, shape: _MicrobatchShape) -> list[KernelNode]:
        """Return block `block`'s replay, when recomputing, followed by its backward kernels."""
        nodes: list[KernelNode] = []
        if self._replays:
            nodes.extend(self._forward_kernels(block, shape, stage="recompute", phase=Phase.RECOMPUTE))
            nodes.extend(self._elementwise(block, shape, stage="recompute", phase=Phase.RECOMPUTE))
        queries = list(self._ops.backward_gemm_queries(block, shape.tokens))
        attention = self._ops.attention_queries(block, shape.lengths, "backward")
        sp_query = self._ops.all_to_all_query(shape.tokens)
        projections = len(queries) // 2 if queries else 0

        def gemm(index: int, depends_on: tuple[str, ...] = ()) -> str:
            query, multiplier = queries[index]
            name = f"block{block}.bwd.gemm{index}.{shape.suffix}"
            nodes.append(self._compute(name, Phase.BACKWARD, query, "gemm_bwd", multiplier, depends_on=depends_on))
            return name

        if sp_query is not None and attention and projections:
            last: str | None = None
            for index in range(len(queries)):
                if index in (0, projections):
                    continue
                last = gemm(index)
            sp1 = self._all_to_all(
                f"block{block}.bwd.sp1.{shape.suffix}",
                sp_query,
                () if last is None else (last,),
            )
            nodes.append(sp1)
            attention_names: list[str] = []
            for k, (query, repeats) in enumerate(attention):
                name = f"block{block}.bwd.attn{k}.{shape.suffix}"
                nodes.append(self._compute(name, Phase.BACKWARD, query, "attn_bwd", repeats, depends_on=(sp1.name,)))
                attention_names.append(name)
            sp0 = self._all_to_all(
                f"block{block}.bwd.sp0.{shape.suffix}",
                sp_query,
                (attention_names[-1],),
            )
            nodes.append(sp0)
            gemm(0, (sp0.name,))
            gemm(projections, (sp0.name,))
        else:
            for index in range(len(queries)):
                gemm(index)
            for k, (query, repeats) in enumerate(attention):
                name = f"block{block}.bwd.attn{k}.{shape.suffix}"
                nodes.append(self._compute(name, Phase.BACKWARD, query, "attn_bwd", repeats))
        nodes.extend(self._gdn(block, shape, stage="bwd", phase=Phase.BACKWARD))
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
        """Return the forward GEMM, attention and gated delta net nodes, shared by the forward pass and the replay."""
        nodes: list[KernelNode] = []
        queries = list(self._ops.forward_gemm_queries(block, shape.tokens))
        attention = self._ops.attention_queries(block, shape.lengths, "forward")
        sp_query = self._ops.all_to_all_query(shape.tokens)

        def gemm(index: int, depends_on: tuple[str, ...] = ()) -> str:
            query, multiplier = queries[index]
            name = f"block{block}.{stage}.gemm{index}.{shape.suffix}"
            nodes.append(
                self._compute(
                    name,
                    phase,
                    query,
                    "gemm_fwd",
                    self._per_phase(name, multiplier, 1),
                    depends_on=depends_on,
                )
            )
            return name

        if sp_query is not None and attention and queries:
            # The qkv projection feeds the Ulysses scatter, attention runs on the global sequence,
            # and the gather feeds the remaining projections. Every other projection is unchanged.
            first = gemm(0)
            sp0 = self._all_to_all(f"block{block}.{stage}.sp0.{shape.suffix}", sp_query, (first,))
            nodes.append(sp0)
            attention_names: list[str] = []
            for k, (query, repeats) in enumerate(attention):
                name = f"block{block}.{stage}.attn{k}.{shape.suffix}"
                nodes.append(self._compute(name, phase, query, "attn_fwd", repeats, depends_on=(sp0.name,)))
                attention_names.append(name)
            sp1 = self._all_to_all(
                f"block{block}.{stage}.sp1.{shape.suffix}",
                sp_query,
                (attention_names[-1],),
            )
            nodes.append(sp1)
            for index in range(1, len(queries)):
                gemm(index, (sp1.name,) if index == 1 else ())
        else:
            for index in range(len(queries)):
                gemm(index)
            for k, (query, repeats) in enumerate(attention):
                name = f"block{block}.{stage}.attn{k}.{shape.suffix}"
                nodes.append(self._compute(name, phase, query, "attn_fwd", repeats))
        nodes.extend(self._gdn(block, shape, stage=stage, phase=phase))
        return nodes

    def _gdn(
        self,
        block: int,
        shape: _MicrobatchShape,
        *,
        stage: str,
        phase: Phase,
    ) -> list[KernelNode]:
        """Return block `block`'s gated delta net node for a single pass, empty for an attention block."""
        direction = "backward" if phase is Phase.BACKWARD else "forward"
        nodes: list[KernelNode] = []
        for k, (query, multiplier) in enumerate(self._ops.gdn_queries(block, shape.lengths, direction=direction)):
            name = f"block{block}.{stage}.gdn{k}.{shape.suffix}"
            nodes.append(self._compute(name, phase, query, "gdn", multiplier))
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
                for a pointwise or gated delta net kernel. A replay adds one more.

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
    def _compute(
        name: str,
        phase: Phase,
        query: object,
        family: str,
        multiplier: int,
        *,
        depends_on: tuple[str, ...] = (),
    ) -> KernelNode:
        """Return a compute stream node."""
        return KernelNode(
            name=name,
            stream=Stream.COMPUTE,
            phase=phase,
            query=query,
            family=family,
            multiplier=multiplier,
            depends_on=depends_on,
        )

    @staticmethod
    def _all_to_all(
        name: str,
        query: CommQuery,
        depends_on: tuple[str, ...],
    ) -> KernelNode:
        """Return a Ulysses all-to-all node on the communication stream."""
        return KernelNode(
            name=name,
            stream=Stream.COMM,
            phase=Phase.SYNC,
            query=query,
            family="all_to_all",
            depends_on=depends_on,
        )

    def _all_gather(self, name: str, parameters: int, depends_on: tuple[str, ...]) -> KernelNode:
        """Return a parameter all-gather node on the communication stream."""
        return self._collective(
            name,
            "all_gather",
            "ag_param",
            _message_bytes(parameters, self._shard_size, self._ops.dtype),
            self._ops.dtype,
            depends_on,
        )

    def _reduce_scatter(self, name: str, parameters: int, after: str) -> KernelNode:
        """Return a gradient reduce-scatter node that waits for the node `after`."""
        return self._collective(
            name,
            "reduce_scatter",
            "rs_grad",
            _message_bytes(parameters, self._shard_size, self._ops.gradient_dtype),
            self._ops.gradient_dtype,
            (after,),
        )

    def _all_reduce(self, name: str, parameters: int, after: str) -> KernelNode:
        """Return the replica-group gradient all-reduce that follows a block's reduce-scatter."""
        return self._collective(
            name,
            "all_reduce",
            "ar_grad",
            _message_bytes(parameters, 1, self._ops.gradient_dtype),
            self._ops.gradient_dtype,
            (after,),
            world_size=self._replicate_size,
        )

    def _collective(
        self,
        name: str,
        op: str,
        family: str,
        message_bytes: int,
        dtype: str,
        depends_on: tuple[str, ...],
        *,
        world_size: int | None = None,
    ) -> KernelNode:
        """Return a collective over the shard group, or over the replica group when asked.

        A replica all-reduce moves the block's whole gradient, not one shard of it: FSDP
        computes the unsharded gradient locally, syncs it across the replicas, and only
        then reduce-scatters the result inside the shard group.
        """
        group = self._shard_size if world_size is None else world_size
        return KernelNode(
            name=name,
            stream=Stream.COMM,
            phase=Phase.SYNC,
            query=CommQuery(
                op=op,
                world_size=group,
                nodes=self._nodes,
                message_bytes=message_bytes,
                dtype=dtype,
                backend=_COLLECTIVE_BACKEND,
            ),
            family=family,
            depends_on=depends_on,
        )

    @staticmethod
    def _gated(section: list[KernelNode], dependency: str | None) -> list[KernelNode]:
        """Return `section` with its first node waiting for `dependency`."""
        if dependency is None:
            return section
        first = replace(section[0], depends_on=(*section[0].depends_on, dependency))
        return [first, *section[1:]]
