"""Build a Megatron 1F1B training step as a kernel graph.

One stage's work is a serial chain on that stage's compute stream: its share of each
microbatch's kernels in Megatron's issue order. Stage boundaries are `p2p` handoffs on
per-stage communication streams; a stage's next operation waits for the handoff, so the
pipeline bubble is the idle time the scheduler derives rather than a separate formula.

The 1F1B order for stage `s` (0-based) is

    F(0) .. F(warmup-1), B(0), F(warmup), B(1), ..., F(nmb-1), B(nmb-warmup) .. B(nmb-1)

with ``warmup = min(nmb, pp - s)``. A forward of microbatch `m` on stage `s` waits for the
handoff from stage `s-1`; a backward waits for the handoff from stage `s+1`. Full recompute
inserts a replay group immediately before each backward, which is where Megatron issues it.

TP collectives are nodes on the stage's compute stream, not a separate stream: an
all-gather or reduce-scatter blocks the next GEMM, so serializing them is the measurement,
not an approximation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from ....profiler.schema import SequenceStats
from ..graph.nodes import KernelNode, Phase, Stream, TrainingGraph
from ..microbatch import BatchingMode, MicrobatchPlanner
from .ops import MegatronTrainingOps

_Entry = tuple[str, tuple[tuple[Any, int], ...], float]


@dataclass(frozen=True)
class MegatronGraphBuilder:
    """Emit one Megatron step's kernel graph over `pp` pipeline stages.

    Args:
        ops (MegatronTrainingOps): Per-microbatch kernels sharded for this TP/CP degree.
        packing (str): ``"thd"`` (packed behind `cu_seqlens`) or ``"bshd"`` (padded to the
            longest sequence). Qwen3.5 cannot run packed with Megatron's gated-delta-net
            layer, so its cells are BSHD.
        charge_optimizer (bool): Emit the fused Adam node. False leaves the term out
            rather than charging zero silently; the decomposition reports the omission.
    """

    ops: MegatronTrainingOps
    packing: str = "thd"
    charge_optimizer: bool = True

    def build(
        self,
        workload: Any,
        parallelism: Any,
    ) -> TrainingGraph:
        """Plan the workload into microbatches and build the graph."""
        microbatches = MicrobatchPlanner(BatchingMode.PAD_TO_MAX).plan(
            workload.sequence_lengths,
            parallelism.dp,
            micro_batch_size=workload.micro_batch_size,
        )
        return self.build_microbatches(microbatches, parallelism)

    def build_microbatches(
        self,
        microbatches: Sequence[SequenceStats],
        parallelism: Any,
    ) -> TrainingGraph:
        """Build the graph for an already-planned microbatch sequence.

        Args:
            microbatches (Sequence[SequenceStats]): The plan Megatron actually executed.
            parallelism (TrainingParallelism): TP/PP/DP degrees; TP and CP must match
                the ops.

        Returns:
            TrainingGraph: The step's node DAG in per-stream issue order.

        Raises:
            ValueError: If TP or CP disagrees with the ops, if PP is not positive, or if
                the plan is empty.
        """
        if not microbatches:
            raise ValueError("A training step needs at least one microbatch.")
        if parallelism.tp != self.ops.tensor_parallel:
            raise ValueError(
                f"parallelism.tp {parallelism.tp} does not match ops.tensor_parallel "
                f"{self.ops.tensor_parallel}. Construct ops with the same TP degree."
            )
        if parallelism.cp != self.ops.context_parallel:
            raise ValueError(
                f"parallelism.cp {parallelism.cp} does not match ops.context_parallel "
                f"{self.ops.context_parallel}. Construct ops with the same CP degree."
            )
        pp = int(parallelism.pp)
        if pp < 1:
            raise ValueError(f"parallelism.pp must be positive, got {pp}.")
        if self.packing not in ("thd", "bshd"):
            raise ValueError(
                f"packing must be 'thd' or 'bshd', got {self.packing!r}."
            )
        # Both degrees change the step's collectives and neither is priced. Accepting them
        # would silently under-predict: DP adds gradient reduce-scatter/all-gather over the
        # DP group, and EP adds the expert dispatch all-to-all. Refusing names the gap.
        if int(parallelism.dp) > 1:
            raise ValueError(
                f"parallelism.dp {parallelism.dp} is not modelled: the graph prices TP and "
                "pipeline collectives only, so a DP gradient reduction would be missing. "
                "Score DP>1 cells with the fitted model until DP communication is added."
            )
        if int(getattr(parallelism, "ep", 1)) > 1:
            raise ValueError(
                f"parallelism.ep {parallelism.ep} is not modelled: expert dispatch is an "
                "all-to-all this graph does not price."
            )

        full_tokens = self._slot_token_count(microbatches)
        token_count = max(full_tokens // parallelism.cp, 1)
        pack_lengths = self._slot_pack_lengths(microbatches, full_tokens)
        cp_share = 1.0 / parallelism.cp

        handoff = None
        if pp > 1:
            queries = self.ops.pp_comm_queries(token_count, pipeline_parallel=pp)
            handoff = queries[0][0]

        recompute = self.ops.recompute == "full"
        groups: dict[tuple[int, str, int], list[KernelNode]] = {}
        last_forward: dict[tuple[int, int], str] = {}
        last_backward: dict[tuple[int, int], str] = {}

        for stage in range(pp):
            for kind, microbatch in self._issue_order(len(microbatches), pp, stage):
                steps = (
                    [("rec", microbatch), ("bwd", microbatch)]
                    if kind == "bwd" and recompute
                    else [(kind, microbatch)]
                )
                for op_kind, op_microbatch in steps:
                    prefix = f"{op_kind}_{stage}_{op_microbatch}"
                    group: list[KernelNode] = []
                    index = 0
                    for family, queries, scale in self._entries(
                        op_kind,
                        token_count=token_count,
                        pack_lengths=pack_lengths,
                        cp_share=cp_share,
                        stage_share=1.0 / pp,
                        on_last_stage=stage == pp - 1,
                    ):
                        for query, multiplier in queries:
                            group.append(
                                KernelNode(
                                    name=f"{prefix}_{family}_{index}",
                                    stream=Stream("compute", stage),
                                    phase=self._phase(op_kind),
                                    query=query,
                                    family=family,
                                    multiplier=int(multiplier),
                                    scale=scale,
                                )
                            )
                            index += 1
                    if op_kind == "fwd" and self.ops.calibration is not None:
                        # Kernels no family names, at the traced rate. One node per
                        # microbatch on every stage: the calibration is a per-rank rate.
                        layers = self.ops.num_layers / pp
                        group.append(
                            KernelNode(
                                name=f"{prefix}_unmatched_{index}",
                                stream=Stream("compute", stage),
                                phase=Phase.FORWARD,
                                duration_s=self.ops.unmatched_s(token_count, layers),
                                family="unmatched",
                            )
                        )
                        index += 1
                        group.append(
                            KernelNode(
                                name=f"{prefix}_dispatch_{index}",
                                stream=Stream("compute", stage),
                                phase=Phase.FORWARD,
                                duration_s=self.ops.dispatch_s(token_count),
                                family="dispatch",
                            )
                        )
                        index += 1
                        if stage == pp - 1:
                            # The loss gather and its gradient scatter stage tensors a
                            # middle stage does not have.
                            group.append(
                                KernelNode(
                                    name=f"{prefix}_unmatched_last_{index}",
                                    stream=Stream("compute", stage),
                                    phase=Phase.FORWARD,
                                    duration_s=self.ops.last_stage_unmatched_s(
                                        token_count, layers
                                    ),
                                    family="unmatched",
                                )
                            )
                    groups[(stage, op_kind, op_microbatch)] = group
                    if op_kind == "fwd":
                        last_forward[(stage, op_microbatch)] = group[-1].name
                    elif op_kind == "bwd":
                        last_backward[(stage, op_microbatch)] = group[-1].name

        nodes: list[KernelNode] = []
        for stage in range(pp):
            for kind, microbatch in self._issue_order(len(microbatches), pp, stage):
                if kind == "fwd":
                    handoff_name = f"fwd_handoff_{stage}_{microbatch}" if stage > 0 else None
                    if handoff_name is not None:
                        nodes.append(
                            self._handoff_node(
                                name=handoff_name,
                                stage=stage,
                                phase=Phase.FORWARD,
                                query=handoff,
                                depends_on=(last_forward[(stage - 1, microbatch)],),
                            )
                        )
                    group = groups[(stage, "fwd", microbatch)]
                    if handoff_name is not None:
                        group[0] = replace(group[0], depends_on=(handoff_name,))
                    nodes.extend(group)
                    continue

                # A backward step carries the recompute replay inside it: Megatron's
                # CheckpointFunction re-runs the forward when the backward reaches that
                # layer, so the replay waits for the same upstream-gradient handoff. Running
                # it during the fill would shorten the bubble below what a real step pays.
                handoff_name = f"bwd_handoff_{stage}_{microbatch}" if stage < pp - 1 else None
                if handoff_name is not None:
                    nodes.append(
                        self._handoff_node(
                            name=handoff_name,
                            stage=stage,
                            phase=Phase.BACKWARD,
                            query=handoff,
                            depends_on=(last_backward[(stage + 1, microbatch)],),
                        )
                    )
                steps = ["rec", "bwd"] if recompute else ["bwd"]
                for op_kind in steps:
                    group = groups[(stage, op_kind, microbatch)]
                    if handoff_name is not None:
                        group[0] = replace(group[0], depends_on=(handoff_name,))
                    nodes.extend(group)

        if self.charge_optimizer:
            query = self.ops.optimizer_query(pipeline_parallel=pp)
            if query is not None:
                nodes.append(
                    KernelNode(
                        name="optimizer",
                        stream=Stream("host", 0),
                        phase=Phase.OPTIMIZER,
                        query=query,
                        family="optimizer",
                        depends_on=tuple(
                            last_backward[(stage, len(microbatches) - 1)]
                            for stage in range(pp)
                        ),
                    )
                )
        return TrainingGraph(nodes=tuple(nodes))

    @staticmethod
    def _issue_order(nmb: int, pp: int, stage: int) -> tuple[tuple[str, int], ...]:
        """Return one stage's 1F1B issue order."""
        warmup = min(nmb, pp - stage)
        order: list[tuple[str, int]] = [("fwd", mb) for mb in range(warmup)]
        for offset in range(nmb - warmup):
            order.append(("bwd", offset))
            order.append(("fwd", warmup + offset))
        order.extend(("bwd", mb) for mb in range(nmb - warmup, nmb))
        return tuple(order)

    def _entries(
        self,
        kind: str,
        *,
        token_count: int,
        pack_lengths: Sequence[int],
        cp_share: float,
        stage_share: float,
        on_last_stage: bool,
    ) -> tuple[_Entry, ...]:
        """Return one group's `(family, queries, scale)` entries.

        `stage_share` is `1 / pp`: the ops carry layer counts for the whole model, and a
        stage executes its own share of them. Attention additionally divides by `cp` for
        ring attention's per-rank share.
        """
        if kind == "bwd":
            entries: list[_Entry] = [
                ("gemm_bwd", self.ops.backward_gemm_queries(token_count), stage_share),
                ("attn_bwd", self._attention(pack_lengths, "backward"), stage_share * cp_share),
                ("gdn", self.ops.backward_gdn_scan_queries(pack_lengths), stage_share),
                ("elementwise", self.ops.backward_elementwise_queries(token_count), stage_share),
                ("tp_collective", self.ops.backward_tp_comm_queries(token_count), stage_share),
            ]
            if on_last_stage:
                entries.append(
                    ("logits", self.ops.logits_queries(token_count)[1:], self.ops.logits_scale())
                )
            return tuple(entries)

        entries = [
            ("gemm_fwd", self.ops.forward_gemm_queries(token_count), stage_share),
            ("attn_fwd", self._attention(pack_lengths, "forward"), stage_share * cp_share),
            ("gdn", self.ops.forward_gdn_scan_queries(pack_lengths), stage_share),
            ("elementwise", self.ops.forward_elementwise_queries(token_count), stage_share),
            ("tp_collective", self.ops.forward_tp_comm_queries(token_count), stage_share),
        ]
        if kind == "fwd":
            # The traced staging count spans every pass, so the replay group must not
            # charge it again. The loss projection belongs to the forward group; its wgrad
            # is charged with the backward.
            entries.append(("elementwise", self.ops.plumbing_queries(token_count), stage_share))
            if on_last_stage:
                entries.append(
                    ("logits", self.ops.logits_queries(token_count)[:1], self.ops.logits_scale())
                )
        return tuple(entries)

    def _attention(
        self, pack_lengths: Sequence[int], direction: str
    ) -> tuple[tuple[Any, int], ...]:
        """Return attention queries with the layer count folded into the multiplier."""
        return tuple(
            (query, repeats * self.ops.attention_layers)
            for query, repeats in self.ops.attention_queries(
                pack_lengths, direction=direction
            )
        )

    @staticmethod
    def _phase(kind: str) -> Phase:
        return {
            "fwd": Phase.FORWARD,
            "rec": Phase.RECOMPUTE,
            "bwd": Phase.BACKWARD,
        }[kind]

    @staticmethod
    def _handoff_node(
        *,
        name: str,
        stage: int,
        phase: Phase,
        query: Any,
        depends_on: tuple[str, ...],
    ) -> KernelNode:
        if query is None:  # pragma: no cover - guarded by the caller's pp > 1 check
            raise ValueError("A pipeline handoff needs a p2p query.")
        return KernelNode(
            name=name,
            stream=Stream("comm", stage),
            phase=phase,
            query=query,
            family="pp_comm",
            depends_on=depends_on,
        )

    def _slot_token_count(self, microbatches: Sequence[SequenceStats]) -> int:
        """Return the mean tokens per microbatch, on the basis the kernels see.

        THD packs the real lengths, so the basis is `sum_tokens`. BSHD pads every sequence
        to the longest, so the basis is `count * max_tokens`.
        """
        if self.packing == "thd":
            basis = [mb.sum_tokens for mb in microbatches]
        else:
            basis = [mb.count * mb.max_tokens for mb in microbatches]
        return int(sum(basis) / len(basis))

    def _slot_pack_lengths(
        self, microbatches: Sequence[SequenceStats], token_count: int
    ) -> tuple[int, ...]:
        """Return the per-sequence lengths one slot's attention is priced over.

        THD uses the pack's real segments. BSHD repeats the padded length once per
        sequence, so `attention_queries` charges `count` separate `max_tokens` calls:
        that is the measured `batch x THD(seq)` approximation, within 0.87-1.15 of the
        real BSHD kernel across batch 1-4 and 4k-12k tokens.
        """
        reference = microbatches[0]
        if self.packing == "thd":
            basis = reference.sum_tokens
            lengths = reference.lengths or (reference.sum_tokens,)
        else:
            basis = reference.count * reference.max_tokens
            lengths = (reference.max_tokens,) * reference.count
        if basis == token_count:
            return tuple(lengths)
        scale = token_count / basis
        return tuple(max(int(length * scale), 1) for length in lengths)
