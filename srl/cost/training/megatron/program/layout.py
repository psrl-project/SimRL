"""Bind real collator output or simulated sequence lengths to a physical training mesh."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import accumulate, pairwise
from typing import Any

from srl.cost.graph.semantic.bind import align

from ...base import TrainingParallelism, TrainingWorkload
from ...checkpoint import CheckpointPolicy
from ...layout import MicrobatchLayout


def role(index: int, count: int) -> str:
    """Return the accumulation semantics of a forward and backward pair."""
    if not 0 <= index < count:
        raise ValueError("Invalid accumulation index.")
    if count == 1:
        return "single"
    if index == 0:
        return "first"
    return "last" if index == count - 1 else "middle"


def _positive(values) -> bool:
    return all(type(v) is int and v > 0 for v in values)


def _packed_batches(workload, mesh, config):
    """Keep sample order and cut only at whole sequences that also close a TP shard."""
    lengths = workload.sequence_lengths
    budget = workload.max_tokens_per_microbatch
    limit = config["seq_length"] if budget is None else min(budget, config["seq_length"])
    width = workload.micro_batch_size if budget is None else len(lengths)
    alignment = config.get("alignment", 1)
    if not _positive((alignment, limit, width)):
        raise ValueError("THD width, token capacity and alignment must be positive integers.")
    sizes = [align(n, alignment) for n in lengths]
    if max(sizes) > limit:
        raise ValueError(f"A single aligned sequence needs {max(sizes)} rows but the THD limit is {limit}.")
    offsets = list(accumulate(sizes, initial=0))
    edges = [i for i, total in enumerate(offsets) if total % mesh.tp == 0]
    if edges[-1] != len(lengths):
        raise ValueError("The packed step cannot be divided into complete TP shards.")

    def rows(a, b):
        return offsets[edges[b]] - offsets[edges[a]]

    # Greedy cuts give the fewest ordered packs. Split existing packs to fill the last DP round.
    cuts = [0]
    for end in range(1, len(edges)):
        start = cuts[-1]
        if edges[end] - edges[start] > width or rows(start, end) > limit:
            cuts.append(end - 1)
            if edges[end] - edges[end - 1] > width or rows(end - 1, end) > limit:
                raise ValueError("No TP aligned pack fits the configured width and token budget.")
    cuts.append(len(edges) - 1)
    for _ in range((1 - len(cuts)) % mesh.dp):
        options = [(rows(a, b), i) for i, (a, b) in enumerate(pairwise(cuts)) if b - a > 1]
        if not options:
            raise ValueError("Equal DP schedules would require an empty pack or a split sequence.")
        _, i = max(options)
        a, b = cuts[i : i + 2]
        mid = min(range(a + 1, b), key=lambda k: abs(rows(a, k) - rows(k, b)))
        cuts.insert(i + 1, mid)
    batches = [[] for _ in range(mesh.dp)]
    for i, (a, b) in enumerate(pairwise(cuts)):
        start, end = edges[a], edges[b]
        batches[i % mesh.dp].append(
            dict(
                samples=list(range(start, end)),
                lengths=list(lengths[start:end]),
                attention_lengths=sizes[start:end],
                token_rows=rows(a, b),
            )
        )
    return batches


@dataclass(frozen=True)
class StepLayout:
    """All physical ranks in global order, with samples identified before model execution."""

    ranks: tuple[dict, ...]

    @property
    def count(self) -> int:
        return len(self.ranks[0]["microbatches"])

    def column(self, index: int) -> tuple[dict, ...]:
        return tuple(r["microbatches"][index] for r in self.ranks)

    @classmethod
    def bind(cls, rows, config: dict, replicas: tuple[int, ...]) -> StepLayout:
        """Validate physical ownership and normalize records from either collator."""
        tp, dp, pp = config["tp"], config["dp"], config.get("pp", 1)
        packing = config["packing"]
        alignment = config.get("alignment", 1)
        if (
            packing not in ("thd", "bshd")
            or not _positive((tp, dp, pp, alignment))
            or config.get("vpp", 1) not in (1, None)
            or config.get("cp", 1) != 1
            or len(rows) != tp * dp * pp
            or Counter(replicas) != Counter(dict.fromkeys(range(dp), tp * pp))
        ):
            raise ValueError("Training layouts require a complete noninterleaved mesh and a known packing policy.")
        by_replica = {}
        result = []
        counts = set()
        for r, (row, replica) in enumerate(zip(rows, replicas, strict=True)):
            if row["rank"] != r or row["replica"] != replica or row.get("packing", packing) != packing:
                raise ValueError("The physical rank, replica or packing policy differs from the deployment.")
            micros = []
            for source in row.get("microbatches", [row]):
                lengths = tuple(source["lengths"])
                tokens = source["token_rows"]
                physical = tuple(source.get("attention_lengths", [tokens]))
                if not _positive((*lengths, *physical, tokens)):
                    raise ValueError("Each segment and token allocation requires a positive integer.")
                MicrobatchLayout(lengths, physical, tokens)
                expected = (
                    tuple(align(x, alignment) for x in lengths) if packing == "thd" else (physical[0],) * len(lengths)
                )
                if (
                    physical != expected
                    or sum(physical) != tokens
                    or (tokens if packing == "thd" else max(physical)) > config["seq_length"]
                    or tokens % tp
                ):
                    raise ValueError("The physical allocation differs from the padded or packed attention layout.")
                samples = list(source.get("samples", range(len(lengths))))
                if len(samples) != len(lengths):
                    raise ValueError("Each logical sample needs an entry in the layout.")
                micro = dict(
                    samples=samples, lengths=list(lengths), attention_lengths=list(physical), token_rows=tokens
                )
                if "token_histogram" in source:
                    hist = source["token_histogram"]
                    if not _positive(hist.values()) or sum(hist.values()) != sum(lengths):
                        raise ValueError("The input histogram must cover exactly the unpadded tokens.")
                    micro["token_histogram"] = {str(k): v for k, v in hist.items()}
                micros.append(micro)
            if by_replica.setdefault(replica, micros) != micros:
                raise ValueError("Tensor parallel peers must process the same ordered samples and geometry.")
            counts.add(len(micros))
            result.append(dict(rank=r, replica=replica, microbatches=micros))
        if len(counts) != 1 or not all(counts):
            raise ValueError("Every physical rank must own the same positive number of microbatches.")
        return cls(tuple(result))

    @classmethod
    def from_batches(cls, step, config: dict, replicas: tuple[int, ...]) -> StepLayout:
        """Bind pre-tokenized supervised samples with the same layout as the Megatron input adapter."""
        n = config["num_microbatches"]
        width = config["micro_batch_size"]
        if len(step) != config["dp"] or not _positive((n, width)) or any(len(rows) != n for rows in step):
            raise ValueError("The collator needs one microbatch sequence per data replica.")
        alignment = config.get("alignment", 1)
        multiple = config.get("padding_multiple", alignment)
        packed = config["packing"] == "thd"
        if not _positive((alignment, multiple)) or (packed and width != 1):
            raise ValueError("Invalid alignment or physical packed width.")
        batches = [[] for _ in step]
        for i in range(n):
            groups = [replica[i] for replica in step]
            if any(not group or (not packed and len(group) != width) for group in groups):
                raise ValueError("The logical samples disagree with the physical microbatch width.")
            for group in groups:
                if any(len(s["ids"]) <= 1 or len(s["mask"]) != len(s["ids"]) for s in group):
                    raise ValueError("Supervised tokens and loss masks differ.")
            padded = align(max(len(s["ids"]) - 1 for group in groups for s in group), multiple)
            for j, group in enumerate(groups):
                lengths = [len(s["ids"]) - 1 for s in group]
                physical = [align(x, alignment) for x in lengths] if packed else [padded] * width
                batches[j].append(
                    dict(
                        samples=[s["id"] for s in group],
                        lengths=lengths,
                        attention_lengths=physical,
                        token_rows=sum(physical),
                        token_histogram=dict(Counter(str(t) for s in group for t in s["ids"][:-1])),
                    )
                )
        rows = [dict(rank=r, replica=j, microbatches=batches[j]) for r, j in enumerate(replicas)]
        return cls.bind(rows, config, replicas)

    @classmethod
    def from_workload(
        cls,
        workload: TrainingWorkload,
        mesh: TrainingParallelism,
        config: dict,
        replicas: tuple[int, ...],
        *,
        ranks: list[dict] | None = None,
    ) -> StepLayout:
        """Use explicit physical rows if supplied, otherwise bind the simulator's actual selected lengths."""
        if (
            any(getattr(mesh, k) != config.get(k, 1) for k in ("tp", "dp", "ep", "pp", "cp"))
            or workload.schedule.lower() != "1f1b"
            or workload.recompute != config.get("recompute", "none")
            or not (
                workload.optimizer == config["optimizer"]
                or (workload.optimizer == "adam" and config["optimizer"] == "distributed_adam")
            )
        ):
            raise ValueError("The requested training strategy does not match the program.")
        if mesh.pipeline_layout is not None and ranks is not None:
            partition = {d["mesh"].get("stage", 0): len(d["layers"]) for d in ranks}
            if tuple(partition[i] for i in range(mesh.pp)) != tuple(mesh.pipeline_layout):
                raise ValueError("The requested pipeline partition differs from the deployed stages.")
        if workload.checkpoint_policy and workload.checkpoint_policy != CheckpointPolicy(
            config.get("recompute", "none"),
            config.get("recompute_method"),
            config.get("recompute_num_layers"),
            tuple(config.get("recompute_modules", ())),
        ):
            raise ValueError("The requested checkpoint regions do not match the calibrated training program.")
        if workload.rank_layouts:
            rows = []
            if mesh.pp > 1 and not ranks:
                raise ValueError("Explicit pipeline coordinates require the deployed process groups.")
            for r, (row, replica) in enumerate(zip(workload.rank_layouts, replicas, strict=True)):
                physical = ranks[r]["mesh"] if ranks else {}
                stage = physical.get("stage", 0)
                lane = physical["tp"].index(r) if physical else replicas[:r].count(replica)
                if row.rank != r or row.pp_rank != stage or row.tp_rank != lane:
                    raise ValueError("The explicit training layout has an invalid parallel coordinate.")
                rows.append(
                    dict(
                        rank=row.rank,
                        replica=replica,
                        packing=row.packing,
                        microbatches=[vars(m) for m in row.microbatches],
                    )
                )
            return cls.bind(rows, config, replicas)
        if config["packing"] == "thd":
            batches = _packed_batches(workload, mesh, config)
            return cls.bind(
                [dict(rank=r, replica=j, microbatches=batches[j]) for r, j in enumerate(replicas)], config, replicas
            )
        if workload.max_tokens_per_microbatch:
            raise ValueError("Token budget packing requires THD or explicit collator layouts.")
        n = workload.micro_batch_size
        if len(workload.sequence_lengths) % (mesh.dp * n):
            raise ValueError("A partial global microbatch requires explicit collator layouts.")
        alignment = config.get("alignment", 1)
        batches: list[list[dict[str, Any]]] = [[] for _ in range(mesh.dp)]
        for offset in range(0, len(workload.sequence_lengths), mesh.dp * n):
            lengths = workload.sequence_lengths[offset : offset + mesh.dp * n]
            padded = align(max(lengths), config.get("padding_multiple", alignment))
            if padded > config["seq_length"]:
                raise ValueError(
                    f"A single padded sequence needs {padded} rows but the BSHD limit is {config['seq_length']}. "
                    "Select a training deployment with a longer context."
                )
            for j in range(mesh.dp):
                values = lengths[j * n : (j + 1) * n]
                physical = [padded] * n
                start = offset + j * n
                batches[j].append(
                    dict(
                        samples=list(range(start, start + n)),
                        lengths=list(values),
                        attention_lengths=physical,
                        token_rows=sum(physical),
                    )
                )
        return cls.bind(
            [dict(rank=r, replica=j, microbatches=batches[j]) for r, j in enumerate(replicas)], config, replicas
        )
