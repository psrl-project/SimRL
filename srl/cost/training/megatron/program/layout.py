"""Bind real collator output or simulated sequence lengths to a physical training mesh."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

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


def _align(size: int, multiple: int) -> int:
    return size + (-size % multiple)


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
        tp, dp = config["tp"], config["dp"]
        packing = config["packing"]
        alignment = config.get("alignment", 1)
        if (
            packing not in ("thd", "bshd")
            or not _positive((tp, dp, alignment))
            or config.get("pp", 1) != 1
            or config.get("cp", 1) != 1
            or len(rows) != tp * dp
            or Counter(replicas) != Counter(dict.fromkeys(range(dp), tp))
        ):
            raise ValueError("Training layouts require a complete single stage mesh and a known packing policy.")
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
                    tuple(_align(x, alignment) for x in lengths) if packing == "thd" else (physical[0],) * len(lengths)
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
            padded = _align(max(len(s["ids"]) - 1 for group in groups for s in group), multiple)
            for j, group in enumerate(groups):
                lengths = [len(s["ids"]) - 1 for s in group]
                physical = [_align(x, alignment) for x in lengths] if packed else [padded] * width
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
        cls, workload: TrainingWorkload, mesh: TrainingParallelism, config: dict, replicas: tuple[int, ...]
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
        if workload.checkpoint_policy and workload.checkpoint_policy != CheckpointPolicy(
            config.get("recompute", "none"),
            config.get("recompute_method"),
            config.get("recompute_num_layers"),
            tuple(config.get("recompute_modules", ())),
        ):
            raise ValueError("The requested checkpoint regions do not match the calibrated training program.")
        if workload.rank_layouts:
            rows = []
            for row, replica in zip(workload.rank_layouts, replicas, strict=True):
                if row.pp_rank != 0 or row.tp_rank != replicas[: row.rank].count(replica):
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
        if workload.max_tokens_per_microbatch:
            raise ValueError("Token budget packing requires explicit collator layouts.")
        n = workload.micro_batch_size
        if len(workload.sequence_lengths) % (mesh.dp * n):
            raise ValueError("A partial global microbatch requires explicit collator layouts.")
        alignment = config.get("alignment", 1)
        batches: list[list[dict[str, Any]]] = [[] for _ in range(mesh.dp)]
        for offset in range(0, len(workload.sequence_lengths), mesh.dp * n):
            lengths = workload.sequence_lengths[offset : offset + mesh.dp * n]
            padded = _align(max(lengths), config.get("padding_multiple", alignment))
            for j in range(mesh.dp):
                values = lengths[j * n : (j + 1) * n]
                physical = [_align(x, alignment) for x in values] if config["packing"] == "thd" else [padded] * n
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
