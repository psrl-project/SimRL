"""Materialize the physical collator layout consumed by a native training policy."""

from collections import Counter
from itertools import accumulate

from srl.cost.training.layout import MicrobatchLayout


def collate(samples, alignment, pad_token):
    """Build next-token targets and preserve sample boundaries after alignment."""
    if not samples or alignment < 1:
        raise ValueError("Packed training needs samples and positive alignment.")
    lengths, offsets = [], [0]
    data = {k: [] for k in ("tokens", "labels", "loss_mask", "position_ids")}
    for sample in samples:
        ids, mask = sample["input_ids"], sample["loss_mask"]
        if len(ids) != len(mask) or len(ids) < 2:
            raise ValueError("Each target mask must match its unshifted token sequence.")
        n = len(ids) - 1
        pad = -n % alignment
        lengths.append(n)
        offsets.append(offsets[-1] + n + pad)
        data["tokens"].extend([*ids[:-1], *([pad_token] * pad)])
        data["labels"].extend([*ids[1:], *([pad_token] * pad)])
        data["loss_mask"].extend([*mask[1:], *([0] * pad)])
        data["position_ids"].extend(range(n + pad))
    if not any(data["loss_mask"]):
        raise ValueError("The packed microbatch contains no supervised tokens.")
    return MicrobatchLayout.from_packed(lengths, offsets, len(data["tokens"])), data


def prepare(data, plans, rank, deployment):
    import torch

    batches = []
    per_step = []
    packing = deployment["packing"]
    mb = deployment.get("micro_batch_size", 1)
    count = deployment.get("num_microbatches", 1)
    for step, ranks in zip(data["steps"], plans, strict=True):
        layout = ranks[rank]
        if layout["rank"] != rank or len(layout["microbatches"]) != count:
            raise ValueError("Rank layout does not match the declared microbatch schedule.")
        group = step[layout["replica"]]
        if len(group) != count:
            raise ValueError("Dataset and plan disagree on the number of microbatches.")
        checked = []
        for samples, info in zip(group, layout["microbatches"], strict=True):
            lengths = [len(s["ids"]) - 1 for s in samples]
            if (
                [s["id"] for s in samples] != info["samples"]
                or lengths != info["lengths"]
                or not lengths
                or min(lengths) <= 0
                or any(len(s["ids"]) != len(s["mask"]) for s in samples)
            ):
                raise ValueError("The actual supervised samples differ from the planned layout.")
            rows = info["token_rows"]
            if packing == "thd":
                if mb != 1:
                    raise ValueError("A THD pack is one physical batch row.")
                packed, arrays = collate(
                    [{"input_ids": s["ids"], "loss_mask": s["mask"]} for s in samples],
                    deployment["alignment"],
                    data["pad"],
                )
                if packed.token_rows != rows or list(packed.attention_lengths) != info["attention_lengths"]:
                    raise ValueError("Packed attention geometry does not match the plan.")
                arrays = {k: [v] for k, v in arrays.items()}
            elif packing == "bshd":
                if len(samples) != mb or rows % mb or rows // mb < max(lengths):
                    raise ValueError("BSHD batch rows do not match the planned padding.")
                seq = rows // mb
                arrays = {"tokens": [], "labels": [], "loss_mask": [], "position_ids": []}
                for s, n in zip(samples, lengths, strict=True):
                    pad = [data["pad"]] * (seq - n)
                    arrays["tokens"].append(s["ids"][:-1] + pad)
                    arrays["labels"].append(s["ids"][1:] + pad)
                    arrays["loss_mask"].append(s["mask"][1:] + [0] * (seq - n))
                    arrays["position_ids"].append(list(range(seq)))
            else:
                raise ValueError(f"Unsupported training layout {packing!r}.")
            batch = {
                k: torch.tensor(
                    v,
                    device="cuda",
                    dtype=torch.float32 if k == "loss_mask" else torch.long,
                )
                for k, v in arrays.items()
            }
            batch["attention_mask"] = None
            if packing == "thd":
                batch["cu_seqlens"] = torch.tensor(
                    [0, *accumulate(packed.attention_lengths)],
                    device="cuda",
                    dtype=torch.int32,
                )
                batch["max_seqlen"] = max(packed.attention_lengths)
            batches.append(batch)
            tokens = Counter(t for s in samples for t in s["ids"][:-1])
            # A prospective collator can compute the same signature without a GPU.
            if {str(k): v for k, v in tokens.items()} != info["token_histogram"]:
                raise ValueError("The collation token histogram differs from its prospective description.")
            checked.append(info)
        per_step.append(dict(layout, microbatches=checked))
    return batches, per_step
