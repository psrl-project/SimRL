"""Benchmark missing synchronous communication prices on their physical rank groups."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


def run(manifest: dict, samples: int, warmup: int) -> dict | None:
    """Run under torchrun on the same hardware as the frozen program, without a model."""
    import torch
    import torch.distributed as dist

    if samples < 1 or warmup < 0 or not manifest["probes"]:
        raise ValueError("A calibration needs probes and a positive sample count.")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if (
        manifest["world"] != int(os.environ["WORLD_SIZE"])
        or manifest["device"] != torch.cuda.get_device_name()
        or manifest["torch_version"] != torch.__version__
        or manifest["cuda"] != torch.version.cuda
    ):
        raise ValueError("The hardware or runtime differs from the requested calibration.")
    dist.init_process_group("nccl")
    try:
        rank = dist.get_rank()
        answers = {}
        groups = {}
        for item in manifest["probes"]:
            if item["kind"] != "collective":
                raise ValueError("Only synchronous collective probes can run independently of the model here.")
            call = item["call"]
            members = tuple(call["members"])
            if members != tuple(sorted(set(members))) or call["asynchronous"]:
                raise ValueError("A reordered or asynchronous group needs a native probe.")
            if members not in groups:
                groups[members] = dist.new_group(ranks=list(members))
            group = groups[members]
            times = []
            if rank in members:
                shape = item["shape"]
                if any(type(v) is not int or v <= 0 for v in shape):
                    raise ValueError("Expected positive integer extents.")
                dtype = getattr(torch, call["dtype"].removeprefix("torch."))
                x = torch.zeros(shape, device="cuda", dtype=dtype)
                n = len(members)
                op = call["op"]
                reduce = getattr(dist.ReduceOp, call["reduce_op"].split(".")[-1] or "SUM")
                if op == "all_gather_into_tensor":
                    y = x.new_empty((n * shape[0], *shape[1:]))
                elif op == "reduce_scatter_tensor":
                    if shape[0] % n:
                        raise ValueError("The first dimension must divide across participants.")
                    y = x.new_empty((shape[0] // n, *shape[1:]))
                elif op != "all_reduce":
                    raise ValueError(f"Unsupported independent communication {op!r}.")

                def issue():
                    if op == "all_reduce":
                        dist.all_reduce(x, op=reduce, group=group)
                    elif op == "all_gather_into_tensor":
                        dist.all_gather_into_tensor(y, x, group=group)
                    else:
                        dist.reduce_scatter_tensor(y, x, op=reduce, group=group)

                events = [
                    (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                    for _ in range(samples)
                ]
                for _ in range(warmup):
                    issue()
                torch.cuda.synchronize()
                for begin, end in events:
                    begin.record()
                    issue()
                    end.record()
                torch.cuda.synchronize()
                times = [a.elapsed_time(b) * 0.001 for a, b in events]
                if any(not math.isfinite(v) or v <= 0 for v in times):
                    raise ValueError("Invalid measured communication service time.")
            arrays = [None] * manifest["world"]
            dist.all_gather_object(arrays, times)
            answers[item["id"]] = [list(t) for t in zip(*(arrays[r] for r in members), strict=True)]
        return dict(manifest=manifest, samples=answers) if not rank else None
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--warmup", type=int, default=16)
    args = parser.parse_args()
    answer = run(json.loads(args.manifest.read_text()), args.samples, args.warmup)
    if answer:
        with args.output.open("x") as out:
            json.dump(answer, out, allow_nan=False)


if __name__ == "__main__":
    main()
