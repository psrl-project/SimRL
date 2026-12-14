"""Exercise unresolved FX projections without loading a checkpoint or running a model."""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

from srl.cost.graph.evidence import digest, read, save
from srl.cost.rollout.program.compiler_window import device_signature, read_trace


def _signatures(events, count):
    intervals = {
        int(row["name"].split("/")[-1]): (row["ts"], row["ts"] + row["dur"])
        for row in events
        if row.get("name", "").startswith("simrl/projection/") and row.get("ph") == "X"
    }
    if set(intervals) != set(range(count)):
        raise ValueError("Missing isolated projection probe markers.")
    devices = sorted(
        (row for row in events if row.get("cat") in ("kernel", "gpu_memset", "gpu_memcpy")),
        key=lambda row: row["ts"],
    )
    result = []
    for i in range(count):
        start, end = intervals[i]
        launches = []
        for row in devices:
            if not start <= row["ts"] < end:
                continue
            sig = device_signature(row["cat"], row["name"], row["args"])
            kernel = sig[0] == "kernel"
            launches.append(
                [[sig[0], sig[1], list(sig[3]) if kernel else None], math.prod(sig[2]) if kernel else sig[2]]
            )
        if not launches:
            raise ValueError(f"No device activity for projection {i}.")
        result.append(launches)
    return result


def measure(shapes, *, device, repeats=16):
    """Probe distinct local (M, N, K, dtype) calls. Measure outside the instrumented pass."""
    import torch

    if repeats < 3 or not shapes:
        raise ValueError("Supply projections and at least three repetitions.")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    results = []
    with torch.inference_mode():
        for m, n, k, dtype in sorted(set(map(tuple, shapes))):
            if min(m, n, k) <= 0 or dtype not in {"bfloat16", "float16", "float32"}:
                raise ValueError("Invalid projection extent or dtype.")
            options = dict(device=device, dtype=getattr(torch, dtype))
            x = torch.randn((m, k), **options)
            working_set = math.ceil(2 * props.L2_cache_size / (n * k * x.element_size()))
            copies = min(repeats + 7, max(2, working_set))
            if copies * n * k * x.element_size() > torch.cuda.mem_get_info(device)[0] // 2:
                raise ValueError("Insufficient memory for a rotating projection probe.")
            weights = torch.randn((copies, n, k), **options).unbind()
            output = x.new_empty((m, n))

            def run(i, buffers=weights):
                torch.mm(x, buffers[i % copies].t(), out=output)

            for i in range(6):
                run(i)
            events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
            for i in range(repeats):
                events[i].record()
                run(i)
            events[-1].record()
            torch.cuda.synchronize(device)
            times = [events[i].elapsed_time(events[i + 1]) * 1000 for i in range(repeats)]
            with torch.profiler.profile() as profile:
                with torch.profiler.record_function("simrl/projection/0"):
                    run(repeats)
                    torch.cuda.synchronize(device)
            with tempfile.TemporaryDirectory() as folder:
                trace = str(Path(folder) / "projection.json")
                profile.export_chrome_trace(trace)
                launches = _signatures(read_trace(trace), 1)[0]
            results.append(
                dict(shape=[m, n, k, dtype], launches=launches, copies=copies, us=median(times), repeats=repeats)
            )
            del run, weights
    return dict(
        gpu=props.name, uuid=str(props.uuid), torch=str(torch.__version__), cuda=torch.version.cuda, rows=results
    )


def run(plan, *, repeats=16):
    """Deduplicate requested local shapes before allocating or issuing any work."""
    jobs = defaultdict(set)
    for task in plan["tasks"]:
        if task["kind"] == "projection":
            jobs[task["rank"]].add(tuple(task["shape"]))
    if not jobs:
        raise ValueError("No isolated projections in this calibration plan.")
    tables = []
    for rank, shapes in sorted(jobs.items()):
        start = time.perf_counter()
        prices = measure(shapes, device=rank, repeats=repeats)
        tables.append(dict(rank=rank, wall_s=time.perf_counter() - start, **prices))
    body = dict(deployment=plan["deployment"], tables=tables)
    return dict(schema="workload.projections.v1", body=body, sha256=digest(body))


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args(argv)
    data = read(args.plan)
    save(args.out, run(data.get("calibration", data), repeats=args.repeats))
