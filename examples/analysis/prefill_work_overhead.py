"""
Measure what the `work` prefill tier costs, in pricing time and in simulation wall time.

The microbenchmark prices one unique prefill workload per call, so every call pays the
full table lookup. The simulation runs the same workload under both modes, counts the
cost-model calls, and reports wall time and time per call.
"""

from __future__ import annotations

import argparse
import itertools
import os
import random
import statistics
import tempfile
import time
from pathlib import Path

from srl.cost.kernel.database import KernelDatabase
from srl.cost.kernel.model_ops import ModelOps
from srl.cost.rollout.base import RolloutWorkload
from srl.cost.rollout.composed import ComposedRollout
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.psrl import PSRLPolicy
from srl.simulator import SimConfig, Simulator
from srl.telemetry.store import JsonlStore
from srl.workload.grouped import GroupedWorkload
from srl.workload.trace import RequestGroup


def _workloads(count: int, seed: int = 0) -> list[RolloutWorkload]:
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        chunk = rng.choice([256, 512, 1024, 2048, 4096, 8192])
        prefix = rng.choice([0, chunk, 2 * chunk, 4 * chunk, 8 * chunk])
        length = prefix + chunk
        out.append(
            RolloutWorkload.from_step(
                float(chunk),
                float(length * length),
                0.0,
                1,
                float(length),
                chunk * (prefix + chunk / 2),
                1,
            )
        )
    return out


class _Counting:
    """Transparent proxy that times the cost-model work."""

    def __init__(self, inner):
        self._inner = inner
        self.calls = 0
        self.seconds = 0.0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def step_time(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return self._inner.step_time(*args, **kwargs)
        finally:
            self.seconds += time.perf_counter() - start
            self.calls += 1

    def _gemm_comm_sum(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return self._inner._gemm_comm_sum(*args, **kwargs)
        finally:
            self.seconds += time.perf_counter() - start
            self.calls += 1

    def _attention_from_key(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return self._inner._attention_from_key(*args, **kwargs)
        finally:
            self.seconds += time.perf_counter() - start
            self.calls += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=int, default=50_000)
    parser.add_argument("--micro-order", choices=["mean-first", "chunk-first"], default="mean-first")
    parser.add_argument("--kernel-root", default="outputs/profile/qwen3_8b/kernel_tp1/kernel")
    parser.add_argument("--gpu", default="h20")
    parser.add_argument("--model", default="/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3-8B")
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--prompt-length", type=int, default=4096)
    parser.add_argument("--output-length", type=int, default=128)
    parser.add_argument("--n-versions", type=int, default=6)
    parser.add_argument("--instances", type=int, default=4)
    args = parser.parse_args()

    database = KernelDatabase.from_root(args.kernel_root, gpu=args.gpu, utility_surface="pchip")
    ops = ModelOps.from_checkpoint(args.model, tensor_parallel=1)
    models = {
        mode: ComposedRollout(database, ops, tensor_parallel=1, prefill_attention=mode)
        for mode in ("mean_extent", "chunk_work")
    }

    workloads = _workloads(args.calls)
    # Build the interpolation grids before timing: the database memoises them, so
    # whichever model runs first would otherwise pay the construction.
    for model in models.values():
        model.predict(workloads[0])
        model._clear_term_memo()
    timings = {}
    order = ("mean_extent", "chunk_work") if args.micro_order == "mean-first" else ("chunk_work", "mean_extent")
    for mode in order:
        model = models[mode]
        model._clear_term_memo()
        start = time.perf_counter()
        for workload in workloads:
            model.predict(workload)
        elapsed = time.perf_counter() - start
        timings[mode] = elapsed
        print(f"microbenchmark {mode:12s}: {elapsed:.3f}s total, "
              f"{elapsed / len(workloads) * 1e6:.2f} us per unique prefill call")
    print(f"microbenchmark ratio chunk_work/mean_extent: {timings['chunk_work'] / timings['mean_extent']:.3f}")

    groups = [
        RequestGroup(
            group_id=index,
            prompt_len=args.prompt_length,
            output_lens=(args.output_length,) * args.group_size,
        )
        for index in range(args.groups)
    ]
    workload = GroupedWorkload.from_groups(groups)
    rows = []
    for mode, backend in itertools.product(("mean_extent", "chunk_work"), ("native", "cpp")):
        inner = ComposedRollout(database, ops, tensor_parallel=1, prefill_attention=mode)
        cost = _Counting(inner)
        cfg = SimConfig(
            batch_size=args.groups,
            group_size=args.group_size,
            staleness_horizon=1,
            n_versions=args.n_versions,
            workload=workload,
            n_instances=args.instances,
            token_budget=16384,
            kv_blocks=100_000,
            enable_prefix_caching=True,
            telemetry_level="off",
        )
        store = JsonlStore(Path(tempfile.mkdtemp(prefix="overhead-")), overwrite=True)
        sim = Simulator(
            rollout_cost=cost,
            training_cost=TrainingCostModel(FixedTrainingLatency(0.5), FixedTrainingMemory(0)),
            policy=PSRLPolicy(),
            cfg=cfg,
            store=store,
            backend=backend,
        )
        start = time.perf_counter()
        result = sim.run()
        wall = time.perf_counter() - start
        store.close()
        rows.append(
            (mode, backend, wall, cost.calls, cost.seconds, len(inner._attention_memo),
             result.sim_time)
        )
        per_call = f"{cost.seconds / cost.calls * 1e6:7.1f} us/call" if cost.calls else "fast path"
        print(
            f"simulation {mode:5s} {backend:6s}: wall {wall:6.2f}s, "
            f"pricing {cost.seconds:6.3f}s in {cost.calls:7d} calls, {per_call:>15s}, "
            f"{len(inner._attention_memo):6d} attention keys, "
            f"simulated span {result.sim_time:9.2f}s"
        )

    print()
    for backend in ("native", "cpp"):
        mean = next(row for row in rows if row[0] == "mean_extent" and row[1] == backend)
        chunk = next(row for row in rows if row[0] == "chunk_work" and row[1] == backend)
        print(
            f"{backend}: pricing time {mean[4]:.3f}s -> {chunk[4]:.3f}s "
            f"(chunk_work/mean_extent {chunk[4] / mean[4]:.3f}), "
            f"wall {mean[2]:.2f}s -> {chunk[2]:.2f}s, "
            f"simulated span {mean[6]:.2f}s -> {chunk[6]:.2f}s"
        )


if __name__ == "__main__":
    main()
