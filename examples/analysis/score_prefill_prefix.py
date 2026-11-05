"""
Score `ComposedRollout`'s two prefill reductions against `vllm_prefix_bench.py`.

Each measured hit step is one request whose first `P` prompt tokens came from the
prefix cache, so its real attention work is `C * (P + C / 2)`. The ratio against the
same workload's cold step cancels the per-step scheduling overhead and the model's
absolute calibration, which is identical in both modes.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from srl.cost.kernel.database import KernelDatabase
from srl.cost.kernel.model_ops import ModelOps
from srl.cost.rollout.base import RolloutWorkload
from srl.cost.rollout.composed import ComposedRollout


def _median(rows: list[dict], kind: str, length: int, prefix: int, batch: int) -> float:
    return statistics.median(
        row["elapsed_ms"]
        for row in rows
        if row["kind"] == kind
        and row["length"] == length
        and row["prefix"] == prefix
        and row["batch"] == batch
    )


def _workload(prefix: int, chunk: int, batch: int) -> RolloutWorkload:
    length = prefix + chunk
    return RolloutWorkload.from_step(
        float(batch * chunk),
        float(batch * length * length),
        0.0,
        batch,
        float(batch * length),
        batch * chunk * (prefix + chunk / 2),
        batch,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bench", type=Path, default=Path("outputs/analysis/vllm_prefix_bench.json")
    )
    parser.add_argument("--kernel-root", default="outputs/profile/qwen3_8b/kernel_tp1/kernel")
    parser.add_argument("--gpu", default="h20")
    parser.add_argument("--model", default="/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3-8B")
    args = parser.parse_args()

    rows = json.loads(args.bench.read_text())["rows"]
    database = KernelDatabase.from_root(args.kernel_root, gpu=args.gpu, utility_surface="pchip")
    ops = ModelOps.from_checkpoint(args.model, tensor_parallel=1)
    models = {
        mode: ComposedRollout(database, ops, tensor_parallel=1, prefill_attention=mode)
        for mode in ("mean_extent", "chunk_work")
    }

    cases = sorted(
        {(row["length"], row["prefix"], row["batch"])
         for row in rows
         if row["kind"] == "hit"}
    )
    print(
        f"{'L':>6} {'B':>2} {'P':>6} {'C':>5} | {'cold ms':>8} {'hit ms':>8} {'meas r':>6} | "
        f"{'mean r':>6} {'chunk r':>6} | {'mean r%':>8} {'chunk r%':>8} | "
        f"{'mean hit%':>9} {'chunk hit%':>9}"
    )
    hit_errors = {"mean_extent": [], "chunk_work": []}
    cold_errors = {"mean_extent": [], "chunk_work": []}
    for length, prefix, batch in cases:
        chunk = length - prefix
        cold = _median(rows, "cold", length, 0, batch)
        hit = _median(rows, "hit", length, prefix, batch)
        cold_pred = models["mean_extent"].predict(_workload(0, length, batch)) * 1000.0
        cells = []
        for mode in ("mean_extent", "chunk_work"):
            hit_pred = models[mode].predict(_workload(prefix, chunk, batch)) * 1000.0
            ratio_error = (hit_pred / cold_pred - hit / cold) / (hit / cold) * 100.0
            hit_error = (hit_pred - hit) / hit * 100.0
            cells.append((hit_pred / cold_pred, ratio_error, hit_error))
            hit_errors[mode].append(abs(hit_error))
            cold_errors[mode].append(abs((cold_pred - cold) / cold * 100.0))
        print(
            f"{length:6d} {batch:2d} {prefix:6d} {chunk:5d} | "
            f"{cold:8.1f} {hit:8.1f} {hit/cold:6.3f} | "
            f"{cells[0][0]:6.3f} {cells[1][0]:6.3f} | {cells[0][1]:8.1f} {cells[1][1]:8.1f} | "
            f"{cells[0][2]:9.1f} {cells[1][2]:9.1f}"
        )

    def mre(values: list[float]) -> float:
        return sum(values) / len(values)

    print()
    for mode in ("mean_extent", "chunk_work"):
        print(
            f"{mode:5s}: hit-step MRE {mre(hit_errors[mode]):5.1f}%   "
            f"cold-step MRE {mre(cold_errors[mode]):4.1f}%"
        )


if __name__ == "__main__":
    main()
