"""Calibrate, plan and verify compiled inference workloads."""

import argparse
import subprocess
import sys
from pathlib import Path

from srl.cost.graph.evidence import read, save

from .compiled_model import CompiledInference


def run_workload(argv):
    """Replay a real call and automatically capture missing physical topologies."""
    from srl.cost.rollout.workload_cost import score

    # Each collection needs its own process so that the reference engine releases
    # its GPUs and the structural observer cannot influence the reference latency.
    outer = argparse.ArgumentParser(allow_abbrev=False, description=run_workload.__doc__)
    outer.add_argument("--artifact", type=Path, required=True)
    outer.add_argument("--out", type=Path, required=True)
    outer.add_argument("--engine-state", choices=("fresh", "initial"), default="fresh")
    outer.add_argument("--max-structural-passes", type=int, default=2)
    args, rest = outer.parse_known_args(argv)
    if args.max_structural_passes < 0:
        outer.error("Negative structural pass count.")
    root = args.out.resolve()
    child_args = [*rest, "--out", str(root / "reference")]
    if "--sample-kernels" in rest:
        raise ValueError("The workload run command selects kernel sampling automatically.")
    prices = read(args.artifact)
    root.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, "-m", "srl.profiler.adapters.vllm.workload_capture"]
    subprocess.run([*cmd, *child_args], check=True)
    reference = root / "reference"
    direct = score(prices, reference, verify=True, engine_state=args.engine_state)
    save(root / "direct.json", direct)
    result = direct
    witnesses = []
    from .workload_program import SCHEMA

    frozen = prices.get("schema") == SCHEMA or "submission" in prices["body"] or "experts" in prices["body"]["bank"]
    structural_passes = 0 if frozen else args.max_structural_passes
    for index in range(structural_passes):
        missing = sorted(
            {k for call in result["calls"] for k, row in call["by_dispatch"].items() if row.get("missing_graph_steps")}
        )
        if not missing:
            break
        # Sampling already-known early steps can change asynchronous request
        # admission before the missing mixed batch is dispatched.
        folder = root / ("structure" if index == 0 else f"structure-{index + 1}")
        subprocess.run(
            [*cmd, *rest, "--out", str(folder), "--sample-kernels", "--sample-dispatch", *missing], check=True
        )
        witnesses.append(folder)
        result = score(prices, reference, witnesses, verify=True, engine_state=args.engine_state)
    save(root / "results.json", result)
    return result


def main(argv):
    if argv and argv[0] == "workload":
        if argv[1:2] == ["run"]:
            return run_workload(argv[2:])
        if argv[1:2] == ["calibrate"]:
            from srl.profiler.adapters.vllm.workload_calibration import main as calibrate

            return calibrate(argv[2:])
        if argv[1:2] == ["collect"]:
            from srl.profiler.adapters.vllm.workload_capture import collect

            return collect(argv[2:])
        if argv[1:2] == ["probe"]:
            from srl.profiler.adapters.vllm.projection_probe import main as probe

            return probe(argv[2:])
        from .workload_cost import main as workload_main

        return workload_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--capture", type=Path, required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--requests", type=Path, required=True)
    predict.add_argument("--routes", type=Path)
    for sub in commands.choices.values():
        sub.add_argument("--artifact", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "verify":
        from .workload_cost import score

        save(args.out, score(read(args.artifact), args.capture, verify=True))
        return
    model = CompiledInference.from_artifact(args.artifact)
    ms, ranks = model.distributed_step(read(args.requests), read(args.routes) if args.routes else None)
    save(args.out, dict(predicted_ms=ms, predicted_rank_ms=ranks))
