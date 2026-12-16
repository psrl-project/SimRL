"""Calibrate, plan and verify rollout programs."""

import argparse
import subprocess
import sys
from pathlib import Path

from srl.cost.graph.evidence import read, save

from .adapter import RolloutProgram
from .calibration import freeze
from .submission import ENGINE_STATES


def run_workload(argv):
    """Replay a real call and disambiguate physical implementations with structural samples."""
    from .fit import SCHEMA
    from .validation import score

    # Each collection needs its own process so that the reference engine releases
    # its GPUs and the structural observer cannot influence the reference latency.
    outer = argparse.ArgumentParser(allow_abbrev=False, description=run_workload.__doc__)
    outer.add_argument("--artifact", type=Path, required=True)
    outer.add_argument("--out", type=Path, required=True)
    outer.add_argument("--engine-state", choices=("fresh", "initial"), default="fresh")
    outer.add_argument("--allow-approximation", action="store_true")
    outer.add_argument("--max-structural-passes", type=int, default=2)
    args, rest = outer.parse_known_args(argv)
    if args.max_structural_passes < 0:
        outer.error("Negative structural pass count.")
    root = args.out.resolve()
    child_args = [*rest, "--out", str(root / "reference")]
    if "--sample-kernels" in rest:
        raise ValueError("The workload run command selects kernel sampling automatically.")
    prices = read(args.artifact)
    options = {}
    if args.allow_approximation:
        if prices.get("schema") != SCHEMA:
            outer.error("Approximate lowering requires a parameterized rollout program.")
        options["allow_approximation"] = True
    root.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, "-m", "srl.profiler.adapters.vllm.workload_capture"]
    subprocess.run([*cmd, *child_args], check=True)
    reference = root / "reference"
    direct = score(prices, reference, verify=True, engine_state=args.engine_state, **options)
    save(root / "direct.json", direct)
    result = direct
    witnesses = []
    frozen = prices.get("schema") == SCHEMA or "submission" in prices["body"] or "experts" in prices["body"]["bank"]
    structural_passes = 0 if frozen else args.max_structural_passes
    for index in range(structural_passes):
        missing = sorted(
            {
                k for call in result["calls"] for k, row in call["by_dispatch"].items()
                if row.get("ambiguous_implementation_steps")
            }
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


def collect(argv):
    from srl.profiler.adapters.vllm.workload_capture import collect as run

    return run(argv)


def calibrate(argv):
    from srl.profiler.adapters.vllm.workload_calibration import main as run

    return run(argv)


def probe(argv):
    from srl.profiler.adapters.vllm.projection_probe import main as run

    return run(argv)


def main(argv):
    actions = {
        "run": run_workload,
        "collect": collect,
        "calibrate": calibrate,
        "probe": probe,
    }
    if argv and argv[0] in actions:
        return actions[argv[0]](argv[1:])
    from .validation import score

    p = argparse.ArgumentParser(prog="python -m srl.cost.rollout.program", description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    for name in actions:
        cmd.add_parser(name, help=f"See {name} --help for options.")
    for name in ("build", "extend"):
        build = cmd.add_parser(name)
        if name == "extend":
            build.add_argument("--artifact", type=Path, required=True)
        build.add_argument("--calibration", type=Path, nargs="+", required=name == "build", default=[])
        build.add_argument("--projections", type=Path, nargs="+", default=[])
        build.add_argument("--replays", type=Path, nargs="+", default=[])
        build.add_argument("--startups", type=Path, nargs="+", default=[], help="Independent initial/primed pairs.")
    coverage = cmd.add_parser("decode-coverage")
    coverage.add_argument("--artifact", type=Path, required=True)
    coverage.add_argument("--widths", type=int, nargs="+")
    plan = cmd.add_parser("plan")
    inputs = plan.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--steps", type=Path)
    inputs.add_argument("--admissions", type=Path, help="Ordered prompt lengths and optional arrival waves.")
    plan.add_argument("--artifact", type=Path, required=True)
    plan.add_argument("--inspect", action="store_true")
    plan.add_argument("--allow-approximation", action="store_true")
    plan.add_argument("--engine-state", choices=ENGINE_STATES, default="fresh")
    f = cmd.add_parser("fit")
    f.add_argument("--kernels", type=Path, nargs="+", required=True)
    f.add_argument("--routes", type=Path, nargs="+", default=[])
    f.add_argument("--submissions", type=Path, nargs="+", default=[])
    f.add_argument("--clean", type=Path, required=True)
    for name in ("predict", "verify"):
        s = cmd.add_parser(name)
        s.add_argument("--artifact", type=Path, required=True)
        s.add_argument("--allow-approximation", action="store_true")
        if name == "predict":
            inputs = s.add_mutually_exclusive_group(required=True)
            inputs.add_argument("--capture", type=Path)
            inputs.add_argument("--requests", type=Path)
            s.add_argument("--routes", type=Path)
        else:
            s.add_argument("--capture", type=Path, required=True)
        s.add_argument("--engine-state", choices=ENGINE_STATES, default="fresh")
        s.add_argument(
            "--submission-support",
            action="store_true",
            help="Report the independent samples supporting each prefill estimate.",
        )
        s.add_argument("--routing-plan", type=Path, help="Optional per-call and per-step rank expert histograms.")
        s.add_argument("--witness", type=Path, nargs="+")
    for sub in cmd.choices.values():
        sub.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.action == "predict" and a.requests:
        if a.witness or a.routing_plan or a.submission_support or a.engine_state != "fresh":
            p.error("Capture options require --capture.")
        model = RolloutProgram.from_artifact(a.artifact, allow_approximation=a.allow_approximation)
        ms, ranks = model.distributed_step(read(a.requests), read(a.routes) if a.routes else None)
        result = dict(predicted_ms=ms, predicted_rank_ms=ranks)
        if a.allow_approximation:
            result["approximated"] = sorted(model.history.approximated)
        save(a.out, result)
        return
    if a.action == "predict" and a.routes:
        p.error("--routes requires --requests.")
    if a.action == "decode-coverage":
        from .runtime import ParameterizedRolloutProgram

        result = ParameterizedRolloutProgram(read(a.artifact)).decode_coverage(a.widths)
        save(a.out, result)
        return result
    if a.action == "plan":
        from .runtime import ParameterizedRolloutProgram

        program = ParameterizedRolloutProgram(read(a.artifact), allow_approximation=a.allow_approximation)
        if a.admissions:
            result = program.plan_admissions(**read(a.admissions), engine_state=a.engine_state, inspect=a.inspect)
        else:
            result = program.plan(read(a.steps), engine_state=a.engine_state, inspect=a.inspect)
        save(a.out, result)
        return result
    if a.action in ("build", "extend"):
        from .fit import build as build_program
        from .fit import extend

        kwargs = dict(
            roots=a.calibration, projections=map(read, a.projections), replays=a.replays, startups=a.startups
        )
        result = build_program(**kwargs) if a.action == "build" else extend(read(a.artifact), **kwargs)
        save(a.out, result)
        return result
    result = (
        freeze(a.kernels, a.clean, a.submissions, a.routes)
        if a.action == "fit"
        else score(
            read(a.artifact), a.capture, a.witness, a.action == "verify",
            read(a.routing_plan) if a.routing_plan else None,
            submission_support=a.submission_support, engine_state=a.engine_state,
            allow_approximation=a.allow_approximation,
        )
    )
    save(a.out, result)
