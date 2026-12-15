"""Offline lifecycle for a prospective Megatron training graph. No CUDA or checkpoint required."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .calibration import first_visits
from .fit import compile_program
from .layout import StepLayout
from .library import TrainingLibrary
from .record import read
from .runtime import TrainingProgram
from .supplement import add_boundaries, fill_probes, price_offload, probe_manifest
from .width import interpolate_width


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    def command(name, help_text, *paths, artifact=True, writes=True):
        p = commands.add_parser(name, help=help_text)
        if artifact:
            p.add_argument("program", type=Path)
        for key in paths:
            p.add_argument(key, type=Path)
        p.add_argument(
            "-o", "--output", type=Path, required=writes, help="New output file. Existing files are protected."
        )
        return p

    p = command(
        "plan",
        "Build prospective rank layouts from tokenized supervised microbatches.",
        "deployment",
        "batches",
        artifact=False,
    )
    p.add_argument(
        "--replicas", type=int, nargs="+", help="Data replica for each global rank. Default is TP contiguous."
    )
    p = command(
        "fit", "Build a program from separate native and clean calibration runs.", "native", "windows", artifact=False
    )
    p.add_argument("--compiler", type=Path, help="Independent torch.compile region capture.")
    for name, description in (
        ("estimate", "Predict a workload or list all missing observations."),
        ("inspect", "Export an execution graph with its scheduled intervals, tensors and critical path."),
    ):
        p = command(name, description, "layouts", writes=False)
        p.add_argument("--track-visits", action="store_true", help="Charge calibrated first visits in input order.")
        p.add_argument("--allow-approximation", action="store_true", help="Allow bounded length extrapolation.")
        if name == "estimate":
            p.add_argument(
                "--explain", action="store_true", help="Also check a representative path with StreamScheduler."
            )
        else:
            p.add_argument("--step", type=int, default=0)
            p.add_argument(
                "--trial", type=int, help="Joint price scenario. Default is the nearest to the expected time."
            )
    command("verify", "Compare a disjoint native witness without using its durations.", "witness", writes=False)
    command("visits", "Add first-shape costs from a separate ordered panel.", "windows")
    command("extend", "Fill requested geometry anchors from independent time windows.", "report", "windows")
    command("probes", "Export the deduplicated operator probe manifest.", "report", writes=False)
    command("fill", "Fill only the missing operations with matching evidence.", "report", "evidence")
    p = command("offload", "Refresh only the CPU and copy prices using native shard probes.")
    p.add_argument("evidence", type=Path, nargs="+")
    p = command("width", "Derive a bracketed rectangular microbatch width.", "upper")
    p.add_argument("width", type=int)
    return parser


def _inspect(library, layouts, args):
    if args.step < 0 or args.step >= len(layouts):
        raise ValueError("Selected step is outside the workload.")
    histories = {}
    for i, rows in enumerate(layouts):
        if i != args.step and not args.track_visits:
            continue
        p = library.select(rows)
        history = histories.setdefault(p.identity, set(p.data.get("visits", {}).get("warmed", ())))
        if args.track_visits:
            step = p.next_step(rows, history, allow_approximation=args.allow_approximation)
        else:
            step = p.lower(rows, allow_approximation=args.allow_approximation)
        if step.requests:
            return dict(complete=False, total_s=None, step=i, requests=list(step.requests))
        if i == args.step:
            trial = args.trial if args.trial is not None else step.estimate(explain=True)["example"]["trial"]
            return dict(complete=True, step=i, **step.inspect(trial))


def execute(args):
    """Keep target layouts separate from all native observations and price updates."""
    action = args.action
    if action == "plan":
        cfg, batches = read(args.deployment), read(args.batches)
        replicas = tuple(
            args.replicas or [j for _ in range(cfg.get("pp", 1)) for j in range(cfg["dp"]) for _ in range(cfg["tp"])]
        )
        layouts = [StepLayout.from_batches(step, cfg, replicas).ranks for step in batches["steps"]]
        if not layouts:
            raise ValueError("No supervised training step in the input.")
        return layouts
    if action == "fit":
        return TrainingProgram(compile_program(args.native, args.windows, args.compiler))
    if action in {"inspect", "estimate"}:
        library = TrainingLibrary.load(args.program)
        layouts = read(args.layouts)
        if action == "inspect":
            return _inspect(library, layouts, args)
        return library.evaluate(
            layouts, explain=args.explain, track_visits=args.track_visits, allow_approximation=args.allow_approximation
        )
    p = TrainingProgram.load(args.program)
    if action == "verify":
        checks = p.verify_structure(args.witness)
        return dict(identity=p.identity, complete=True, checks=checks)
    if action == "visits":
        return first_visits(p, args.windows)
    if action == "offload":
        return price_offload(p, [read(path) for path in args.evidence])
    if action == "width":
        return interpolate_width(p, TrainingProgram.load(args.upper), args.width)
    report = read(args.report)
    gaps = report["requests"]
    if action == "extend":
        return add_boundaries(p, [*gaps, *report.get("recommendations", [])], args.windows)
    if action == "probes":
        return probe_manifest(p, gaps)
    return fill_probes(p, gaps, read(args.evidence))


def main(argv=None):
    """Return a nonzero exit code for any incomplete estimate, even when a gap report was saved."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = execute(args)
        if isinstance(result, TrainingProgram):
            result.save(args.output)
            print(json.dumps(dict(program=result.identity, samples=len(result.samples), path=str(args.output))))
            return 0
        if args.output:
            with args.output.open("x") as stream:
                json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        else:
            print(json.dumps(result, allow_nan=False))
        return 3 if isinstance(result, dict) and not result.get("complete", True) else 0
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
