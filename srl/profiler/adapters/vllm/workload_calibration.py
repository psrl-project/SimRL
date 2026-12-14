"""Collect independent vLLM calibration passes on one fixed deployment."""

import argparse
import subprocess
import sys
from pathlib import Path

from srl.cost.graph.evidence import digest, read, save
from srl.cost.rollout.program.calibration import freeze
from srl.cost.rollout.program.capture import bucket, features, inventory, trajectory
from srl.cost.rollout.program.pricing import WorkloadPrices
from srl.cost.rollout.program.replay_pricing import fit_replay
from srl.cost.rollout.program.submission import SubmissionHistory
from srl.cost.rollout.program.validation import score

from .workload_capture import parser


def collect_passes(root, probe, args, rounds, kernel_runs=1, *, scope=(), startup_only=False):
    """Separate worker processes keep CUPTI subscribers and sampler state independent."""
    root.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-m", "srl.profiler.adapters.vllm.workload_capture", *args, "--greedy"]
    runs = {}
    domain = None

    def launch(name, *flags):
        nonlocal domain
        folder = root / name
        with (root / f"{name}.log").open("w") as log:
            subprocess.run([*command, *flags, "--out", str(folder)], check=True, stdout=log, stderr=subprocess.STDOUT)
        record = inventory(folder)
        if domain is not None and domain != record["domain"]:
            raise ValueError(f"Compiler or device deployment changed during {name!r}.")
        domain = record["domain"]
        runs[name] = len(record["calls"])
        manifest = dict(completed=runs, rounds=rounds, domain=domain)
        if scope:
            manifest["scope"] = sorted(set(scope))
        save(root / "passes.json", manifest)

    for stage in ("initial", "primed"):
        launch(stage, "--submission-probe", str(probe), "--submission-pass", stage, "--rounds", str(rounds))
    if startup_only:
        return
    launch("clean")
    select = ["--sample-dispatch", *scope] if scope else []
    if any(r["has_experts"] for r in domain["ranks"]):
        launch("routes", "--sample-routes", *select)
    for i in range(1, kernel_runs):
        launch(f"kernels-{i}", "--sample-kernels", *select)
    launch("kernels", "--sample-kernels", *select)


def validate_passes(root):
    """Check the completed run manifest and actual instrumentation before fitting."""
    manifest = read(root / "passes.json")
    ranks = manifest["domain"]["ranks"]
    roles = {"initial": "submission_probe", "primed": "submission_probe", "clean": None, "kernels": "sampled"}
    if any(r["has_experts"] for r in ranks):
        roles["routes"] = "sampled_routes"
    extra = sum(name.startswith("kernels-") for name in manifest["completed"])
    roles.update({f"kernels-{i}": "sampled" for i in range(1, extra + 1)})
    if set(manifest["completed"]) != set(roles):
        raise ValueError("Incomplete calibration passes.")
    clean = inventory(root / "clean")

    def batches(run):
        return [(c["api"], [r["prompt_digest"] for r in c["requests"]]) for c in run["calls"]]

    for name, role in roles.items():
        record = inventory(root / name)
        probes = {k for k in ("sampled", "sampled_routes", "submission_probe", "outer_trace") if record.get(k)}
        stage = name if role == "submission_probe" else None
        if probes != ({role} if role else set()) or record.get("submission_pass") != stage:
            raise ValueError(f"Invalid instrumentation in {name!r}.")
        if (
            record["domain"] != manifest["domain"]
            or record.get("calibration_waves") != clean.get("calibration_waves")
            or record["sampling"] != clean["sampling"]
            or record["seed"] != clean["seed"]
            or len(record["calls"]) != manifest["completed"][name]
            or batches(record) != batches(clean) * (manifest["rounds"] if stage else 1)
        ):
            raise ValueError(f"Inconsistent deployment, prompts or sampling in {name!r}.")
    kernels = [root / name for name, role in roles.items() if role == "sampled"]
    routes = [root / "routes"] if "routes" in roles else []
    return kernels, routes


def check_scope(model, root, engine_state):
    """Check each requested step in the original process history, including unsampled arrivals."""
    scope = set(model.bank["scope"])
    counts = dict.fromkeys(scope, 0)
    history = SubmissionHistory(engine_state)
    for call in inventory(root)["calls"]:
        for step in trajectory(root / call["folder"], model.body["domain"]).values():
            x = features(step)
            dispatch = bucket(x)
            regime = history.advance(dispatch)
            if dispatch in scope:
                model.estimate(x, regime=regime)
                counts[dispatch] += 1
    if not all(counts.values()):
        raise ValueError("Clean calibration did not exercise every requested dispatch.")
    return counts


def fit_passes(root, *, replay=True):
    """Require attribution and full pricing of the calibration workload before publishing."""
    kernels, routes = validate_passes(root)
    scope = read(root / "passes.json").get("scope", [])
    artifact = freeze(kernels, root / "clean", [root / "initial", root / "primed"], routes, scope=scope)
    body = artifact["body"]
    if body["bank"]["rejected"]:
        raise ValueError(f"Failed kernel attribution: {body['bank']['rejected'][0]}.")
    if replay:
        runs = [root / "initial", root / "primed", root / "clean", *kernels]
        body["replay"] = fit_replay(WorkloadPrices(artifact), runs)
        artifact["sha256"] = digest(body)
    audit = {}
    for state in ("fresh", "initial", "warm"):
        if scope:
            audit[state] = check_scope(WorkloadPrices(artifact), root / "clean", state)
            continue
        result = score(artifact, root / "clean", engine_state=state, submission_support=True)
        if any(c["covered"] != c["steps"] for c in result["calls"]):
            missing = [c["missing"] for c in result["calls"] if c["missing"]]
            raise ValueError(f"Incomplete {state} prices: {missing[:1]}.")
        audit[state] = [
            {k: c[k] for k in ("steps", "covered", "by_dispatch", "submission_support")} for c in result["calls"]
        ]
    save(root / "coverage.json", dict(sha256=artifact["sha256"], states=audit))
    save(root / "prices.json", artifact)
    return artifact


def main(argv):
    p = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="See python -m srl.cost.rollout.program collect --help for deployment and input options.",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--submission-probe", type=Path)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--kernel-runs", type=int, default=1, help="Number of independent kernel capture processes.")
    p.add_argument("--only-dispatch", nargs="+", help="Calibrate just these physical dispatches and release times.")
    p.add_argument("--no-replay-calibration", action="store_true", help="Keep raw FULL replay operator prices.")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--collect-only", action="store_true")
    modes.add_argument("--fit-only", action="store_true")
    modes.add_argument("--startup-only", action="store_true", help="Only collect paired submission processes.")
    a, rest = p.parse_known_args(argv)
    root = a.out.resolve()
    if a.fit_only:
        if rest or a.only_dispatch or a.submission_probe or a.rounds != 2 or a.kernel_runs != 1:
            p.error("--fit-only accepts an existing calibration directory.")
        return fit_passes(root, replay=not a.no_replay_calibration)
    if a.kernel_runs < 1:
        p.error("--kernel-runs must be positive.")
    if a.startup_only and (a.only_dispatch or a.kernel_runs != 1 or a.no_replay_calibration):
        p.error("--startup-only does not collect kernel or replay prices.")
    if not a.submission_probe or a.rounds < 2:
        p.error("Supply --submission-probe and at least two calibration rounds.")
    options = parser().parse_args([*rest, "--out", str(root)])
    if (
        options.sample_kernels
        or options.sample_routes
        or options.submission_pass
        or options.sample_dispatch
    ):
        p.error("The calibration driver manages all instrumentation.")
    collect_passes(
        root, a.submission_probe.resolve(strict=True), rest, a.rounds, a.kernel_runs,
        scope=a.only_dispatch or (), startup_only=a.startup_only,
    )
    if not a.collect_only and not a.startup_only:
        return fit_passes(root, replay=not a.no_replay_calibration)
