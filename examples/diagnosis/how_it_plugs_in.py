"""Watch a probe and a reader get plugged in, step by step, with every change printed.

Nothing here is a mock. It builds a small real simulation, writes a probe file and a reader file into
a temporary scratch directory, and prints what changed in the program after each step.

Usage:
    python examples/diagnosis/how_it_plugs_in.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from srl._discovery import import_plugin_files
from srl.cost.rollout.roofline import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.diagnosis.readers import READER_REGISTRY, build_context, run_readers
from srl.policy.verl import VerlPolicy
from srl.simulator.config import SimConfig
from srl.simulator.simulator import Simulator
from srl.telemetry import JsonlStore
from srl.telemetry.probe import PROBE_REGISTRY, attach_probes, build_probe
from srl.workload.grouped import GroupedWorkload
from srl.workload.trace import RequestGroup

PROBE_SOURCE = """
from srl.telemetry.probe import Probe, register_probe


@register_probe("demo_probe")
class DemoProbe(Probe):
    events = ("publish_weights",)

    def sample(self, event, snapshot, emit):
        in_flight = len(snapshot.inflight())
        print(f"  [probe]    sees train_version={snapshot.train_version}, requests in flight={in_flight}")
        emit(train_version=snapshot.train_version, in_flight=in_flight)
"""

READER_SOURCE = """
from srl.diagnosis.readers import Reader, register_reader


@register_reader("demo_reader")
class DemoReader(Reader):
    keys = ("finished_per_instance",)
    requires = ("request",)

    def read(self, ctx):
        counts = {}
        for record in ctx.store.iter("request"):
            if record["event"] == "complete":
                counts[record["instance_id"]] = counts.get(record["instance_id"], 0) + 1
        return {"finished_per_instance": counts}
"""

READER_THAT_NEEDS_A_MISSING_STREAM = """
from srl.diagnosis.readers import Reader, register_reader


@register_reader("demo_needs_missing")
class DemoNeedsMissing(Reader):
    keys = ("never_produced",)
    requires = ("no_such_stream",)

    def read(self, ctx):
        return {"never_produced": 1}
"""


def build_simulation(trace_dir: Path) -> Simulator:
    groups = [RequestGroup(group_id=g, prompt_len=64, output_lens=(100, 100)) for g in range(8)]
    cfg = SimConfig(
        batch_size=2,
        group_size=2,
        staleness_horizon=1,
        n_versions=2,
        n_instances=2,
        kv_blocks=400,
        block_size=16,
        token_budget=2048,
        workload=GroupedWorkload.from_groups(groups),
        log_telemetry=True,
        log_instance_detail=True,
    )
    return Simulator(
        rollout_cost=UnifiedRoofline(F=0.01, G=1e-4, A_d=1e-6),
        training_cost=TrainingCostModel(FixedTrainingLatency(0.5), FixedTrainingMemory(0)),
        policy=VerlPolicy(staleness_threshold=2.0),
        cfg=cfg,
        store=JsonlStore(trace_dir, overwrite=True),
        backend="native",
    )


def heading(text: str) -> None:
    print(f"\n=== {text}")


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="plugs_in_"))
    scratch = work / "scratch"
    (scratch / "probes").mkdir(parents=True)
    (scratch / "readers").mkdir(parents=True)

    heading("PROBE, step 1: the simulation, before any probe")
    sim = build_simulation(work / "trace")
    class_method_before = Simulator.__dict__["_publish_weights"]
    print("Does this one simulation object carry its own _publish_weights?", "_publish_weights" in vars(sim))
    print("Registered probes:", sorted(PROBE_REGISTRY))

    heading("PROBE, step 2: drop a file into the scratch directory, then load the directory")
    (scratch / "probes" / "demo_probe.py").write_text(PROBE_SOURCE)
    loaded = import_plugin_files(scratch / "probes", "demo.probes")
    print("Files imported:", loaded)
    print("Registered probes:", sorted(PROBE_REGISTRY))

    heading("PROBE, step 3: attach it to the simulation")
    original = sim._publish_weights

    def show_the_original_running(*args, **kwargs):
        print(f"  [original] _publish_weights starts, train_version={sim.train_version}")
        result = original(*args, **kwargs)
        print(f"  [original] _publish_weights ends,   train_version={sim.train_version}")
        return result

    sim._publish_weights = show_the_original_running
    attach_probes(sim, [build_probe("demo_probe")])
    print("Does this one simulation object carry its own _publish_weights now?", "_publish_weights" in vars(sim))
    print("Is the Simulator class itself unchanged?", Simulator.__dict__["_publish_weights"] is class_method_before)
    print(
        "Does a second, unprobed simulation still use the original?",
        "_publish_weights" not in vars(build_simulation(work / "other")),
    )

    heading("PROBE, step 4: run it. Order of events at each publish:")
    result = sim.run()
    print(f"\nFinished {result.versions_done} training steps.")
    print("Records the probe wrote to probe/demo_probe.jsonl:")
    for line in (work / "trace" / "probe" / "demo_probe.jsonl").read_text().splitlines():
        print("  ", json.loads(line))

    heading("READER, step 1: before any reader file")
    print("Registered readers:", sorted(READER_REGISTRY))

    heading("READER, step 2: drop two files into the scratch directory, then load it")
    (scratch / "readers" / "demo_reader.py").write_text(READER_SOURCE)
    (scratch / "readers" / "demo_needs_missing.py").write_text(READER_THAT_NEEDS_A_MISSING_STREAM)
    print("Files imported:", import_plugin_files(scratch / "readers", "demo.readers"))
    print("Registered readers:", sorted(READER_REGISTRY))

    heading("READER, step 3: run them on the finished run's log files")
    ctx = build_context(
        JsonlStore(work / "trace"),
        rollout_cost=sim.rollout_cost,
        tp_by_instance={inst.instance_id: inst.tp for inst in sim.instances},
        block_size=16,
        staleness_horizon=1,
    )
    run = run_readers(ctx, ["demo_reader", "demo_needs_missing"])
    print("Ran:    ", run.ran)
    print("Skipped:", run.skipped)
    print("What demo_reader added to the diagnosis:", run.sections)
    print(f"\nEverything this script wrote is under {work}")


if __name__ == "__main__":
    main()
