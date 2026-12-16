#!/usr/bin/env python
"""Trace a simulation's event order and every telemetry call, for diffing.

The md5 gate says "different"; this says "different starting at event 4812,
where the old run synced instance 1 and the new one staged". That is the
difference between a bisect and a guess, and the single-loop rewrite is the one
change in this refactor that can reorder these at all.

Lives here rather than under `outputs/`, which is gitignored: `gate.sh` depends
on this script, and its precision choice below (`repr`, never a fixed format) is
load-bearing -- a verification tool the gate relies on has to be versioned with
the code it checks.

Usage:
    python examples/analysis/trace_events.py <config-name> <out-dir>

Runs identically on a pinned worktree of an older commit and on the working
tree, so the two traces are comparable: it hooks only the shared queue's pop
and the telemetry object's public calls, never anything the rewrite renames.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from srl.cost.rollout import UnifiedRoofline  # noqa: E402
from srl.cost.training import (  # noqa: E402
    FixedTrainingLatency,
    FixedTrainingMemory,
    TrainingCostModel,
)
from srl.policy.verl import VerlPolicy  # noqa: E402
from srl.simulator import SimConfig, Simulator  # noqa: E402
from srl.workload.agentic import (  # noqa: E402
    AgenticGroup,
    AgenticTrajectory,
    AgenticWorkload,
    ToolTurn,
)
from srl.workload.grouped import GroupedWorkload  # noqa: E402


def _agentic_workload(n_groups: int, group_size: int) -> AgenticWorkload:
    groups = []
    for g in range(n_groups):
        trajectories = []
        for i in range(group_size):
            turns = ()
            if (g + i) % 2 == 0:
                turns = (
                    ToolTurn(tool_tokens=4, tool_latency=0.3 + 0.2 * i, next_gen_len=12),
                    ToolTurn(tool_tokens=2, tool_latency=0.1 * (i + 1), next_gen_len=8),
                )
            trajectories.append(
                AgenticTrajectory(first_gen_len=24 + 6 * i, turns=turns)
            )
        groups.append(
            AgenticGroup(group_id=g, prompt_len=48 + 8 * g, trajectories=tuple(trajectories))
        )
    return AgenticWorkload.from_groups(groups)


CONFIGS = {
    # Agentic: the only shape that exercises parking and tool-call returns.
    "agentic": dict(
        n_versions=3,
        batch_size=2,
        group_size=2,
        ingress_window_groups=4,
        n_instances=3,
        kv_blocks=400,
        block_size=16,
        token_budget=2048,
        agentic=(8, 2),
    ),
    # Plain, KV-tight: preemption and the cross-instance reclaim path.
    "preempt": dict(
        n_versions=3,
        batch_size=2,
        group_size=2,
        ingress_window_groups=4,
        n_instances=2,
        kv_blocks=60,
        block_size=16,
        token_budget=1024,
        max_waiting_after_preempt=1,
        lengths=(220, 180, 260, 140),
    ),
    # Plain, roomy: the common path, many events per training step.
    "plain": dict(
        n_versions=4,
        batch_size=2,
        group_size=2,
        ingress_window_groups=6,
        n_instances=3,
        kv_blocks=800,
        block_size=16,
        token_budget=4096,
        lengths=(120, 90, 150, 70, 200, 60),
    ),
}


def build(name: str) -> Simulator:
    cfg_kwargs = dict(CONFIGS[name])
    agentic = cfg_kwargs.pop("agentic", None)
    lengths = cfg_kwargs.pop("lengths", None)
    if agentic is not None:
        cfg_kwargs["agentic_workload"] = _agentic_workload(*agentic)
    else:
        # Grouped by hand, the way diff_backends does: `SimConfig` checks
        # `group_size` against the workload, so `from_lengths` only fits
        # group_size 1.
        from srl.workload.trace import RequestGroup

        group_size = cfg_kwargs["group_size"]
        prompts = [40 + 10 * i for i in range(len(lengths) * 2)]
        cfg_kwargs["workload"] = GroupedWorkload.from_groups([
            RequestGroup(
                group_id=i,
                prompt_len=prompts[i],
                output_lens=tuple(
                    lengths[(i * group_size + j) % len(lengths)] for j in range(group_size)
                ),
            )
            for i in range(len(prompts))
        ])
    cfg = SimConfig(**cfg_kwargs)
    return Simulator(
        rollout_cost=UnifiedRoofline(F=0.004, W=0.0008, G=0.00008, A_p=0, A_d=2e-7),
        training_cost=TrainingCostModel(FixedTrainingLatency(0.4), FixedTrainingMemory(0)),
        policy=VerlPolicy(staleness_threshold=2.0),
        cfg=cfg,
        backend="native",
    )


def _instance_digest(sim: Simulator) -> str:
    """Committed per-instance state, so a divergence in *state* shows up even
    when the event order happens to match."""
    return "|".join(
        f"{inst.instance_id}:{inst.t_local!r}:{inst.n_waiting}:{inst.n_running}"
        f":{inst.blocks_used()}:{inst.n_step_stats}"
        for inst in sim.instances
    )


def trace(name: str, out: Path) -> None:
    sim = build(name)
    log: list[str] = []
    n = [0]

    def note(kind: str, detail: str) -> None:
        n[0] += 1
        # No sequence number. It used to carry one, which made every diff
        # cascade: removing 16 observations renumbered every line after them
        # and reported a 34-line change as 1792. `diff` already gives the
        # position from the file's own line numbers.
        #
        # `repr`, not a fixed precision. `%.9f` once hid a real divergence: a
        # deadline that moved in the last two digits (float addition is not
        # associative) printed identically at nine decimals, so three traces
        # agreed while the telemetry md5s did not.
        log.append(f"t={sim.t!r} {kind} {detail}")

    # --- the shared queue's pops: the event order itself ---
    import srl.simulator.simulator as simmod

    real_heappop = simmod.heapq.heappop

    def traced_heappop(queue):
        entry = real_heappop(queue)
        t_e, kind, cid = entry
        note("POP", f"t_event={t_e!r} kind={int(kind)} cid={cid} qlen={len(queue)}")
        return entry

    simmod.heapq.heappop = traced_heappop

    # --- every telemetry call, in order, with enough argument shape to tell
    #     two calls apart without depending on internals ---
    tel = sim.telemetry
    for method in (
        "sync", "sync_all", "emit_instance", "emit_instance_all", "emit_gateway",
        "write_request", "write_train", "write_reshape", "flush_rollout_step",
    ):
        real = getattr(tel, method, None)
        if real is None:
            continue

        def wrap(real=real, method=method):
            def f(*args, **kwargs):
                shape = ",".join(
                    [a.__class__.__name__ for a in args]
                    + [f"{k}={v!r}" for k, v in sorted(kwargs.items()) if not hasattr(v, "rid")]
                )
                note("TEL", f"{method}({shape})")
                return real(*args, **kwargs)
            return f

        setattr(tel, method, wrap())

    # --- the three driver decisions whose order the rewrite moves ---
    for attr, label in (
        ("_consume_batch", "CONSUME"),
        ("_publish_weights", "PUBLISH"),
        ("_stage", "STAGE"),
        ("_dispatch_router", "DISPATCH"),
        ("_rollback_rollout_fleet_and_align", "INVALIDATE_FLEET"),
        ("_refresh_agent_proxy_entry", "INVALIDATE_AGENT"),
        ("_seed_events", "SEED"),
        ("_align_rollout_instances", "ALIGN"),
        ("_resume_from_tool_call", "RESUME_TOOL"),
    ):
        real = getattr(sim, attr, None)
        if real is None:
            continue

        def wrap(real=real, label=label):
            def f(*args, **kwargs):
                out_val = real(*args, **kwargs)
                note(label, f"-> {out_val!r}" if out_val is not None else "")
                note("STATE", _instance_digest(sim))
                return out_val
            return f

        setattr(sim, attr, wrap())

    result = sim.run()
    log.append(
        f"RESULT livelocked={result.livelocked} consumed={len(result.consumed)} "
        f"dropped={len(result.dropped)} t={sim.t!r} "
        f"train_version={sim.train_version} n_observations={n[0]}"
    )
    out.write_text("\n".join(log) + "\n")
    print(f"{name}: {n[0]} traced points -> {out}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "outputs" / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(CONFIGS) if which == "all" else [which]
    for name in names:
        trace(name, out_dir / f"{name}.trace")
