"""Replay the four stages against the pinned simulator and record what the loop
did, decision by decision.

The keyframes are rendered from these traces, so what they show is what the
simulator executed rather than a storyboard. `srl/` and the simulator sources
are never modified: the pinned commit is exported into the git-ignored
`docs/figures/.pinned/`, and the instrumentation is a `Simulator` subclass,
per-object wrappers on the queue participants, and a forwarding shim around the
simulator module's `heapq`, all removed afterwards. The script does rewrite
`traces/`: running it overwrites the four tracked `stage-*.json` files with
what this run recorded.

Each stage adds exactly one kind of event-queue participant:

- 1: one rollout instance (chunked prefill, decode, KV, preemption).
- 2: two instances and the router (the shared queue, speculation and rollback).
- 3: plus the training system (a deadline that is itself a queue entry).
- 4: plus the agent proxy (a turn parking for a tool call).

Run `python replay_stages.py` to write `traces/stage-*.json`, or
`python replay_stages.py 4` to record one stage only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import common  # noqa: E402
import trace_query as Q  # noqa: E402

PINNED, EXTENSION = common.pin()

import srl.simulator.simulator as simmod  # noqa: E402
from srl.component.rollout.engine import ComponentKind  # noqa: E402
from srl.cost.rollout.roofline import UnifiedRoofline  # noqa: E402
from srl.cost.training.base import TrainingCostModel  # noqa: E402
from srl.cost.training.fixed import FixedTrainingLatency, FixedTrainingMemory  # noqa: E402
from srl.policy.verl import VerlPolicy  # noqa: E402
from srl.simulator.config import SimConfig  # noqa: E402
from srl.workload.agentic import AgenticGroup, AgenticTrajectory, AgenticWorkload, ToolTurn  # noqa: E402
from srl.workload.grouped import GroupedWorkload  # noqa: E402

# Every scenario below was chosen by probing for the phenomenon it has to teach,
# and `verify()` re-checks that phenomenon on every run. A scenario that stops
# preempting, or stops parking, fails the script rather than quietly drawing a
# picture of something that did not happen.
STAGES = {
    1: dict(
        title="one rollout instance",
        # Prompt 12 against a budget of 8, so prefill must chunk. Ten blocks of 4
        # with two concurrent sequences, so the pool really overflows once.
        cfg=dict(n_instances=1, batch_size=3, group_size=1, n_versions=1,
                 token_budget=8, kv_blocks=10, block_size=4,
                 max_concurrent_seqs_per_instance=2, enable_prefix_caching=True,
                 ingress_window_groups=5),
        lengths=([12], [8, 14, 9, 11, 7]),
        wants=dict(chunked_prefill=True, preemptions=1, victim_hits_own_blocks=True),
    ),
    2: dict(
        title="two instances and the router",
        # The example the fleet keyframes narrate, strictly: a block holds 4
        # tokens and a pool 8 blocks. Prompt and target tokens per request:
        # r0 8 + 5, r1 8 + 12, r2 4 + 5, r3 6 + 10, r4 8 + 3.
        # The router fills each instance to its cap of two, r0 and r2 on
        # instance 0 and r1 and r3 on instance 1, and holds r4. Instance 0's two
        # requests are short and finish together, the earliest event. Instance
        # 1's two grow into a full pool, so the step after t = 9 would need a
        # ninth block and r3, the newer, is preempted.
        # A preempted request normally stays on its own instance. Two router
        # settings let r3 leave: `max_waiting_after_preempt=0` hands any
        # preempted request back to the router, and `enable_trajectory_sticky`
        # off stops the router pinning it to the instance it came from. Instance
        # 0 then holds one request to instance 1's one, and the tie goes to the
        # lower id.
        cfg=dict(n_instances=2, batch_size=3, group_size=1, n_versions=1,
                 token_budget=64, kv_blocks=8, block_size=4,
                 max_concurrent_seqs_per_instance=2, enable_prefix_caching=False,
                 ingress_window_groups=5, max_waiting_after_preempt=0,
                 enable_trajectory_sticky=False),
        lengths=([8, 8, 4, 6, 8], [5, 12, 5, 10, 3]),
        wants=dict(fleet_story=True),
    ),
    3: dict(
        title="plus the training system",
        cfg=dict(n_instances=2, batch_size=3, group_size=1, n_versions=2,
                 token_budget=64, kv_blocks=8, block_size=4,
                 max_concurrent_seqs_per_instance=2, enable_prefix_caching=False,
                 ingress_window_groups=9),
        lengths=([8], [5, 12, 7, 10, 6, 9, 8, 11]),
        wants=dict(deadline_rolls_back_fleet=True),
    ),
    4: dict(
        title="plus the agent proxy",
        # Same pool as the other stages: a block holds 4 tokens and a pool 8
        # blocks. Prompt 8 for every request. The multi-turn trajectory
        # generates 4, parks for a tool that returns 2 tokens after 3 s, then
        # generates 2 more, so it ends at 16 tokens, 4 blocks. The single-turn
        # one generates 7 and ends at 15 tokens, 4 blocks, so it completes at the
        # same time the tool returns. Two requests of 4 blocks fill a pool
        # exactly and nothing is ever preempted.
        cfg=dict(n_instances=2, batch_size=2, group_size=2, n_versions=2,
                 token_budget=64, kv_blocks=8, block_size=4,
                 max_concurrent_seqs_per_instance=2, enable_prefix_caching=True,
                 ingress_window_groups=2),
        agentic=([8], (
            AgenticTrajectory(first_gen_len=4,
                              turns=(ToolTurn(tool_tokens=2, tool_latency=3.0,
                                              next_gen_len=2),)),
            AgenticTrajectory(first_gen_len=7),
        ), 6),
        lengths=([8], [7]),
        wants=dict(park_touches_only_proxy=True, resume_hits_own_blocks=True),
    ),
}


def build(stage: int):
    spec = STAGES[stage]
    kwargs = dict(spec["cfg"])
    prompts, outs = spec["lengths"]
    kwargs["workload"] = GroupedWorkload.from_lengths(prompts, outs)
    if "agentic" in spec:
        prompt_lens, trajectories, n_groups = spec["agentic"]
        kwargs["agentic_workload"] = AgenticWorkload.from_groups(
            [AgenticGroup(i, prompt_lens[0], trajectories) for i in range(n_groups)])
    cfg = SimConfig(log_telemetry=False, **kwargs)
    # F = one engine step, so every event lands on an integer time and the
    # keyframes can show exact clock values.
    return (cfg, UnifiedRoofline(F=1.0), VerlPolicy(staleness_threshold=2.0),
            TrainingCostModel(FixedTrainingLatency(4.0), FixedTrainingMemory(0)))


def fingerprint(result) -> str:
    """A hash of everything the run decided, used to prove tracing changed nothing."""
    rows = [float(result.sim_time).hex(), str(result.versions_done)]
    for start, end in result.train_timestamps:
        rows.append(f"{float(start).hex()}/{float(end).hex()}")
    for req in sorted(result.consumed, key=lambda r: r.rid):
        rows.append(f"{req.rid}:{req.generated}:{float(req.complete_time or 0).hex()}"
                    f":{req.num_preemptions}:{req.instance_id}:{req.prefix_hit_tokens}")
    rows.append("dropped:" + ",".join(str(r.rid) for r in sorted(result.dropped,
                                                                  key=lambda r: r.rid)))
    return hashlib.sha256("|".join(rows).encode()).hexdigest()[:16]


def run_plain(stage: int, backend: str):
    """The unmodified simulator, batching iterations exactly as it chooses to."""
    cfg, rollout, policy, training = build(stage)
    sim = simmod.Simulator(rollout, policy, cfg, training_cost=training, backend=backend)
    assert sim._backend == backend, (sim._backend, backend)
    return fingerprint(sim.run())


# --------------------------------------------------------------------- tracing


def entry(item) -> list:
    """One queue entry `(t, ComponentKind, cid)` as JSON."""
    t, kind, cid = item
    return [float(t), ComponentKind(kind).name, int(cid)]


class HeapShim:
    """Forwards to heapq, and logs every push and pop the simulator makes.

    Both are also reported to `on_push` / `on_pop`, so the trace has a record at
    the exact moment the loop decides which participant's speculation is real,
    and one showing the queue right after each entry joins it.
    """

    def __init__(self, log):
        import heapq as _heapq

        self._heapq = _heapq
        self.log = log
        self.on_push = None
        self.on_pop = None

    def heappush(self, queue, item):
        self.log.append(("push", entry(item)))
        out = self._heapq.heappush(queue, item)
        if self.on_push is not None:
            self.on_push(item)
        return out

    def heappop(self, queue):
        item = self._heapq.heappop(queue)
        self.log.append(("pop", entry(item)))
        if self.on_pop is not None:
            self.on_pop(item)
        return item

    def __getattr__(self, name):
        return getattr(self._heapq, name)


def req_state(r):
    return {"rid": int(r.rid), "generated": int(r.generated), "target": int(r.target_len),
            "prompt_len": int(r.prompt_len), "prefilled": int(r.prefilled),
            "preemptions": int(r.num_preemptions), "hit": int(r.prefix_hit_tokens),
            "source_group": int(r.source_group_id),
            "instance": None if r.instance_id is None else int(r.instance_id)}


def event_state(event):
    if event is None:
        return None
    return {"kind": event.kind.name, "t": float(event.t),
            "completed": [int(r.rid) for r in (event.completed or [])],
            "preempted": [int(r.rid) for r in (event.preempted or [])]}


def resident_rows(inst):
    """Each request an engine holds, with the blocks it holds for it: the light
    view the keyframes draw a committed or speculated card from."""
    held = inst.kv._held
    return {
        "t_local": float(inst.t_local),
        "reqs": [{"rid": int(r.rid), "prompt_len": int(r.prompt_len),
                  "target": int(r.target_len), "generated": int(r.generated),
                  "prefilled": int(r.prefilled), "running": running,
                  "blocks": len(held.get(r.rid, ())),
                  "preemptions": int(r.num_preemptions)}
                 for running, group in ((True, inst.running), (False, inst.waiting))
                 for r in group],
    }


def instance_state(comp, probe=None):
    """The view of one engine: what it runs, waits on, and holds, plus its
    outstanding speculation.

    An outstanding speculation has already been executed, so the live fields
    describe the state after it. `committed` is the state it was produced from,
    which is what a rollback restores, and `peak` is the state at the end of the
    event just before it retired or evicted anything, which is the most the
    event ever held. Both come from `probe`, filled by `wrap_engine`.

    `blocks` carries each pool slot's refcount and whether it still has a content
    hash, which is what makes the pool's central invariant visible: a block with
    `ref == 0` and `cached == True` is held by nobody yet still addressable, so a
    later request with the same prefix hits it.
    """
    inst = comp.backend
    pool = inst.kv.pool
    owner = {}
    for rid, blocks in inst.kv._held.items():
        for b in blocks:
            owner[b.block_id] = rid
    speculating = bool(inst.has_speculation) and probe is not None
    return {
        "t_local": float(inst.t_local),
        "has_speculation": bool(inst.has_speculation),
        "committed": probe["committed"] if speculating else None,
        "peak": probe["peak"] if speculating else None,
        "speculation": event_state(comp._event),
        "kv_used": int(inst.blocks_used()),
        "kv_capacity": int(len(pool.blocks)),
        "preemptions": int(inst.n_preemptions),
        "blocks": [{"id": b.block_id, "ref": int(b.ref_cnt),
                    "cached": b._block_hash is not None,
                    "hash": None if b._block_hash is None else
                    [str(b._block_hash[0]), int(b._block_hash[1]), int(b._block_hash[2])],
                    "owner": owner.get(b.block_id)} for b in pool.blocks],
        "running": [req_state(r) for r in inst.running],
        "waiting": [req_state(r) for r in inst.waiting],
    }


def trace_run(stage: int):
    cfg, rollout, policy, training = build(stage)
    records: list[dict] = []
    heap_log: list = []
    shim = HeapShim(heap_log)

    class Traced(simmod.Simulator):
        """Records the loop's decisions. Overrides only observation points:
        every override calls the original and returns its result unchanged."""

        _queue_live = None
        _placements = None
        _last_pop = None
        _parked_now: list = []
        _publish = None
        _probes: dict = {}

        # ---------------------------------------------------------- snapshot

        def _note(self, op, **payload):
            records.append({"seq": len(records), "op": op, "t": float(self.t),
                            "state": self._snapshot(), **payload})

        def _snapshot(self):
            parked = []
            for tid, traj in sorted(self.agent_proxy.pending.items()):
                parked.append({"tid": int(tid), "fire_time": float(traj.tool_wait.fire_time),
                               "tool_tokens": int(traj.tool_wait.tool_tokens),
                               "next_gen_len": int(traj.tool_wait.next_gen_len),
                               "turns_left": len(traj.pending_turns)})
            proxy = self.agent_proxy._last_advanced
            if proxy is not None and proxy.tool_wait is None:
                proxy = None
            return {
                "t": float(self.t),
                "train_version": int(self.train_version),
                "rollout_version": int(self.rollout_version),
                "n_instances": len(self.instances),
                "instances": [instance_state(c, self._probes.get(c.cid))
                              for c in self._rollout_components],
                "training_deadline": self.training_system._deadline,
                "agent_speculation": None if proxy is None else
                {"t": float(proxy.tool_wait.fire_time), "tid": int(proxy.tid)},
                "parked": parked,
                # Sorted on the live tuples, whose ComponentKind is an IntEnum,
                # so the order is the loop's `(t, kind, id)`, not the names'.
                "queue": [entry(e) for e in sorted(self._queue_live or [])],
                "router_queue": self._queued(),
                "inflight": len(self.inflight),
                "ready": len(self.ready),
                "consumed": len(self.consumed),
            }

        def _queued(self):
            return sorted(int(r.rid) for layer in self.router.queue._layers.values()
                          for *_, r in layer)

        # ---------------------------------------------------------- the loop

        def _run_engine(self, deadline=None, stop_on_batch=False):
            self._queue_live = None
            self._note("engine_enter", deadline=deadline, stop_on_batch=stop_on_batch)
            out = super()._run_engine(deadline=deadline, stop_on_batch=stop_on_batch)
            self._queue_live = None
            self._note("engine_exit")
            return out

        def _seed_events(self, queue):
            self._queue_live = queue
            out = super()._seed_events(queue)
            self._note("seed", entries=[entry(e) for e in sorted(queue)])
            return out

        def _on_push(self, item):
            self._note("push", entry=entry(item))

        def _on_pop(self, item):
            self._last_pop = entry(item)
            self._note("pop", entry=entry(item))

        def _is_cross_instance(self, event):
            out = super()._is_cross_instance(event)
            if out:
                self._note("cross_instance", kind=event.kind.name)
            return out

        def _invalidate_fleet(self, queue, t, force_align_t_local=False):
            self._note("invalidate_fleet", to=float(t), cause=self._last_pop)
            return super()._invalidate_fleet(queue, t, force_align_t_local=force_align_t_local)

        def _rollback_fleet(self):
            rolled = [[int(c.cid), c._event.kind.name, float(c._event.t)]
                      for c in self._rollout_components if c.has_speculation]
            out = super()._rollback_fleet()
            self._note("rollback", events=rolled, cause=self._last_pop)
            return out

        def _align_instances(self, t, force_align_t_local=False):
            out = super()._align_instances(t, force_align_t_local=force_align_t_local)
            self._note("align", to=float(t))
            return out

        def _invalidate_agent_proxy(self, queue):
            had = bool(self.agent_proxy.pending)
            before = [entry(e) for e in queue if e[1] is ComponentKind.AGENT_PROXY]
            out = super()._invalidate_agent_proxy(queue)
            after = [entry(e) for e in queue if e[1] is ComponentKind.AGENT_PROXY]
            # Called after every completion, whether or not anything is parked.
            # Only worth recording when the proxy actually holds something.
            if had or self.agent_proxy.pending:
                self._note("agent_invalidate", before=before, after=after)
            return out

        # ---------------------------------------------------------- router

        def _commit_router_placement(self, req, instance_id):
            out = super()._commit_router_placement(req, instance_id)
            if self._placements is not None:
                self._placements.append([int(req.rid), int(instance_id)])
            return out

        def _dispatch_router(self):
            self._placements = []
            out = super()._dispatch_router()
            placed, self._placements = self._placements, None
            if placed:
                self._note("dispatch", placed=placed)
            return out

        def _collect(self, done):
            self._parked_now = []
            out = super()._collect(done)
            finished = [int(r.rid) for r in done if int(r.rid) not in self._parked_now]
            if finished:
                self._note("collect", rids=finished)
            return out

        # ---------------------------------------------------------- agent proxy

        def _park_for_tool_call(self, req):
            # Called for every completion, not just agentic ones, and returns
            # whether it actually parked. Only a True return is a park.
            out = super()._park_for_tool_call(req)
            if out:
                self._parked_now.append(int(req.rid))
                traj = self.agent_proxy.pending[req.rid]
                self._note("park", rid=int(req.rid),
                           fire_time=float(traj.tool_wait.fire_time))
            return out

        def _resume_from_tool_call(self):
            tid = int(self.agent_proxy._last_advanced.tid)
            out = super()._resume_from_tool_call()
            self._note("tool_return", rid=tid)
            return out

        # ---------------------------------------------------------- training

        def _consume_batch(self, batch):
            out = super()._consume_batch(batch)
            self._note("consume", rids=[int(r.rid) for r in batch])
            return out

        def _publish_weights(self):
            before = int(self.rollout_version)
            self._publish = {"aborted": [], "pause_mode": None}
            out = super()._publish_weights()
            self._note("publish", train_version=int(self.train_version),
                       rollout_from=before, rollout_to=int(self.rollout_version),
                       pause_mode=self._publish["pause_mode"],
                       aborted=self._publish["aborted"])
            self._publish = None
            return out

    simmod.heapq = shim
    try:
        sim = Traced(rollout, policy, cfg, training_cost=training, backend="native")
        shim.on_push = sim._on_push
        shim.on_pop = sim._on_pop
        sim._probes = {}
        for comp in sim._rollout_components:
            # One iteration per queue entry, so every step is visible. The plain
            # runs keep the simulator's own choice, so the fingerprint check
            # also covers that batching changes nothing it commits.
            comp.batches_iterations = False
            wrap_component(comp, sim)
            wrap_engine(comp, sim)
        wrap_router(sim)
        wrap_training(sim)
        wrap_publish_effects(sim, policy)
        result = sim.run()
    finally:
        simmod.heapq = shim._heapq
    return result, records, heap_log, sim


def wrap_component(comp, sim):
    """Record each rollout instance's fresh speculation and its commit.

    `speculate` is idempotent, so only a call that produced a new event is a
    speculation. A re-ask that returns the outstanding one is not recorded.
    Rollbacks are recorded fleet-wide by `_rollback_fleet`, the one caller.
    """
    speculate, commit = comp.speculate, comp.commit

    def traced_speculate(version, bound=None):
        fresh = comp._event is None
        event = speculate(version, bound)
        if fresh and event is not None:
            sim._note("speculate", instance=int(comp.cid), event=event_state(event))
        return event

    def traced_commit():
        event = comp._event
        out = commit()
        if event is not None:
            sim._note("commit", instance=int(comp.cid), event=event_state(event))
        return out

    comp.speculate = traced_speculate
    comp.commit = traced_commit


def wrap_engine(comp, sim):
    """Record, per rollout engine, the state a speculation started from and the
    state at its end before anything is retired or evicted.

    `_open_log` is the moment an event is about to run, so what it sees is the
    committed state a rollback returns to. `_retire` and
    `_preempt_until_decodable` are where an event releases blocks, so what they
    see first is the most it held. A rollback and a commit both end the event,
    and the next speculation overwrites both views.
    """
    inst = comp.backend
    probe = sim._probes[comp.cid] = {"committed": None, "peak": None}
    open_log, retire, preempt = inst._open_log, inst._retire, inst._preempt_until_decodable

    def traced_open_log():
        probe["committed"] = resident_rows(inst)
        probe["peak"] = None
        return open_log()

    def traced_retire(reqs):
        if probe["peak"] is None:
            probe["peak"] = resident_rows(inst)
        return retire(reqs)

    def traced_preempt():
        if probe["peak"] is None:
            probe["peak"] = resident_rows(inst)
        return preempt()

    inst._open_log = traced_open_log
    inst._retire = traced_retire
    inst._preempt_until_decodable = traced_preempt


def wrap_router(sim):
    """Record when the router takes preempted requests back from an instance."""
    reclaim = sim.router.reclaim_preempted

    def traced_reclaim(t):
        out = reclaim(t)
        if out:
            sim._note("reclaim", taken=[[int(r.rid), int(r.instance_id)] for r in out])
        return out

    sim.router.reclaim_preempted = traced_reclaim


def wrap_training(sim):
    """Record when a training step's deadline is set and when it fires."""
    ts = sim.training_system
    start, commit = ts.start, ts.commit

    def traced_start(deadline):
        out = start(deadline)
        sim._note("train_start", deadline=float(deadline))
        return out

    def traced_commit():
        deadline = ts._deadline
        out = commit()
        sim._note("train_done", deadline=deadline)
        return out

    ts.start = traced_start
    ts.commit = traced_commit


def wrap_publish_effects(sim, policy):
    """Capture what the policy decided at publish, as the simulator asked it.

    The policy is never called by the tracer itself: its own answer to the
    simulator's `pause_mode` call is recorded, and the requests each instance
    hands back from `abort_all` are recorded as they are returned.
    """
    pause_mode = policy.pause_mode

    def traced_pause_mode(st):
        out = pause_mode(st)
        assert sim._publish is not None, "pause_mode asked outside a publish"
        sim._publish["pause_mode"] = out
        return out

    policy.pause_mode = traced_pause_mode
    for inst in sim.instances:
        abort_all = inst.abort_all

        def traced_abort_all(requeue=True, _abort=abort_all, _iid=inst.instance_id):
            out = _abort(requeue=requeue)
            assert sim._publish is not None, "abort_all outside a publish"
            sim._publish["aborted"].extend([int(r.rid), int(_iid)] for r in out)
            return out

        inst.abort_all = traced_abort_all


# --------------------------------------------------------------------- checks


def fleet_arithmetic(cfg, records) -> list[str]:
    """Check the block arithmetic the fleet keyframes draw.

    Every request holds `ceil(resident tokens / block_size)` blocks, in every
    view a card is drawn from, and no instance holds more than its pool. The
    keyframes show block counts read off the trace, so this is what makes them
    the hand count: 13 resident tokens at 4 per block is 4 blocks.
    """
    bs, cap = cfg["block_size"], cfg["kv_blocks"]
    problems = []
    for rec in records:
        for i, inst in enumerate(rec["state"]["instances"]):
            views = [("live", [(r["prefilled"], sum(1 for b in inst["blocks"]
                                                    if b["owner"] == r["rid"]), r["rid"])
                               for r in inst["running"] + inst["waiting"]])]
            for name in ("committed", "peak"):
                if inst[name] is not None:
                    views.append((name, [(r["prefilled"], r["blocks"], r["rid"])
                                         for r in inst[name]["reqs"]]))
            for name, rows in views:
                for prefilled, blocks, rid in rows:
                    if blocks != -(-prefilled // bs):
                        problems.append(f"record {rec['seq']} instance {i} {name}: r{rid} holds "
                                        f"{blocks} blocks for {prefilled} tokens")
                if sum(b for _, b, _ in rows) > cap:
                    problems.append(f"record {rec['seq']} instance {i} {name}: more blocks "
                                    f"than the pool of {cap}")
    return problems[:6]


def verify(stage: int, result, records, sim) -> dict:
    """Assert the scenario really produced what its keyframes are going to claim."""
    wants = STAGES[stage]["wants"]
    ops = [r["op"] for r in records]
    got = {
        "span": float(result.sim_time),
        "preemptions": sum(i.n_preemptions for i in sim.instances),
        "prefix_hit_tokens": sum(q.prefix_hit_tokens for q in result.consumed),
        "parks": ops.count("park"),
        "tool_returns": ops.count("tool_return"),
        "trainings": len(result.train_timestamps),
        "instances": len(sim.instances),
        "livelocked": bool(result.livelocked),
    }
    problems = []
    if result.livelocked:
        problems.append("the run livelocked")
    if result.versions_done < STAGES[stage]["cfg"]["n_versions"]:
        problems.append(f"finished {result.versions_done} of "
                        f"{STAGES[stage]['cfg']['n_versions']} versions")
    if wants.get("chunked_prefill"):
        if STAGES[stage]["cfg"]["token_budget"] >= STAGES[stage]["lengths"][0][0]:
            problems.append("prompt fits the token budget, so prefill never chunks")
        if Q.chunked_prefill(records) is None:
            problems.append("no committed iteration both decoded and left a prompt "
                            "partly prefilled")
    if "preemptions" in wants and got["preemptions"] < wants["preemptions"]:
        problems.append(f"wanted >={wants['preemptions']} preemptions, got {got['preemptions']}")
    if wants.get("victim_hits_own_blocks"):
        found = Q.victim_hit(records)
        if found is None:
            problems.append("no preempted request re-prefilled onto its own cached blocks")
        else:
            got["victim_hit"] = {"rid": found[2], "tokens": found[3]}
            if not Q.hit_is_own(records, found[1], found[2]):
                problems.append(f"r{found[2]}'s hit may be a sibling's blocks")
    if wants.get("completion_rolls_back_other") and \
            Q.completion_rolls_back_other(records) is None:
        problems.append("no completion rolled back another instance's speculation "
                        "before a router dispatch")
    if wants.get("fleet_story"):
        story = Q.fleet_story(records)
        if story is None:
            problems.append("the fleet story did not happen: a completion on one instance, "
                            "a preempt on the other, a rollback and a dispatch, a preempt "
                            "that sends its victim to the first instance")
        else:
            got["fleet"] = {k: story[k] for k in ("a", "b", "victim")}
            problems.extend(fleet_arithmetic(STAGES[stage]["cfg"], records))
    if wants.get("deadline_rolls_back_fleet") and Q.deadline_rollback(records) is None:
        problems.append("the training deadline never popped over a live instance "
                        "speculation followed by a publish")
    if wants.get("park_touches_only_proxy"):
        # The keyframes follow one trajectory through all of it: its park
        # leaves another instance's speculation alone, its tool return rolls
        # one back, and its resume hits blocks it cached before parking.
        returned = Q.tool_return_rolls_back(records)
        if returned is None:
            problems.append("no tool return rolled back a live instance speculation")
        else:
            rid = returned[1]
            if Q.park_touches_only_proxy(records, rid) is None:
                problems.append(f"r{rid}'s park did not leave another instance's "
                                f"speculation untouched")
            at, tokens = Q.resume_hit(records, rid)
            got["resume_hit"] = {"rid": rid, "tokens": tokens}
            if at is None and wants.get("resume_hits_own_blocks"):
                problems.append(f"r{rid} resumed without a prefix hit")
            elif at is not None and not Q.hit_is_own(records, at, rid):
                problems.append(f"r{rid}'s hit may be a sibling's blocks")
    # Stages without an agentic workload must show no agent activity at all,
    # or the picture would be claiming a participant that is not there.
    if "agentic" not in STAGES[stage] and (got["parks"] or got["tool_returns"]):
        problems.append(f"non-agentic stage recorded agent activity: "
                        f"{got['parks']} parks, {got['tool_returns']} tool returns")
    return {"got": got, "problems": problems}


def main():
    only = int(sys.argv[1]) if len(sys.argv) > 1 else None
    common.TRACES.mkdir(parents=True, exist_ok=True)
    source = Path(simmod.__file__)
    assert source.is_relative_to(PINNED), f"imported the checkout, not the pin: {source}"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]

    failures = []
    for stage in sorted(STAGES):
        if only is not None and stage != only:
            continue
        refs = {"native": run_plain(stage, "native")}
        if EXTENSION["installed"]:
            refs["cpp"] = run_plain(stage, "cpp")
        else:
            refs["cpp"] = f"unavailable: build is missing {EXTENSION['missing_from_build']}"
        result, records, heap_log, sim = trace_run(stage)
        traced = fingerprint(result)
        checks = verify(stage, result, records, sim)

        payload = {
            "meta": {
                "stage": stage,
                "title": STAGES[stage]["title"],
                "simrl_commit": common.COMMIT,
                "simulator_py_sha256": digest,
                "cpp_extension": EXTENSION,
                "config": {k: v for k, v in STAGES[stage]["cfg"].items()},
                "sim_time": float(result.sim_time),
                "versions_done": int(result.versions_done),
                "consumed": len(result.consumed),
                "train_timestamps": [[float(a), float(b)] for a, b in result.train_timestamps],
                "fingerprints": {"traced": traced, **refs},
                "tracing_is_invisible": traced == refs["native"],
                "backends_agree": traced == refs["cpp"],
                "checks": checks,
            },
            "heap_ops": [[op, item] for op, item in heap_log],
            "records": records,
        }
        out = common.TRACES / f"stage-{stage}.json"
        out.write_text(json.dumps(payload, indent=1), encoding="utf-8")

        m = payload["meta"]
        clean = m["tracing_is_invisible"] and m["backends_agree"] and not checks["problems"]
        print(f"[{'ok' if clean else 'PROBLEM'}] stage {stage}: {m['title']}")
        print(f"    span={m['sim_time']:.2f} consumed={m['consumed']} "
              f"records={len(records)} trainings={len(m['train_timestamps'])}")
        print(f"    fingerprints traced={traced} native={refs['native']} cpp={refs['cpp']}")
        print(f"    invisible={m['tracing_is_invisible']} backends_agree={m['backends_agree']}")
        print(f"    got={checks['got']}")
        for p in checks["problems"]:
            print(f"    !! {p}")
        failures.extend(f"stage {stage}: {p}" for p in checks["problems"])
        if not m["tracing_is_invisible"]:
            failures.append(f"stage {stage}: tracing changed the run")
        if not m["backends_agree"]:
            failures.append(f"stage {stage}: native and cpp disagree")

    print()
    print("all stages clean" if not failures else f"{len(failures)} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
