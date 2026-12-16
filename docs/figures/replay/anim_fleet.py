"""Stages 3 and 4 keyframes, drawn in the fleet story's language.

One renderer draws both, because the stages differ only in which participants
exist. Stage 3 adds the training system to the two instances and the router, and
its deadline is itself a queue entry. Stage 4 adds the agent proxy, whose entry
is the earliest pending tool return.

The card reading is the fleet story's:

- A solid fill, from the left, is committed.
- A dashed outline with a lighter fill exists only because of the speculation,
  and is drawn to the right of the committed part.

So a request that completes in the speculated state is drawn generated to its
end, and the KV row fills from the left with committed blocks, then speculated
blocks, then the free slots. One cell is one target token, one KV cell is one
block, and a request holds ceil(resident tokens / block_size) blocks.

Every keyframe is located from the records the replay's `verify()` passed on,
and the `trace_query` helpers name the rollback and resume moments. A keyframe
never stops at an ITERATION_DONE, because an iteration alone cannot roll the
fleet back: the frames sit at the next completion, preempt, tool return or
training deadline.

Run `python anim_fleet.py` to draw both stages, or `python anim_fleet.py 4` to
draw one.
"""
from __future__ import annotations

import math
import sys

sys.dont_write_bytecode = True

import anim_common as A  # noqa: E402
import trace_query as Q  # noqa: E402
from anim_common import PALE_VIOLET, VIOLET, num, rids  # noqa: E402
from canvas import BLUE, GOLD, INK, LINE, MUTED, PALE_BLUE, PALE_GOLD, PALE_TEAL, RED, TEAL, WHITE, mix  # noqa: E402

NAMES = {3: "training", 4: "agent"}

MARGIN = A.MARGIN
AX = 214
PANEL_X, PANEL_W = 1160, 415
AW = PANEL_X - 40 - AX
CLOCK_Y = 14
LANE_TOP, LANE_BOTTOM = 88, 232
AXIS_Y = 262
CARD_Y = 326
CARD_W, CARD_GAP = 535, 30
CARD_H = 306
MAX_ROWS = 2
ROW_H = 66
CELL_W, CELL_GAP = 15, 3
ROUTER_H = 194
CANVAS_H = 704
R_DONE, R_PREEMPT, R_DOT = 14, 14, 8

YELLOW, YELLOW_EDGE = "#F2C230", "#B48A00"
# Request colours stay clear of the lane colours (blue committed, gold
# speculated, teal done, red rolled back or preempted), so a coloured block is
# never mistaken for a lane state.
COLORS = {0: "#8A5A9B", 1: "#2C9CB5", 2: "#7C8A2C", 3: "#C0568A", 4: "#8C6A4F",
          5: "#4F7D5A", 6: "#A8622D", 7: "#6B5FA8", 8: "#9B4F63", 9: "#557B83",
          10: "#7A6A3A", 11: "#B5803F"}

KIND = {"ITERATION_DONE": ("step", MUTED), "REQUEST_COMPLETE": ("done", TEAL),
        "PREEMPT": ("preempt", RED)}


def color_of(rid):
    return COLORS[rid % len(COLORS)]


def describe(event):
    """An instance event in words, from its own payload."""
    if event["kind"] == "REQUEST_COMPLETE":
        return f"{rids(event['completed'])} complete{'s' * (len(event['completed']) == 1)}"
    if event["kind"] == "PREEMPT":
        return f"{rids(event['preempted'])} preempted"
    return "one iteration"


# --------------------------------------------------------------------- keyframes


def training_keyframes(records):
    """Stage 3: the training deadline is a queue entry that rolls the fleet back.

    The first frame sits after both instances have moved past their re-prefill
    iteration and queued their next bet, so their live speculations are the
    completions the deadline will roll back, not the iterations that cannot roll
    anything back.
    """
    p = Q.deadline_rollback(records)
    assert p is not None
    start = Q.prev_op(records, p, "train_start")
    consume = Q.prev_op(records, start, "consume")
    deadline = records[start]["deadline"]
    batch = records[consume]["rids"]

    def meaningful(j):
        specs = [i["speculation"] for i in records[j]["state"]["instances"]]
        return all(s is not None for s in specs) and \
            all(s["kind"] != "ITERATION_DONE" for s in specs) and not Q.unqueued(records, j)

    def has_training(j):
        return any(e[1] == "TRAINING_SYSTEM" for e in records[j]["state"]["queue"])

    def before_iteration_commit(after, before):
        """The record right before the first ITERATION_DONE commits in
        `(after, before)`, or None if none does. A frontier should never have
        to swallow a bare admission iteration just to reach a frame where
        every instance's live bet happens to be meaningful. It should stop one
        step earlier and let the drawing look past that bet instead."""
        return next((j - 1 for j in range(after, before)
                     if records[j]["op"] == "commit"
                     and records[j]["event"]["kind"] == "ITERATION_DONE"), None)

    k1 = next(j for j in range(start + 1, p) if meaningful(j) and has_training(j))
    k2 = before_iteration_commit(k1 + 1, p) or \
        max(j for j in range(start + 1, p) if meaningful(j) and has_training(j))
    rb = Q.next_op(records, p, "rollback")
    k3 = Q.next_op(records, rb, "align")
    k4 = Q.next_op(records, p, "publish")
    k5 = before_iteration_commit(k4 + 1, len(records)) or \
        next(j for j in range(k4 + 1, len(records)) if meaningful(j) and not has_training(j))
    assert k1 < k2 < p < rb < k3 < k4 < k5
    seed5 = Q.next_op(records, k4, "seed")
    assert seed5 is not None and seed5 <= k5

    seed_t = records[start]["t"]
    spec1 = [i["speculation"] for i in records[k1]["state"]["instances"]]
    step5 = [i["speculation"] for i in records[k5]["state"]["instances"]]
    spec5 = [real_spec(records, k5, i) for i in range(len(step5))]
    # At `k5` each instance's live bet is one iteration. The completion drawn is
    # the bet it makes once that iteration commits.
    assert not has_training(k5), f"Record {k5} already queues a training entry."
    for i, step in enumerate(step5):
        commit = Q.next_op(records, k5, "commit", instance=i)
        assert step["kind"] == "ITERATION_DONE" and records[commit]["event"] == step, (
            f"Instance {i}'s bet at record {k5} is not one iteration that commits: {step!r}."
        )
        after = Q.next_op(records, commit, "speculate", instance=i)
        assert after is not None and records[after]["event"] == spec5[i], (
            f"Instance {i} does not bet on {spec5[i]!r} once its iteration commits."
        )
    rolled = records[rb]["events"]
    pub = records[k4]
    aborted = [r for r, _ in pub["aborted"]]
    fresh = [r for r in pub["state"]["router_queue"] if r not in aborted]
    done_between = [r for rec in records[k1:k2] if rec["op"] == "collect" for r in rec["rids"]]
    placed_between = [pl for rec in records[k1:k2] if rec["op"] == "dispatch"
                      for pl in rec["placed"]]

    k1_times = sorted(sp["t"] for sp in spec1)
    k1_specs = (f"both instances speculate to t = {num(k1_times[0])} and "
                f"t = {num(k1_times[1])}")
    k2_parts = []
    if done_between:
        k2_parts.append(f"{rids(done_between)} completed")
    if placed_between:
        k2_parts.append(" and ".join(f"r{r} runs on instance {i}" for r, i in placed_between))
    k2_parts.append("the queue has " + A.entry_text(records[k2]["state"]["queue"][0]) + " next")
    hop = " and ".join(f"t = {num(t)}" for t in sorted({s["t"] for s in step5}))
    when = " and ".join(f"t = {num(sp['t'])}" for sp in spec5)

    return [
        dict(index=k1, focus={"queue": True, "training": True},
             caption=(f"At t = {num(seed_t)} a batch of {len(batch)} ({rids(batch)}) is "
                      f"consumed and training starts, its deadline enters the queue as "
                      f"t = {num(deadline)} · training, and by t = {num(records[k1]['t'])} "
                      f"{k1_specs}.")),
        dict(index=k2, focus={"lanes": (0, 1), "queue": True, "training": True},
             caption=(f"Training is in flight at t = {num(records[k2]['t'])} and the instances "
                      f"keep generating, " + ", ".join(k2_parts) + ".")),
        dict(index=k3, popped=records[p]["entry"], focus={"lanes": (0, 1), "training": True},
             rolled=rb,
             caption=(f"The entry t = {num(deadline)} · training pops, "
                      + " and ".join(f"instance {i}'s speculation to t = {num(t)}"
                                     for i, _, t in rolled)
                      + f" {'are' if len(rolled) > 1 else 'is'} rolled back, and the fleet is "
                        f"aligned to t = {num(deadline)}.")),
        dict(index=k4, focus={"training": True, "router": True},
             note=(f"v{pub['rollout_to']} published · abort", BLUE),
             caption=(f"Weights publish from v{pub['rollout_from']} to v{pub['rollout_to']} "
                      f"with the {pub['pause_mode']} pause mode, so {rids(aborted)} lose their "
                      f"KV but keep their tokens and are placed again, while {rids(fresh)} "
                      f"wait in the router queue.")),
        dict(index=k5, focus={"queue": True, "lanes": (0, 1)},
             caption=(f"The next round seeds the queue at t = {num(records[seed5]['t'])} with "
                      f"no training entry queued yet, both instances prefill the aborted "
                      f"requests again in one iteration to {hop}, and only once those "
                      f"iterations commit do they speculate to their next completion at "
                      f"{when}.")),
    ]


def agent_keyframes(records):
    """Stage 4: a trajectory parks, its tool return pops, it resumes on a hit."""
    p, rid = Q.tool_return_rolls_back(records)
    park, other = Q.park_touches_only_proxy(records, rid)
    pop = Q.prev_op(records, park, "pop")
    owner = records[pop]["entry"][2]
    k1 = Q.next_op(records, park, "agent_invalidate")
    # Every park the same completion produced, not only `rid`'s.
    parks = [rec for rec in records[pop:k1] if rec["op"] == "park"]
    k2 = Q.next_op(records, k1, "commit", instance=other)
    held = records[k1]["state"]["instances"][other]["speculation"]
    assert records[k2]["event"] == held, "the untouched speculation must commit unchanged"
    rb = Q.next_op(records, p, "rollback")
    k3 = Q.next_op(records, rb, "align")
    at, hit = Q.resume_hit(records, rid)
    # The hit is visible in the committed state the next speculation is built
    # from. Stop once that speculation is queued, not on the iteration that
    # produced it.
    speculated = Q.next_op(records, at, "speculate")
    inst4 = records[speculated]["instance"]
    assert inst4 == records[at]["instance"], (
        f"Record {speculated} speculates on instance {inst4}, not on the instance of the hit."
    )
    spec4 = records[speculated]["event"]
    assert spec4["kind"] == "REQUEST_COMPLETE"
    k4 = Q.pushed(records, speculated)
    k5 = next(j for j in range(k4 + 1, len(records))
              if records[j]["op"] == "collect" and rid in records[j]["rids"])
    finish = records[Q.prev_op(records, k5, "commit")]
    assert rid in finish["event"]["completed"]
    req = Q.request_in(records[at]["state"], rid)
    ctx = req["prompt_len"] + req["generated"]
    fires = sorted({num(r["fire_time"]) for r in parks})
    proxy_entry = [e for e in records[k1]["state"]["queue"] if e[1] == "AGENT_PROXY"][0]
    (ri, _, rt), = records[rb]["events"]
    finished = records[k5]["rids"]
    with_rid = [r for r in finished if r != rid]
    return [
        dict(index=k1, focus={"queue": True, "tools": True},
             caption=(f"At t = {num(records[park]['t'])} instance {owner} finishes the first "
                      f"turn of {rids([r['rid'] for r in parks])} and "
                      f"{'both park' if len(parks) > 1 else 'it parks'} for a tool call "
                      f"returning at t = {', '.join(fires)}, their blocks are freed with their "
                      f"hashes kept, and the queue gains only {A.entry_text(proxy_entry)}.")),
        dict(index=k2, popped=records[Q.prev_op(records, k2, 'pop')]["entry"],
             focus={"lanes": (other,)}, mark={other: held},
             caption=(f"Instance {other}'s speculation was never touched by the "
                      f"park{'s' * (len(parks) > 1)}, it pops ahead of the agent proxy's "
                      f"entry at the same time and commits as speculated, so "
                      f"{describe(held)}.")),
        dict(index=k3, popped=records[p]["entry"], focus={"lanes": (ri,), "tools": True},
             rolled=rb, returning=rid,
             caption=(f"r{rid}'s tool return at t = {num(records[p]['t'])} pops, instance "
                      f"{ri}'s speculation to t = {num(rt)} is rolled back, and the fleet is "
                      f"aligned to t = {num(records[k3]['to'])}.")),
        dict(index=k4, placed=[(rid, inst4)], focus={"lanes": (inst4,)},
             caption=(f"At t = {num(records[at]['t'])} r{rid} has prefilled its context of "
                      f"{ctx} tokens from its cached blocks, {hit} tokens hit and only "
                      f"{ctx - hit} are recomputed, and instance {inst4} "
                      f"speculates to t = {num(spec4['t'])} where {rids(spec4['completed'])} "
                      f"finish.")),
        dict(index=k5, focus={"lanes": (finish["instance"],)},
             mark={finish["instance"]: finish["event"]},
             caption=(f"At t = {num(records[k5]['t'])} r{rid} finishes its second turn"
                      + (f" together with {rids(with_rid)}" if with_rid else "")
                      + f", and {records[k5]['state']['ready']} responses are now ready "
                        f"for training.")),
    ]


KEYFRAMES = {3: training_keyframes, 4: agent_keyframes}


# --------------------------------------------------------------------- derived


def frontier(records, k, i):
    """Instance `i`'s committed clock at record `k`: its `t_local` at the last
    record where it held no speculation."""
    for rec in reversed(records[:k + 1]):
        inst = rec["state"]["instances"][i]
        if inst["speculation"] is None:
            return inst["t_local"]
    return 0.0


def committed_events(records, k, i):
    """Instance `i`'s committed events up to record `k`, in order."""
    return [rec["event"] for rec in records[:k + 1]
            if rec["op"] == "commit" and rec["instance"] == i]


def real_spec(records, k, i):
    """The speculation to draw for instance `i` at frame `k`.

    If the instance is mid-admission (its live bet is an ITERATION_DONE,
    re-prefilling a request the router just placed or the fleet just abandoned
    on a rollback), that bet is not a decision point: look past it to the real
    event it resolves into, so a keyframe's dashed line never targets a bare
    iteration and its frontier never has to swallow that iteration to find one
    that isn't."""
    spec = records[k]["state"]["instances"][i]["speculation"]
    if spec is None or spec["kind"] != "ITERATION_DONE":
        return spec
    for rec in records[k + 1:]:
        if rec["op"] == "speculate" and rec["instance"] == i and rec["event"]["kind"] != "ITERATION_DONE":
            return rec["event"]
    raise AssertionError(f"instance {i} never resolves its iteration bet after record {k}")


def trainings(records, k):
    """Every training step started by record `k`:
    `(start, deadline, popped, published version or None)`."""
    out = []
    for j, rec in enumerate(records[:k + 1]):
        if rec["op"] != "train_start":
            continue
        pop = next((m for m in range(j + 1, len(records)) if records[m]["op"] == "pop"
                    and records[m]["entry"][1] == "TRAINING_SYSTEM"), None)
        pub = Q.next_op(records, j, "publish")
        out.append((rec["t"], rec["deadline"], pop is not None and pop <= k,
                    records[pub]["rollout_to"] if pub is not None and pub <= k else None))
    return out


def tool_calls(records, k):
    """Every tool call parked by record `k`: `(parked at, fires at, rid, returned)`."""
    out = []
    for j, rec in enumerate(records[:k + 1]):
        if rec["op"] == "park":
            back = next((m for m in range(j + 1, k + 1) if records[m]["op"] == "tool_return"
                         and records[m]["rid"] == rec["rid"]), None)
            out.append((rec["t"], rec["fire_time"], rec["rid"], back is not None))
    return out


def ever(records, k, op):
    """rids an op named, up to record `k`, with the index it last did so."""
    out = {}
    for j, rec in enumerate(records[:k + 1]):
        if rec["op"] == op:
            if op == "publish":
                for r, _ in rec["aborted"]:
                    out[r] = j
            else:
                out[rec["rid"]] = j
    return out


def last_hit(records, k, rid):
    """The prefix-hit counter of `rid` at its last live appearance by `k`."""
    for rec in reversed(records[:k + 1]):
        for inst in rec["state"]["instances"]:
            for r in inst["running"] + inst["waiting"]:
                if r["rid"] == rid:
                    return r["hit"]
    return 0


def park_owner(records, j):
    """The instance a trajectory is on when it parks at record `j`. A park
    follows the commit that completed the turn, and that commit names its
    instance, so read it there first."""
    rid = records[j]["rid"]
    for rec in reversed(records[:j + 1]):
        if rec["op"] == "commit" and rid in rec["event"].get("completed", []):
            return rec["instance"]
    for rec in reversed(records[:j + 1]):
        for i, inst in enumerate(rec["state"]["instances"]):
            if any(r["rid"] == rid for r in inst["running"] + inst["waiting"]):
                return i
    return None


def parked_at(records, k, i):
    """Trajectories on instance `i` that are parked and have not returned by `k`."""
    out = []
    for j, rec in enumerate(records[:k + 1]):
        if rec["op"] != "park" or park_owner(records, j) != i:
            continue
        rid = rec["rid"]
        if any(m > j and records[m]["op"] == "tool_return" and records[m]["rid"] == rid
               for m in range(j + 1, k + 1)):
            continue
        out.append((rid, rec["t"], rec["fire_time"]))
    return out


def aborted_at(records, k, i):
    """Requests aborted at instance `i` by the last publish up to `k`, with the
    record index of that publish."""
    out = {}
    for j, rec in enumerate(records[:k + 1]):
        if rec["op"] == "publish":
            out = {r: j for r, iid in rec["aborted"] if iid == i}
    return out


def event_peak(records, k, i, event):
    """The peak rows a committed event was drawn from, or []."""
    for j in range(k, -1, -1):
        rec = records[j]
        if rec["op"] == "speculate" and rec["instance"] == i and rec["event"] == event:
            peak = rec["state"]["instances"][i]["peak"]
            return [] if peak is None else peak["reqs"]
    return []


# --------------------------------------------------------------------- geometry


def lane_geometry(n):
    gap = (LANE_BOTTOM - LANE_TOP) / (n - 1) if n > 1 else 0
    return LANE_TOP, gap


class Geometry:
    """Layout shared by both stages. The right column stacks the event queue, the
    router and the example. The lanes spread over the same band above the axis."""

    def __init__(self, stage, trace, frames):
        records = trace["records"]
        self.stage = stage
        self.n_inst = records[0]["state"]["n_instances"]
        self.n_lanes = self.n_inst + 1 + (stage >= 4)
        self.lane_top, self.lane_gap = lane_geometry(self.n_lanes)
        self.highlight_h = min(56, self.lane_gap - 4)
        self.cap = records[0]["state"]["instances"][0]["kv_capacity"]
        self.bs = trace["meta"]["config"]["block_size"]
        self.queue_rows = max(len(records[f["index"]]["state"]["queue"]) + bool(f.get("popped"))
                              for f in frames)
        self.queue_bottom = CLOCK_Y + 62 + self.queue_rows * 50
        self.router_y = self.queue_bottom + 16
        self.example_y = self.router_y + ROUTER_H + 16
        self.example_h = CARD_Y + CARD_H - self.example_y
        assert self.example_h >= 172, f"the right column leaves only {self.example_h}px"
        self.cell, self.cell_gap = (50, 6) if self.cap <= 10 else (26, 5)
        assert self.cap * (self.cell + self.cell_gap) - self.cell_gap <= CARD_W - 40
        self.max_target = max(r["target"] for rec in records
                              for inst in rec["state"]["instances"]
                              for r in inst["running"] + inst["waiting"])
        self.kinds = set()
        self.caches = False
        for f in frames:
            st = records[f["index"]]["state"]
            for inst in st["instances"]:
                if inst["speculation"] is not None:
                    self.kinds.add(inst["speculation"]["kind"])
                self.caches |= any(b["ref"] == 0 and b["cached"] for b in inst["blocks"])
            for i in range(self.n_inst):
                self.kinds |= {ev["kind"] for ev in committed_events(records, f["index"], i)}
            self.kinds |= {ev["kind"] for ev in f.get("mark", {}).values()}
            if f.get("rolled") is not None:
                self.kinds |= {kind for _, kind, _ in records[f["rolled"]]["events"]}
                self.kinds.add("ROLLED_BACK")
        drawn = [0.0]
        for f in frames:
            st = records[f["index"]]["state"]
            drawn.append(st["t"])
            drawn += [real_spec(records, f["index"], i)["t"] for i in range(self.n_inst)
                     if st["instances"][i]["speculation"]]
            drawn += [d for _, d, _, _ in trainings(records, f["index"])]
            drawn += [fire for _, fire, _, _ in tool_calls(records, f["index"])]
            if f.get("rolled") is not None:
                drawn += [t for _, _, t in records[f["rolled"]]["events"]]
        self.tmax = 2 * math.ceil((max(drawn) + 1) / 2)

    def lane_y(self, i):
        return self.lane_top + i * self.lane_gap

    def tx(self, t):
        return AX + (t / self.tmax) * AW


# --------------------------------------------------------------------- lanes


def marker(c, x, y, kind, hollow=True, crossed=False, color=None):
    style, tone = KIND[kind]
    color = color or (RED if crossed else tone)
    if style == "preempt":
        r = R_PREEMPT
        c.polygon([(x, y - r - 1), (x + r, y + r - 4), (x - r, y + r - 4)],
                  WHITE if hollow else color, stroke=color, width=2.4)
    elif style == "done":
        c.circle(x, y, R_DONE, WHITE if hollow else color, stroke=color, width=2.6)
    else:
        c.circle(x, y, R_DOT, YELLOW, stroke=YELLOW_EDGE, width=2.0)
    if crossed:
        for dx in (-9, 9):
            c.polyline([(x + dx, y - 9), (x - dx, y + 9)], RED, 3.0)


def stamp(c, x, y, text, color, cursor):
    """A marker's label, centred under it unless that would cross the clock
    cursor, in which case it moves to whichever side of the cursor it was on."""
    w = c.measure(text, A.STAMP)[0]
    lo, hi = AX, AX + AW + 20 - w
    left = min(max(x - w / 2, lo), hi)
    if left - 6 < cursor < left + w + 6:
        right_side, left_side = cursor + 8, cursor - 8 - w
        fits_right, fits_left = right_side <= hi, left_side >= lo
        assert fits_right or fits_left, f"no room for {text!r} beside the cursor"
        left = right_side if fits_right and (x >= cursor or not fits_left) else left_side
    c.text(left, y, text, A.STAMP, color)


def span_label(c, g, x0, y, text, color):
    """A span's label, right-aligned just before the span starts."""
    w = c.measure(text, A.STAMP)[0]
    assert x0 - 12 - w >= AX, f"span label does not fit before the span: {text}"
    c.text(x0 - 12 - w, y - 12, text, A.STAMP, color)


def lane_highlight(c, g, y, fill):
    c.rect(MARGIN - 10, y - g.highlight_h / 2, AX + AW - MARGIN + 30,
           g.highlight_h, fill=fill, radius=10, outline=False)


def draw_lanes(c, g, records, f):
    k = f["index"]
    state = records[k]["state"]
    t_now = state["t"]
    focus = f.get("focus", {})
    rolled = {}
    if f.get("rolled") is not None:
        rolled = {i: (kind, t) for i, kind, t in records[f["rolled"]]["events"]}
    marks = f.get("mark", {})
    cursor = g.tx(t_now)

    # Every lane's highlight is laid down before any marker or stamp, so a
    # later lane's band can never paint over an earlier lane's label.
    for i in range(g.n_inst):
        if i in focus.get("lanes", ()):
            lane_highlight(c, g, g.lane_y(i), PALE_GOLD)
    if focus.get("training"):
        lane_highlight(c, g, g.lane_y(g.n_inst), PALE_BLUE)
    if g.stage >= 4 and focus.get("tools"):
        lane_highlight(c, g, g.lane_y(g.n_inst + 1), PALE_VIOLET)

    for i in range(g.n_inst):
        y = g.lane_y(i)
        inst = state["instances"][i]
        c.text(MARGIN, y - 15, f"instance {i}", A.LABEL, INK, bold=True)
        c.rule(AX, y, AX + AW, LINE, 1.8)
        front = frontier(records, k, i)
        c.rect(AX, y - 8, max(g.tx(front) - AX, 4), 16, fill=PALE_BLUE, radius=8,
               stroke=BLUE, width=1.6)
        spec = inst["speculation"]
        if i in rolled:
            kind, at = rolled[i]
            c.dashes(g.tx(front), y, g.tx(at), y, RED, 2.6, dash=9, gap=7)
            marker(c, g.tx(at), y, kind, crossed=True)
            stamp(c, g.tx(at), y + 18, f"t = {num(at)} rolled back", RED, cursor)
        elif spec is not None:
            spec = real_spec(records, k, i)
            c.dashes(g.tx(front), y, g.tx(spec["t"]), y, GOLD, 2.6, dash=9, gap=7)
            marker(c, g.tx(spec["t"]), y, spec["kind"], color=GOLD)
            stamp(c, g.tx(spec["t"]), y + 18, f"t = {num(spec['t'])} · {describe(spec)}",
                  GOLD, cursor)
        for ev in committed_events(records, k, i):
            if ev["kind"] == "ITERATION_DONE":
                continue
            marker(c, g.tx(ev["t"]), y, ev["kind"], hollow=False)
        if i in marks:
            ev = marks[i]
            stamp(c, g.tx(ev["t"]), y + 18, describe(ev), KIND[ev["kind"]][1], cursor)

    row = g.n_inst
    y = g.lane_y(row)
    c.text(MARGIN, y - 15, "training", A.LABEL, BLUE, bold=True)
    c.rule(AX, y, AX + AW, LINE, 1.8)
    for start, deadline, done, published in trainings(records, k):
        x0, x1 = g.tx(start), g.tx(deadline)
        if done:
            c.rect(x0, y - 14, x1 - x0, 28, fill=mix(BLUE, WHITE, 0.55), radius=9,
                   stroke=BLUE, width=1.8)
        else:
            c.rect(x0, y - 14, max(g.tx(t_now) - x0, 4), 28, fill=PALE_BLUE, radius=9,
                   outline=False)
            c.dashed_rect(x0, y - 14, x1 - x0, 28, BLUE, 1.8, dash=8, gap=6)
        c.polygon([(x1, y - 13), (x1 + 11, y), (x1, y + 13), (x1 - 11, y)],
                  BLUE if done else WHITE, stroke=BLUE, width=2.2)
        if published is not None:
            span_label(c, g, x0, y, f"published v{published} at t = {num(deadline)}", BLUE)
        elif done:
            span_label(c, g, x0, y, f"deadline t = {num(deadline)} popped", BLUE)
        else:
            span_label(c, g, x0, y, f"in flight, deadline t = {num(deadline)}", BLUE)
    row += 1

    if g.stage >= 4:
        y = g.lane_y(row)
        c.text(MARGIN, y - 15, "tool calls", A.LABEL, VIOLET, bold=True)
        c.rule(AX, y, AX + AW, LINE, 1.8)
        spans = {}
        for parked, fire, r, back in tool_calls(records, k):
            spans.setdefault((parked, fire), []).append((r, back))
        for (parked, fire), members in sorted(spans.items()):
            x0, x1 = g.tx(parked), g.tx(fire)
            if all(back for _, back in members):
                c.rect(x0, y - 14, x1 - x0, 28, fill=mix(VIOLET, WHITE, 0.6), radius=9,
                       stroke=VIOLET, width=1.8)
            else:
                c.rect(x0, y - 14, max(g.tx(t_now) - x0, 4), 28, fill=PALE_VIOLET, radius=9,
                       outline=False)
                c.dashed_rect(x0, y - 14, x1 - x0, 28, VIOLET, 1.8, dash=8, gap=6)
            c.circle(x1, y, 11, PALE_VIOLET, stroke=VIOLET, width=2.4)
            back = [r for r, returned in members if returned]
            parked_now = [r for r, returned in members if not returned]
            if not parked_now:
                label = f"{rids(back)} back at t = {num(fire)}"
            elif not back:
                label = f"{rids(parked_now)} parked until t = {num(fire)}"
            else:
                label = f"{rids(back)} back, {rids(parked_now)} until t = {num(fire)}"
            span_label(c, g, x0, y, label, VIOLET)
        row += 1

    assert row == g.n_lanes
    c.rule(AX, AXIS_Y, AX + AW, LINE, 1.8)
    step = 2 if g.tmax <= 24 else 5
    for t in range(0, g.tmax + 1, step):
        c.vrule(g.tx(t), AXIS_Y, AXIS_Y + 9, LINE, 1.6)
        c.text_center(g.tx(t), AXIS_Y + 14, str(t), A.TICK, MUTED)
    c.text(MARGIN, AXIS_Y + 12, "time", A.TICK, MUTED)

    x = g.tx(t_now)
    c.dashes(x, CLOCK_Y + 46, x, AXIS_Y - 2, TEAL, 3.0, dash=10, gap=7)
    A.clock_chip(c, x, CLOCK_Y, t_now)


# --------------------------------------------------------------------- cards


def ceil_blocks(tokens, bs):
    return -(-tokens // bs)


def live_rows(inst, bs):
    """Rows for the requests an instance holds right now. The block count is
    ceil(resident tokens / block_size), one cell per block the drawing shows."""
    return [{"rid": r["rid"], "prompt_len": r["prompt_len"], "target": r["target"],
             "generated": r["generated"], "prefilled": r["prefilled"],
             "g_c": r["generated"], "g_s": r["generated"],
             "pref_c": r["prefilled"], "pref_s": r["prefilled"],
             "b_c": ceil_blocks(r["prefilled"], bs),
             "b_s": ceil_blocks(r["prefilled"], bs),
             "running": running, "preemptions": r["preemptions"],
             "hit": r["hit"]}
            for running, group in ((True, inst["running"]), (False, inst["waiting"]))
            for r in group]


def card_rows(records, k, inst, i, bs):
    """Each request a card shows: its committed state and the state the
    speculation takes it to. Without a speculation the two are the same."""
    if inst["has_speculation"]:
        base = inst["committed"]["reqs"]
        end = inst["peak"]["reqs"] if inst["peak"] is not None else live_rows(inst, bs)
    else:
        base = end = live_rows(inst, bs)
    base_by = {r["rid"]: r for r in base}
    end_by = {r["rid"]: r for r in end}
    out = []
    for rid in [r["rid"] for r in base] + [r["rid"] for r in end if r["rid"] not in base_by]:
        c, e = base_by.get(rid), end_by.get(rid)
        e = e or c
        ref = c or e
        for view in (c, e):
            if view is not None and "blocks" in view:
                assert view["blocks"] == ceil_blocks(view["prefilled"], bs), (k, i, view)
        row = {"rid": rid, "prompt": ref["prompt_len"], "target": ref["target"],
               "g_c": c["generated"] if c else 0, "g_s": e["generated"],
               "pref_c": c["prefilled"] if c else 0, "pref_s": e["prefilled"],
               "b_c": ceil_blocks(c["prefilled"], bs) if c else 0,
               "b_s": ceil_blocks(e["prefilled"], bs),
               "running": c["running"] if c else False,
               "preemptions": c["preemptions"] if c else 0,
               "hit": last_hit(records, k, rid)}
        assert row["g_s"] >= row["g_c"] and row["b_s"] >= row["b_c"], row
        out.append(row)
    assert len(out) <= MAX_ROWS, (k, i, out)
    return out


def tone_cell(c, x, y, w, h, color, speculated, label=None, size=None):
    """One cell of a bar or of the KV row. Solid fill is committed. A dashed
    outline over a lighter fill exists only because of the speculation."""
    if speculated:
        c.dashed_rect(x, y, w, h, color, 1.8, fill=mix(color, WHITE, 0.86), dash=5, gap=4)
    else:
        c.rect(x, y, w, h, fill=mix(color, WHITE, 0.45), radius=3, stroke=color, width=1.6)
    if label:
        c.box_text(x, y, w, h, label, size or A.CARD_NOTE, color if speculated else INK, bold=True)


def cached_cell(c, x, y, w, h, owner):
    c.dashed_rect(x, y, w, h, TEAL, 1.8, fill=PALE_TEAL, dash=5, gap=4)
    if owner is not None:
        c.box_text(x, y, w, h, f"r{owner}", A.CARD_NOTE, TEAL)


def parked_row(records, j, i, rid, info):
    """A parked trajectory as a card row: its first turn's tokens are still
    kept, but the KV blocks are gone, so the row draws no blocks."""
    for m in range(j - 1, -1, -1):
        if records[m]["op"] == "commit" and records[m]["instance"] == i:
            peak = event_peak(records, m, i, records[m]["event"])
            for r in peak:
                if r["rid"] == rid:
                    return {"rid": rid, "prompt": r["prompt_len"], "target": r["target"],
                            "g_c": r["generated"], "g_s": r["generated"],
                            "pref_c": 0, "pref_s": 0, "b_c": 0, "b_s": 0,
                            "running": False, "preemptions": 0, "hit": 0}
            break
    req = info[rid]
    return {"rid": rid, "prompt": req["prompt"], "target": req["target"],
            "g_c": 0, "g_s": 0, "pref_c": 0, "pref_s": 0, "b_c": 0, "b_s": 0,
            "running": False, "preemptions": 0, "hit": 0}


def request_note(row, event, ctx):
    """The second line of a request's row, and its colour."""
    rid = row["rid"]
    p = f"prompt {row['prompt']}"
    if rid in ctx["parked_rids"]:
        return "parked, its KV is freed", VIOLET, None
    if rid in ctx["resumed"] and row["hit"] > 0 and row["pref_c"] > 0:
        return "prefilled from its own cache", TEAL, (f"hit {row['hit']}", TEAL, PALE_TEAL)
    if event is not None and rid in event["completed"]:
        return f"{p}, completes at t = {num(event['t'])}", TEAL, None
    if event is not None and rid in event["preempted"]:
        return f"{p}, preempted at t = {num(event['t'])}", RED, None
    if not row["running"]:
        if rid in ctx["aborted"] and row["pref_c"] == 0:
            return "aborted, KV dropped, tokens kept", BLUE, None
        if rid in ctx["resumed"] and row["pref_c"] == 0:
            return "back from its tool call, to prefill", VIOLET, None
        if row["preemptions"] and row["pref_c"] == 0:
            return "preempted, back at the head", RED, None
        if row["g_c"] and row["pref_c"] == 0:
            return f"{p}, prefill {row['prompt'] + row['g_c']} tokens again", MUTED, None
        if row["pref_c"]:
            return "prefill in progress", GOLD, None
        return f"{p}, waiting", MUTED, None
    return p, MUTED, None


def draw_request(c, x, y, row, event, ctx, max_target):
    c.text(x, y, f"r{row['rid']}", A.CARD_BODY, INK, bold=True)
    bx, by = x + 48, y + 6
    for j in range(row["target"]):
        cx = bx + j * (CELL_W + CELL_GAP)
        if j < row["g_c"]:
            tone_cell(c, cx, by, CELL_W, 24, BLUE, False)
        elif j < row["g_s"]:
            tone_cell(c, cx, by, CELL_W, 24, GOLD, True)
        else:
            c.rect(cx, by, CELL_W, 24, fill=WHITE, radius=3, stroke=LINE, width=1.4)
    text, tone, chip = request_note(row, event, ctx)
    w = c.text(bx, y + 34, text, A.CARD_NOTE, tone, maxw=CARD_W - 40 - 48)
    if chip is not None:
        label, chip_color, fill = chip
        assert bx + w + 14 + c.measure(label, A.CARD_NOTE, bold=True)[0] + 24 <= x + CARD_W - 20
        c.chip(bx + w + 14, y + 32, label, chip_color, fill, size=A.CARD_NOTE, h=32)


def draw_kv(c, g, x, y, rows, inst, owners, draw_cached):
    """The pool: committed cells, then speculated cells, then free slots.
    Cached free cells are drawn dashed teal only when no speculation is on the
    card, so a block freed by the speculated event is never counted twice."""
    for slot in range(g.cap):
        c.rect(x + slot * (g.cell + g.cell_gap), y, g.cell, g.cell - 6, fill=WHITE,
               radius=4, stroke=LINE, width=1.4)
    slot = 0
    for speculated in (False, True):
        for row in rows:
            n = (row["b_s"] - row["b_c"]) if speculated else row["b_c"]
            for _ in range(n):
                assert slot < g.cap, "more blocks drawn than the pool holds"
                label = f"r{row['rid']}" if g.cell >= 40 else None
                tone_cell(c, x + slot * (g.cell + g.cell_gap), y, g.cell, g.cell - 6,
                          GOLD if speculated else BLUE, speculated, label=label)
                slot += 1
    if draw_cached:
        groups = {}
        for b in inst["blocks"]:
            if b["ref"] == 0 and b["cached"]:
                owner = owners.get((inst["_id"], b["id"]))
                groups[owner] = groups.get(owner, 0) + 1
        for owner, n in sorted(groups.items(), key=lambda kv: (-1 if kv[0] is None else kv[0])):
            for _ in range(n):
                if slot >= g.cap:
                    break
                bx = x + slot * (g.cell + g.cell_gap)
                cached_cell(c, bx, y, g.cell, g.cell - 6, owner if g.cell >= 40 else None)
                slot += 1


def card_note(records, k, i, inst, rows, event, ctx, cap):
    """What the pool does at the card's horizon. A speculated future says so."""
    if inst["has_speculation"] and event is not None:
        by = {r["rid"]: r for r in rows}
        if event["completed"]:
            freed = sum(by[r]["b_s"] for r in event["completed"] if r in by)
            return (f"if it holds, t = {num(event['t'])}: {rids(event['completed'])} done, "
                    f"{freed} freed"), TEAL
        if event["preempted"]:
            freed = sum(by[r]["b_s"] for r in event["preempted"] if r in by)
            return (f"if it holds, t = {num(event['t'])}: "
                    f"{rids(event['preempted'])} preempted, {freed} freed"), RED
        return None
    if i in ctx["rolled"]:
        kind, at = ctx["rolled"][i]
        return (f"speculation to {num(at)} rolled back, aligned to "
                f"{num(ctx['align_to'])}"), RED
    if i in ctx["marks"]:
        ev = ctx["marks"][i]
        if ev["completed"]:
            peak = event_peak(records, k, i, ev)
            freed = sum(ceil_blocks(r["prefilled"], ctx["bs"]) for r in peak
                        if r["rid"] in ev["completed"])
            # With prefix caching, the blocks the completion frees are the ones
            # the card draws dashed teal, so count those rather than the logical
            # per-request peaks the shared prefix would double count.
            freed = ctx["cached_free"][i] or freed
            return f"t = {num(ev['t'])}: {rids(ev['completed'])} done, {freed} blocks freed", TEAL
        if ev["preempted"]:
            peak = event_peak(records, k, i, ev)
            freed = sum(ceil_blocks(r["prefilled"], ctx["bs"]) for r in peak
                        if r["rid"] in ev["preempted"])
            return f"t = {num(ev['t'])}: {rids(ev['preempted'])} preempted, {freed} freed", RED
    parked = ctx["parked"].get(i, [])
    if parked:
        cached = ctx["cached_free"][i]
        return f"{rids([p[0] for p in parked])} parked, {cached} freed, hashes kept", VIOLET
    return None


def draw_cards(c, g, records, f, owners, info):
    k = f["index"]
    state = records[k]["state"]
    rolled = {}
    if f.get("rolled") is not None:
        rolled = {i: (kind, t) for i, kind, t in records[f["rolled"]]["events"]}
    ctx = {
        "resumed": set(ever(records, k, "tool_return")),
        "aborted": {i: aborted_at(records, k, i) for i in range(g.n_inst)},
        "parked": {i: parked_at(records, k, i) for i in range(g.n_inst)},
        "cached_free": {i: sum(1 for b in state["instances"][i]["blocks"]
                               if b["ref"] == 0 and b["cached"])
                        for i in range(g.n_inst)},
        "rolled": rolled,
        "marks": f.get("mark", {}),
        "align_to": records[f["index"]]["state"]["t"],
        "bs": g.bs,
    }
    for i in range(g.n_inst):
        inst = state["instances"][i]
        inst["_id"] = i
        x = MARGIN + i * (CARD_W + CARD_GAP)
        y = CARD_Y
        held = inst["has_speculation"]
        c.rect(x, y, CARD_W, CARD_H, fill=WHITE, outline=not held)
        if held:
            c.dashed_rect(x, y, CARD_W, CARD_H, GOLD, 2.6, dash=12, gap=9)
        end = x + 20 + c.text(x + 20, y + 14, f"instance {i}", A.CARD_TITLE,
                              GOLD if held else INK, bold=True)
        if held:
            c.chip(end + 12, y + 12, f"to t = {num(inst['speculation']['t'])}", GOLD,
                   PALE_GOLD, size=A.CARD_NOTE, h=34)
        rows = card_rows(records, k, inst, i, g.bs)
        parked_rids = {rid for rid, _, _ in ctx["parked"][i]}
        if not held:
            have = {r["rid"] for r in rows}
            for rid, _, _ in ctx["parked"][i]:
                if rid not in have:
                    rows.append(parked_row(records, k, i, rid, info))
            assert len(rows) <= MAX_ROWS, (k, i, rows)
        used_c, used_s = sum(r["b_c"] for r in rows), sum(r["b_s"] for r in rows)
        if used_s > g.cap:
            raise AssertionError(f"instance {i} draws {used_s} blocks from a pool of {g.cap}")
        kv = f"KV {used_c} → {used_s}/{g.cap}" if used_s != used_c else \
            f"KV {used_c} of {g.cap}"
        c.text_right(x + CARD_W - 20, y + 18, kv, A.CARD_BODY,
                     RED if used_s >= g.cap else MUTED, bold=used_s >= g.cap)

        event = inst["speculation"]
        ry = y + 64
        if not rows:
            if held:
                c.text(x + 20, ry, f"no requests left at t = {num(inst['t_local'])}",
                       A.CARD_BODY, MUTED)
            else:
                c.text(x + 20, ry, "idle", A.CARD_BODY, MUTED)
        for n, row in enumerate(rows):
            draw_request(c, x + 20, y + 64 + n * ROW_H, row, event,
                         {"resumed": ctx["resumed"], "aborted": ctx["aborted"][i],
                          "parked_rids": parked_rids}, g.max_target)
        draw_kv(c, g, x + 20, y + 64 + MAX_ROWS * ROW_H + 10, rows, inst, owners,
                draw_cached=not held)
        note = card_note(records, k, i, inst, rows, event, ctx, g.cap)
        if note is not None:
            c.text(x + 20, y + CARD_H - 44, note[0], A.CARD_NOTE, note[1], maxw=CARD_W - 40)


# --------------------------------------------------------------------- chrome


def example_panel(c, x, y, w, h, workload, cap, bs):
    """The example, strictly: every request the frame shows, and the block and
    pool sizes the card counts are made of."""
    c.rect(x, y, w, h, fill=WHITE, outline=True)
    top = y + max(4, (h - 172) / 2)
    c.text(x + 20, top, "prompt + target tokens", A.PANEL_NOTE, MUTED)
    for n, row in enumerate(workload):
        col, line = n % 3, n // 3
        cx = x + 20 + col * ((w - 40) / 3)
        c.text(cx, top + 32 + line * 28, f"r{row['rid']} {row['prompt']}+{row['target']}",
               A.PANEL_NOTE, INK, bold=True, maxw=(w - 40) / 3 - 4)
    c.text(x + 20, top + 120, f"1 block = {bs} tokens", A.PANEL_NOTE, INK, bold=True)
    c.text(x + 20, top + 146, f"pool = {cap} blocks per instance", A.PANEL_NOTE, INK)


def legend(c, g):
    items = [(A.swatch(PALE_BLUE, BLUE), "committed", BLUE),
             (A.dash_swatch(GOLD), "speculated", GOLD),
             (lambda c, x, y: (marker(c, x + 14, y, "REQUEST_COMPLETE", color=TEAL), 28)[1],
              "request done", TEAL)]
    if "PREEMPT" in g.kinds:
        items.append((lambda c, x, y: (marker(c, x + 14, y, "PREEMPT", color=RED), 28)[1],
                      "preempt", RED))
    if "ROLLED_BACK" in g.kinds:
        items.append((lambda c, x, y: (marker(c, x + 14, y, "REQUEST_COMPLETE",
                                              crossed=True), 28)[1], "rolled back", RED))
    if g.stage >= 3:
        items.append((A.swatch(mix(BLUE, WHITE, 0.55), BLUE), "training", BLUE))
    if g.stage >= 4:
        items.append((A.swatch(mix(VIOLET, WHITE, 0.6), VIOLET), "tool call", VIOLET))
    if g.caches:
        items.append((A.block_swatch(PALE_TEAL, TEAL, dashed=True), "cached block", TEAL))
    A.draw_legend(c, items, CARD_Y + CARD_H + 32)


def request_info(records):
    """Every request's prompt and target, from any view the trace carries."""
    out = {}
    for rec in records:
        for inst in rec["state"]["instances"]:
            for r in inst["running"] + inst["waiting"]:
                out.setdefault(r["rid"], {"rid": r["rid"], "prompt": r["prompt_len"],
                                          "target": r["target"]})
            for name in ("committed", "peak"):
                view = inst.get(name)
                if view:
                    for r in view["reqs"]:
                        out.setdefault(r["rid"], {"rid": r["rid"], "prompt": r["prompt_len"],
                                                  "target": r["target"]})
    return out


def make_draw(g, trace):
    records = trace["records"]
    info = request_info(records)

    def draw(c, f):
        state = records[f["index"]]["state"]
        focus = f.get("focus", {})
        owners = A.last_owners(records, f["index"])
        draw_lanes(c, g, records, f)
        draw_cards(c, g, records, f, owners, info)
        bottom = A.queue_panel(c, PANEL_X, CLOCK_Y, PANEL_W, g.queue_rows, state["queue"],
                               popped=f.get("popped"), focus=focus.get("queue", False),
                               note_size=A.PANEL_NOTE)
        assert bottom == g.queue_bottom
        A.router_panel(c, PANEL_X, g.router_y, PANEL_W, ROUTER_H, state,
                       placed=f.get("placed"), focus=focus.get("router", False),
                       note=f.get("note"))
        shown = {}
        for i, inst in enumerate(state["instances"]):
            for r in card_rows(records, f["index"], inst, i, g.bs):
                shown[r["rid"]] = {"rid": r["rid"], "prompt": r["prompt"],
                                   "target": r["target"]}
        for i in range(g.n_inst):
            for rid, _, _ in parked_at(records, f["index"], i):
                if rid not in shown:
                    r = parked_row(records, f["index"], i, rid, info)
                    shown[rid] = {"rid": rid, "prompt": r["prompt"], "target": r["target"]}
        for i, ev in f.get("mark", {}).items():
            peak = event_peak(records, f["index"], i, ev)
            for rid in ev.get("completed", []) + ev.get("preempted", []):
                if rid in shown:
                    continue
                r = next((x for x in peak if x["rid"] == rid), None)
                shown[rid] = ({"rid": rid, "prompt": r["prompt_len"], "target": r["target"]}
                              if r is not None else info[rid])
        for rid in state["router_queue"]:
            shown.setdefault(rid, info[rid])
        workload = [shown[rid] for rid in sorted(shown)]
        assert len(workload) <= 8, workload
        example_panel(c, PANEL_X, g.example_y, PANEL_W, g.example_h, workload, g.cap, g.bs)
        legend(c, g)

    return draw


def render(stage, trace):
    """Draw the stage's keyframes and return their manifest entries."""
    records = trace["records"]
    frames = KEYFRAMES[stage](records)
    order = [f["index"] for f in frames]
    assert order == sorted(order) and len(set(order)) == len(order), order
    for k in order:
        waiting = Q.unqueued(records, k)
        assert not waiting, f"Record {k} draws instances {waiting} before their entries are pushed."
    g = Geometry(stage, trace, frames)
    draw = make_draw(g, trace)
    out = []
    for n, f in enumerate(frames, 1):
        name = f"{NAMES[stage]}-k{n}"
        c = A.new_canvas(name, CANVAS_H, f"SimRL stage {stage}: {name}")
        draw(c, f)
        rec = records[f["index"]]
        out.append({"file": A.save(c), "svg": f"{name}.svg", "record": f["index"],
                    "op": rec["op"], "clock": rec["t"], "caption": f["caption"]})
    return out


def main():
    stages = [int(sys.argv[1])] if len(sys.argv) > 1 else [3, 4]
    for stage in stages:
        for entry in render(stage, A.load(stage)):
            print(entry)


if __name__ == "__main__":
    main()
