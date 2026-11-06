"""Pure queries over a replay trace, shared by `verify()` and the keyframe renderers.

The replay asserts a phenomenon happened and the renderer draws the moment it
happened. Both ask through these functions, so the frame that is drawn is the
frame that was verified: a renderer can never pick a different moment from the
one the check passed on.

Nothing here imports SimRL. A record is a dict from `replay_stages.py`:
`{"seq", "op", "t", "state", **payload}`.
"""
from __future__ import annotations


def request_in(state, rid):
    """The request `rid` as one instance currently holds it, or None."""
    for inst in state["instances"]:
        for r in inst["running"] + inst["waiting"]:
            if r["rid"] == rid:
                return r
    return None


def following(records, lo, stop=("pop", "engine_exit")):
    """Records after index `lo` up to, not including, the next `stop` op."""
    out = []
    for rec in records[lo + 1:]:
        if rec["op"] in stop:
            break
        out.append(rec)
    return out


def next_op(records, lo, op, **match):
    """Index of the first record after `lo` with this op and payload, or None."""
    for j in range(lo + 1, len(records)):
        rec = records[j]
        if rec["op"] == op and all(rec.get(k) == v for k, v in match.items()):
            return j
    return None


def prev_op(records, hi, op):
    """Index of the last record before `hi` with this op, or None."""
    for j in range(hi - 1, -1, -1):
        if records[j]["op"] == op:
            return j
    return None


def pushed(records, j):
    """Index of the push that queues the event speculated at record `j`."""
    rec = records[j]
    assert rec["op"] == "speculate", f"Record {j} is a {rec['op']!r}, not a speculate."
    k = next_op(records, j, "push", entry=[rec["event"]["t"], "ROLLOUT_INSTANCE", rec["instance"]])
    assert k is not None, f"The event speculated at record {j} is never pushed."
    return k


def unqueued(records, k):
    """Instances whose speculation at record `k` has no queue entry yet.

    Record `k` falls between such an instance's `speculate` and the `push` of
    its entry, so a frame drawn there shows a queue that is missing that entry.
    """
    out = []
    for i, inst in enumerate(records[k]["state"]["instances"]):
        if inst["speculation"] is None:
            continue
        j = next((j for j in range(k, -1, -1)
                  if records[j]["op"] == "speculate" and records[j]["instance"] == i), None)
        assert j is not None, f"Instance {i} holds a speculation at record {k} it never made."
        if pushed(records, j) > k:
            out.append(i)
    return out


# --------------------------------------------------------------------- stage 1


def chunked_prefill(records):
    """A committed iteration that decoded the running batch and spent the rest
    of its budget on a prompt it still could not finish. Returns its index."""
    prev = None
    for i, rec in enumerate(records):
        if rec["op"] != "commit":
            continue
        inst = rec["state"]["instances"][0]
        now = {r["rid"]: r for r in inst["running"] + inst["waiting"]}
        if prev is not None:
            decoded = [rid for rid, r in now.items()
                       if rid in prev and r["generated"] > prev[rid]["generated"]]
            partial = [rid for rid, r in now.items()
                       if rid in prev and prev[rid]["prefilled"] < r["prefilled"] < r["prompt_len"]]
            if decoded and partial:
                return i
        prev = now
    return None


def speculation_base(records, i):
    """For the commit at `i`, the last record before its event was speculated.

    That is the committed state the event was produced from: the previous commit
    is not, because the router may have placed work in between.
    """
    inst = records[i]["instance"]
    for j in range(i - 1, -1, -1):
        rec = records[j]
        if rec["op"] == "speculate" and rec["instance"] == inst:
            assert rec["event"] == records[i]["event"], (j, i)
            return j - 1
    raise AssertionError(f"commit {i} has no speculation")


def iteration_tokens(records, i):
    """What the committed event at `i` spent its token budget on, read off the
    difference to the state it was speculated from: `{rid: (decode, prefill)}`.

    `prefill` counts context that became resident, including any part a prefix
    hit covered without computing it.
    """
    j = speculation_base(records, i)
    before = {r["rid"]: r for inst in records[j]["state"]["instances"]
              for r in inst["running"] + inst["waiting"]}
    out = {}
    for inst in records[i]["state"]["instances"]:
        for r in inst["running"] + inst["waiting"]:
            b = before.get(r["rid"])
            if b is None:
                continue
            decode = r["generated"] - b["generated"]
            prefill = (r["prefilled"] - b["prefilled"]) - decode
            if decode or prefill:
                out[r["rid"]] = (decode, prefill)
    return out


def victim_hit(records):
    """A preempted request that later re-prefills onto blocks it left cached.

    Returns `(preempt commit index, first committed index showing the hit, rid,
    tokens)` or None.
    """
    for i, rec in enumerate(records):
        if rec["op"] != "commit" or not rec["event"]["preempted"]:
            continue
        rid = rec["event"]["preempted"][0]
        base = request_in(rec["state"], rid)
        for j in range(i + 1, len(records)):
            if records[j]["op"] != "commit":
                continue
            now = request_in(records[j]["state"], rid)
            if now is not None and base is not None and now["hit"] > base["hit"]:
                return i, j, rid, now["hit"] - base["hit"]
    return None


# --------------------------------------------------------------------- stage 2


def completion_rolls_back_other(records):
    """Instance A's completion pops, instance B's speculation is rolled back,
    the fleet is aligned, and the router places work. Returns the pop index."""
    for i, rec in enumerate(records):
        if rec["op"] != "pop" or rec["entry"][1] != "ROLLOUT_INSTANCE":
            continue
        a = rec["entry"][2]
        spec = rec["state"]["instances"][a]["speculation"]
        if spec is None or spec["kind"] != "REQUEST_COMPLETE":
            continue
        after = following(records, i)
        ops = [r["op"] for r in after]
        rb = [r for r in after if r["op"] == "rollback"]
        if not rb or "dispatch" not in ops or "align" not in ops:
            continue
        if any(ev[0] != a for ev in rb[0]["events"]) and \
                ops.index("rollback") < ops.index("dispatch"):
            return i
    return None


def fleet_story(records):
    """The whole of stage 2's story, located record by record, or None.

    Instance `a` holds a completion speculation and instance `b` a preempt one.
    The completion pops, `b`'s speculation is rolled back, the router places a
    request on `a`, and both speculate again with `a` reaching its next
    completion past an iteration it committed on the way. Then `b`'s preempt
    pops, `a`'s speculation is rolled back, and the router takes the victim back
    and places it on `a`.

    Returns `{name: record index}` plus `a`, `b` and the two rids, or None.
    """
    for p, rec in enumerate(records):
        if rec["op"] != "pop" or rec["entry"][1] != "ROLLOUT_INSTANCE":
            continue
        a = rec["entry"][2]
        specs = [i["speculation"] for i in rec["state"]["instances"]]
        if len(specs) != 2 or any(sp is None for sp in specs):
            continue
        b = 1 - a
        if specs[a]["kind"] != "REQUEST_COMPLETE" or specs[b]["kind"] != "PREEMPT":
            continue
        t_a, t_b = specs[a]["t"], specs[b]["t"]
        if not t_a < t_b:
            continue
        both = prev_op(records, p, "push")
        commit = next_op(records, p, "commit", instance=a)
        rb = next_op(records, p, "rollback")
        if commit is None or rb is None or records[rb]["events"] != [[b, "PREEMPT", t_b]]:
            continue
        align = next_op(records, rb, "align")
        place = next_op(records, align, "dispatch")
        if place is None or [pl[1] for pl in records[place]["placed"]] != [a]:
            continue
        again = next((j for j in range(place + 1, len(records))
                      if records[j]["op"] == "speculate" and records[j]["instance"] == a
                      and records[j]["event"]["kind"] != "ITERATION_DONE"), None)
        iteration = next_op(records, place, "commit", instance=a)
        if again is None or iteration is None or iteration > again or \
                records[iteration]["event"]["kind"] != "ITERATION_DONE" or \
                records[again]["state"]["instances"][b]["speculation"] != specs[b]:
            continue
        pop_b = next_op(records, again, "pop")
        if records[pop_b]["entry"] != [t_b, "ROLLOUT_INSTANCE", b]:
            continue
        cross = next_op(records, pop_b, "cross_instance")
        commit_b = next_op(records, pop_b, "commit", instance=b)
        rb2 = next_op(records, pop_b, "rollback")
        if cross is None or commit_b is None or rb2 is None or \
                [ev[0] for ev in records[rb2]["events"]] != [a]:
            continue
        align2 = next_op(records, rb2, "align")
        reclaim = next_op(records, align2, "reclaim")
        victim = records[commit_b]["event"]["preempted"]
        if reclaim is None or len(victim) != 1 or \
                [r[0] for r in records[reclaim]["taken"]] != victim:
            continue
        place2 = next_op(records, reclaim, "dispatch")
        if place2 is None or records[place2]["placed"] != [[victim[0], a]]:
            continue
        return dict(a=a, b=b, victim=victim[0], pop=p, both=both, commit=commit, rollback=rb,
                    align=align, dispatch=place, iteration=iteration, again=again,
                    pop_b=pop_b, commit_b=commit_b, rollback_b=rb2, align_b=align2,
                    reclaim=reclaim, dispatch_b=place2)
    return None


# --------------------------------------------------------------------- stage 3


def deadline_rollback(records):
    """The training entry pops while at least one instance holds a
    speculation. That is rolled back, the fleet aligns to the deadline, and the
    weights publish. Returns the pop index."""
    for i, rec in enumerate(records):
        if rec["op"] != "pop" or rec["entry"][1] != "TRAINING_SYSTEM":
            continue
        after = following(records, i, stop=("pop",))
        ops = [r["op"] for r in after]
        rb = [r for r in after if r["op"] == "rollback"]
        aligned = [r for r in after if r["op"] == "align" and r["to"] == rec["entry"][0]]
        if rb and rb[0]["events"] and aligned and "publish" in ops:
            return i
    return None


# --------------------------------------------------------------------- stage 4


def park_touches_only_proxy(records, rid=None):
    """A completion parks a trajectory. Before the next pop the fleet is not
    rolled back, only the agent proxy is re-asked, and another instance holds
    its speculation through it.

    Returns `(park index, untouched instance id)` for `rid`'s park, or for the
    first qualifying park when `rid` is None.
    """
    for i, rec in enumerate(records):
        if rec["op"] != "park" or (rid is not None and rec["rid"] != rid):
            continue
        start = prev_op(records, i, "pop")
        window = records[start:i + 1] + following(records, i)
        ops = [r["op"] for r in window]
        if "rollback" in ops or "agent_invalidate" not in ops:
            continue
        owner = records[start]["entry"][2]
        before = records[start]["state"]["instances"]
        after = window[-1]["state"]["instances"]
        others = [k for k in range(len(before)) if k != owner
                  and before[k]["speculation"] is not None
                  and before[k]["speculation"] == after[k]["speculation"]]
        if others:
            return i, others[0]
    return None


def tool_return_rolls_back(records):
    """A tool return pops while an instance holds a speculation, which is rolled
    back before the trajectory is resumed. Returns `(pop index, rid)`."""
    for i, rec in enumerate(records):
        if rec["op"] != "pop" or rec["entry"][1] != "AGENT_PROXY":
            continue
        after = following(records, i)
        rb = [r for r in after if r["op"] == "rollback"]
        ret = [r for r in after if r["op"] == "tool_return"]
        if rb and rb[0]["events"] and ret:
            return i, ret[0]["rid"]
    return None


def resume_hit(records, rid):
    """After `rid`'s tool return, the first committed record where its prefix-hit
    counter has grown. Returns `(index, tokens)` or `(None, 0)`."""
    returned = next((i for i, r in enumerate(records)
                     if r["op"] == "tool_return" and r["rid"] == rid), None)
    if returned is None:
        return None, 0
    base = request_in(records[returned]["state"], rid)
    base_hit = 0 if base is None else base["hit"]
    for j in range(returned + 1, len(records)):
        if records[j]["op"] != "commit":
            continue
        now = request_in(records[j]["state"], rid)
        if now is not None and now["hit"] > base_hit:
            return j, now["hit"] - base_hit
    return None, 0


def hit_is_own(records, i, rid):
    """Whether the prefix hit `rid` shows at record `i` can only be its own blocks.

    A prompt block is keyed by its source group and shared with siblings, a
    response block by rid. So the hit is the request's own exactly when no other
    request of the same source group was ever on that instance up to `i`.
    """
    req = request_in(records[i]["state"], rid)
    inst, group = req["instance"], req["source_group"]
    for rec in records[:i + 1]:
        held = rec["state"]["instances"][inst]
        for r in held["running"] + held["waiting"]:
            if r["rid"] != rid and r["source_group"] == group:
                return False
    return True
