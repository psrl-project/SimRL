"""Stage 2 keyframes: two instances speculate, commit, roll back and re-route.

The sequence follows one story through the real replay, record by record. Both
instances speculate. The earliest entry pops and commits. The other instance's
speculation is rolled back and aligned. The router places a request. Both
speculate again. The next entry is a preempt that commits and sends its victim
back to the router. The other instance's speculation is rolled back. The router
places the victim on that instance.

Every record is located by `trace_query.fleet_story`, the function `verify()`
passed on, so the frames drawn are the frames verified. Every number drawn or
captioned is read off the trace.

How a card reads. An instance that holds a speculation has already executed the
event, so the live engine state is the state after it. The card shows two views
of that, both from the trace: the committed state the instance was in before the
event (what a rollback returns to) and the most the event ever held, which is
the state at its end just before it retired or evicted anything. Colour carries
one bit, committed versus speculated, the same two colours everywhere (requests,
KV blocks alike), and solid versus dashed repeats the same distinction:

- Solid blue, from the left, is committed.
- Dashed gold with a lighter fill exists only because of the speculation, and is
  drawn to the right of the committed part.

So a request that completes in the speculated state is drawn generated to its
end, and the KV row fills from the left with the committed blocks and then the
speculated ones, the free slots staying on the right.

A request is identified by its "r<id>" label, not by a colour of its own, and a
keyframe is never drawn with the clock resting on a bare ITERATION_DONE: the
committed trail only marks completions, preemptions and rollbacks, and every
speculation shown targets the next one of those (or a training deadline, or a
tool call), never a plain iteration.

Run `python anim_fleet_story.py` to draw the story.
"""
from __future__ import annotations

import math
import sys

sys.dont_write_bytecode = True

import anim_common as A  # noqa: E402
import trace_query as Q  # noqa: E402
from anim_common import num, rids  # noqa: E402
from anim_fleet import describe, stamp  # noqa: E402
from canvas import BLUE, GOLD, INK, LINE, MUTED, PALE_BLUE, PALE_GOLD, RED, TEAL, WHITE, mix  # noqa: E402

NAME = "fleet"

MARGIN = A.MARGIN
AX = 214
PANEL_X, PANEL_W = 1160, 415
AW = PANEL_X - 40 - AX
CLOCK_Y = 14
LANE_Y = (118, 200)
AXIS_Y = 262
CARD_Y = 326
CARD_W, CARD_GAP = 535, 30
CARD_H = 306
MAX_ROWS = 2
ROW_H = 66
CELL_W, CELL_GAP = 15, 3
BLOCK_W, BLOCK_GAP = 50, 6
ROUTER_H = 194
CANVAS_H = 704
R_DONE, R_PREEMPT, R_DOT = 14, 14, 8

YELLOW, YELLOW_EDGE = "#F2C230", "#B48A00"
# Request colours stay clear of the lane colours (blue committed, gold
# speculated, teal done, red rolled back or preempted), so a coloured block is
# never mistaken for a lane state.
COLORS = {0: "#8A5A9B", 1: "#2C9CB5", 2: "#7C8A2C", 3: "#C0568A", 4: "#8C6A4F"}


def color_of(rid):
    return COLORS[rid]


# --------------------------------------------------------------------- the story


def story_frames(trace):
    """The keyframes: the record each is drawn from, what to highlight, and
    its caption, all read off the trace."""
    records = trace["records"]
    cfg = trace["meta"]["config"]
    s = Q.fleet_story(records)
    assert s is not None
    a, b, v = s["a"], s["b"], s["victim"]
    cap = cfg["kv_blocks"]
    pop = records[s["pop"]]["state"]
    spec_a, spec_b = pop["instances"][a]["speculation"], pop["instances"][b]["speculation"]
    ta, tb = spec_a["t"], spec_b["t"]
    done_a = spec_a["completed"]
    peak_a = {r["rid"]: r for r in pop["instances"][a]["peak"]["reqs"]}
    freed_a = sum(peak_a[r]["blocks"] for r in done_a)
    peak_b = {r["rid"]: r for r in pop["instances"][b]["peak"]["reqs"]}
    victim_blocks, victim_gen = peak_b[v]["blocks"], peak_b[v]["generated"]
    victim_ctx = peak_b[v]["prompt_len"] + victim_gen
    placed = records[s["dispatch"]]["placed"]
    (new_rid, new_inst), = placed
    again = records[s["again"]]
    spec_a2 = again["state"]["instances"][a]["speculation"]
    t_iter = records[s["iteration"]]["t"]
    aligned = records[s["align"]]["state"]["instances"][b]
    (back_rid, back_inst), = records[s["reclaim"]]["taken"]
    (put_rid, put_inst), = records[s["dispatch_b"]]["placed"]
    assert (new_inst, back_rid, back_inst, put_rid, put_inst) == (a, v, b, v, a)
    assert spec_a2["completed"] == [new_rid]

    def frame(key, **kw):
        # A bet named by its `speculate` is drawn at its `push`, so the queue lists it.
        index = Q.pushed(records, s[key]) if records[s[key]]["op"] == "speculate" else s[key]
        return dict(index=index, **kw)

    return [
        frame("both", focus={"queue": True, "lanes": (a, b)},
              caption=(f"At t = {num(records[s['both']]['t'])} both instances have speculated: "
                       f"instance {a} to t = {num(ta)} where {rids(done_a)} complete, and "
                       f"instance {b} to t = {num(tb)} where its full pool preempts r{v}.")),
        frame("commit", popped=records[s["pop"]]["entry"], focus={"lanes": (a,)},
              mark={a: records[s["commit"]]["event"]},
              caption=(f"The earliest entry, t = {num(ta)} on instance {a}, pops and commits: "
                       f"{rids(done_a)} complete and free {freed_a} blocks.")),
        frame("align", popped=records[s["pop"]]["entry"], focus={"lanes": (b,)},
              rolled=s["rollback"],
              caption=(f"The router can now place work, so instance {b}'s speculation to "
                       f"t = {num(tb)} is rolled back and instance {b} is aligned to "
                       f"t = {num(records[s['align']]['to'])}, holding {aligned['kv_used']} of "
                       f"{cap} blocks.")),
        frame("dispatch", focus={"router": True}, placed=placed,
              caption=(f"The router places r{new_rid} on instance {new_inst}, which instance "
                       f"{b}'s rolled back speculation could not have known about.")),
        frame("again", focus={"queue": True, "lanes": (a, b)},
              caption=(f"Both speculate again: instance {a} commits the prefill iteration of "
                       f"r{new_rid} at t = {num(t_iter)} and speculates to t = "
                       f"{num(spec_a2['t'])} where r{new_rid} completes, and instance {b} to "
                       f"t = {num(tb)} where r{v} is preempted.")),
        frame("commit_b", popped=records[s["pop_b"]]["entry"], focus={"lanes": (b,)},
              mark={b: records[s["commit_b"]]["event"]},
              caption=(f"At t = {num(tb)} the preempt on instance {b} pops and commits: r{v} "
                       f"loses its {victim_blocks} blocks and keeps its {victim_gen} generated "
                       f"tokens.")),
        frame("align_b", popped=records[s["pop_b"]]["entry"], focus={"lanes": (a,)},
              rolled=s["rollback_b"],
              caption=(f"A preempt can hand work to another instance, so instance {a}'s "
                       f"speculation to t = {num(spec_a2['t'])} is rolled back and the fleet is "
                       f"aligned to t = {num(records[s['align_b']]['to'])}.")),
        frame("reclaim", focus={"router": True},
              note=(f"r{back_rid} leaves instance {back_inst}", RED),
              caption=(f"The router takes r{back_rid} back from instance {back_inst} and may place "
                       f"it elsewhere, because the replay sets max_waiting_after_preempt to 0 "
                       f"and turns trajectory stickiness off.")),
        frame("dispatch_b", focus={"router": True}, placed=records[s["dispatch_b"]]["placed"],
              caption=(f"The router places r{put_rid} on instance {put_inst}, where it must "
                       f"prefill its {victim_ctx} tokens again.")),
    ]


# --------------------------------------------------------------------- card model


def live_rows(inst):
    """Rows for the requests an instance holds right now, from the trace's live
    state: the block count is the pool slots that name the request."""
    owned = {}
    for blk in inst["blocks"]:
        if blk["owner"] is not None:
            owned[blk["owner"]] = owned.get(blk["owner"], 0) + 1
    return [{"rid": r["rid"], "prompt_len": r["prompt_len"], "target": r["target"],
             "generated": r["generated"], "prefilled": r["prefilled"], "running": running,
             "blocks": owned.get(r["rid"], 0), "preemptions": r["preemptions"]}
            for running, group in ((True, inst["running"]), (False, inst["waiting"]))
            for r in group]


def card_rows(inst):
    """Each request a card shows: its committed state and the state the
    speculation takes it to. Without a speculation the two are the same."""
    if inst["has_speculation"]:
        base = inst["committed"]["reqs"]
        end = inst["peak"]["reqs"] if inst["peak"] is not None else live_rows(inst)
    else:
        base = end = live_rows(inst)
    base_by = {r["rid"]: r for r in base}
    end_by = {r["rid"]: r for r in end}
    out = []
    for rid in [r["rid"] for r in base] + [r["rid"] for r in end if r["rid"] not in base_by]:
        c, e = base_by.get(rid), end_by.get(rid)
        e = e or c
        ref = c or e
        row = {"rid": rid, "prompt": ref["prompt_len"], "target": ref["target"],
               "g_c": c["generated"] if c else 0, "g_s": e["generated"],
               "b_c": c["blocks"] if c else 0, "b_s": e["blocks"],
               "running": c["running"] if c else False,
               "preemptions": c["preemptions"] if c else 0}
        assert row["g_s"] >= row["g_c"] and row["b_s"] >= row["b_c"], row
        out.append(row)
    assert len(out) <= MAX_ROWS, out
    return out


def committed_events(records, k, i):
    """Instance `i`'s committed events up to record `k`, in order."""
    return [rec["event"] for rec in records[:k + 1]
            if rec["op"] == "commit" and rec["instance"] == i]


def frontier(inst):
    return inst["committed"]["t_local"] if inst["has_speculation"] else inst["t_local"]


# --------------------------------------------------------------------- lanes


def marker(c, x, y, kind, hollow=True, crossed=False, color=None):
    if kind == "ITERATION_DONE":
        c.circle(x, y, R_DOT, YELLOW, stroke=YELLOW_EDGE, width=2)
        return
    tone = RED if kind == "PREEMPT" else TEAL
    color = RED if crossed else (color or tone)
    if kind == "PREEMPT":
        r = R_PREEMPT
        c.polygon([(x, y - r - 1), (x + r, y + r - 4), (x - r, y + r - 4)],
                  WHITE if hollow else color, stroke=color, width=2.4)
    else:
        c.circle(x, y, R_DONE, WHITE if hollow else color, stroke=color, width=2.6)
    if crossed:
        for dx in (-9, 9):
            c.polyline([(x + dx, y - 9), (x - dx, y + 9)], RED, 3.0)


def tx(t, tmax):
    return AX + (t / tmax) * AW


def draw_lanes(c, records, f, tmax):
    k = f["index"]
    state = records[k]["state"]
    t_now = state["t"]
    focus = f.get("focus", {})
    rolled = {}
    if f.get("rolled") is not None:
        rolled = {i: (kind, t) for i, kind, t in records[f["rolled"]]["events"]}
    marks = f.get("mark", {})
    cursor = tx(t_now, tmax)

    for i, inst in enumerate(state["instances"]):
        y = LANE_Y[i]
        if i in focus.get("lanes", ()):
            c.rect(MARGIN - 10, y - 30, AX + AW - MARGIN + 30, 60, fill=PALE_GOLD, radius=10,
                   outline=False)
        c.text(MARGIN, y - 15, f"instance {i}", A.LABEL, INK, bold=True)
        c.rule(AX, y, AX + AW, LINE, 1.8)
        front = frontier(inst)
        c.rect(AX, y - 8, max(tx(front, tmax) - AX, 4), 16, fill=PALE_BLUE, radius=8,
               stroke=BLUE, width=1.6)
        spec = inst["speculation"]
        if i in rolled:
            kind, at = rolled[i]
            c.dashes(tx(front, tmax), y, tx(at, tmax), y, RED, 2.6, dash=9, gap=7)
            marker(c, tx(at, tmax), y, kind, crossed=True)
            stamp(c, tx(at, tmax), y + 18, f"t = {num(at)} rolled back", RED, cursor)
        elif spec is not None:
            c.dashes(tx(front, tmax), y, tx(spec["t"], tmax), y, GOLD, 2.6, dash=9, gap=7)
            marker(c, tx(spec["t"], tmax), y, spec["kind"], color=GOLD)
            stamp(c, tx(spec["t"], tmax), y + 18, f"t = {num(spec['t'])} · {describe(spec)}",
                  GOLD, cursor)
        for ev in committed_events(records, k, i):
            if ev["kind"] == "ITERATION_DONE":
                continue
            x = tx(ev["t"], tmax)
            marker(c, x, y, ev["kind"], hollow=False)
        if i in marks:
            ev = marks[i]
            stamp(c, tx(ev["t"], tmax), y + 18, describe(ev),
                  RED if ev["kind"] == "PREEMPT" else TEAL, cursor)

    c.rule(AX, AXIS_Y, AX + AW, LINE, 1.8)
    for t in range(0, tmax + 1, 2):
        c.vrule(tx(t, tmax), AXIS_Y, AXIS_Y + 9, LINE, 1.6)
        c.text_center(tx(t, tmax), AXIS_Y + 14, str(t), A.TICK, MUTED)
    c.text(MARGIN, AXIS_Y + 12, "time", A.TICK, MUTED)
    c.dashes(cursor, CLOCK_Y + 46, cursor, AXIS_Y - 2, TEAL, 3.0, dash=10, gap=7)
    A.clock_chip(c, cursor, CLOCK_Y, t_now)


# --------------------------------------------------------------------- cards


def tone_cell(c, x, y, w, h, color, speculated, label=None):
    """One cell of a bar or of the KV row. Solid fill is committed. A dashed
    outline over a lighter fill exists only because of the speculation."""
    if speculated:
        c.dashed_rect(x, y, w, h, color, 1.8, fill=mix(color, WHITE, 0.86), dash=5, gap=4)
    else:
        c.rect(x, y, w, h, fill=mix(color, WHITE, 0.45), radius=3, stroke=color, width=1.6)
    if label:
        c.box_text(x, y, w, h, label, A.CARD_NOTE, color if speculated else INK, bold=True)


def request_status(row, event, preempted_here):
    """The second line of a request's row, and its colour. `preempted_here` is
    the requests this instance has already committed a preemption of."""
    p = f"prompt {row['prompt']}"
    rid = row["rid"]
    if event is not None and rid in event["completed"]:
        return f"{p}, completes at t = {num(event['t'])}", TEAL
    if event is not None and rid in event["preempted"]:
        return f"{p}, preempted at t = {num(event['t'])}", RED
    if not row["running"] and rid in preempted_here:
        return f"{p}, preempted, its KV is freed", RED
    if not row["running"] and row["g_c"]:
        return f"{p}, prefill {row['prompt'] + row['g_c']} tokens again", MUTED
    if not row["running"]:
        return f"{p}, waiting", MUTED
    return p, MUTED


def draw_request(c, x, y, row, event, preempted_here):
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
    text, tone = request_status(row, event, preempted_here)
    c.text(bx, y + 34, text, A.CARD_NOTE, tone, maxw=CARD_W - 40 - 48)


def kv_note(inst, rows):
    """What the speculated event does to the pool, as one line, saying that it
    is still a future because the speculation has not been committed."""
    ev = inst["speculation"]
    if ev is None:
        return None
    by_rid = {r["rid"]: r for r in rows}
    if ev["completed"]:
        freed = sum(by_rid[r]["b_s"] for r in ev["completed"])
        return (f"if it holds, t = {num(ev['t'])}: {rids(ev['completed'])} done, "
                f"{freed} freed"), TEAL
    if ev["preempted"]:
        freed = sum(by_rid[r]["b_s"] for r in ev["preempted"])
        return (f"if it holds, t = {num(ev['t'])}: {rids(ev['preempted'])} preempted, "
                f"{freed} freed"), RED
    return None


def draw_kv(c, x, y, rows, cap):
    for slot in range(cap):
        c.rect(x + slot * (BLOCK_W + BLOCK_GAP), y, BLOCK_W, BLOCK_W - 6, fill=WHITE, radius=4,
               stroke=LINE, width=1.4)
    slot = 0
    for speculated in (False, True):
        for row in rows:
            n = (row["b_s"] - row["b_c"]) if speculated else row["b_c"]
            for _ in range(n):
                assert slot < cap, "more blocks drawn than the pool holds"
                tone_cell(c, x + slot * (BLOCK_W + BLOCK_GAP), y, BLOCK_W, BLOCK_W - 6,
                          GOLD if speculated else BLUE, speculated, label=f"r{row['rid']}")
                slot += 1


def draw_cards(c, records, f, cap):
    k = f["index"]
    state = records[k]["state"]
    for i, inst in enumerate(state["instances"]):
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
        rows = card_rows(inst)
        used_c, used_s = sum(r["b_c"] for r in rows), sum(r["b_s"] for r in rows)
        kv = f"KV {used_c} → {used_s} of {cap}" if used_s != used_c else f"KV {used_c} of {cap}"
        c.text_right(x + CARD_W - 20, y + 18, kv, A.CARD_BODY,
                     RED if used_s >= cap else MUTED, bold=used_s >= cap)
        event = inst["speculation"]
        if not rows:
            last = committed_events(records, k, i)
            done = [e for e in last if e["completed"]]
            msg = (f"{rids(done[-1]['completed'])} completed at t = {num(done[-1]['t'])}"
                   if done and done[-1] is last[-1] else "idle")
            c.text(x + 20, y + 64, msg, A.CARD_BODY, MUTED)
        preempted_here = {r for e in committed_events(records, k, i) for r in e["preempted"]}
        for n, row in enumerate(rows):
            draw_request(c, x + 20, y + 64 + n * ROW_H, row, event, preempted_here)
        draw_kv(c, x + 20, y + 64 + MAX_ROWS * ROW_H + 10, rows, cap)
        note = kv_note(inst, rows)
        if note is not None:
            c.text(x + 20, y + CARD_H - 44, note[0], A.CARD_NOTE, note[1], maxw=CARD_W - 40)


# --------------------------------------------------------------------- chrome


def example_panel(c, x, y, w, h, workload, cap, bs):
    """The example, strictly: every request's prompt and target tokens, and the
    block and pool sizes the card counts are made of."""
    c.rect(x, y, w, h, fill=WHITE, outline=True)
    c.text(x + 20, y + 8, "prompt + target tokens", A.PANEL_NOTE, MUTED)
    for n, row in enumerate(workload):
        col, line = divmod(n, 3)
        c.text(x + 20 + col * 190, y + 44 + line * 36, f"r{row['rid']}  {row['prompt_len']} + "
               f"{row['target']}", A.PANEL_BODY, INK, bold=True)
    c.text(x + 20, y + h - 76, f"1 block = {bs} tokens", A.PANEL_NOTE, INK, bold=True)
    c.text(x + 20, y + h - 42, f"pool = {cap} blocks per instance", A.PANEL_NOTE, INK)


def legend(c, y):
    items = [(A.swatch(PALE_BLUE, BLUE), "committed", BLUE),
             (A.dash_swatch(GOLD), "speculated", GOLD),
             (lambda c, x, y: (marker(c, x + 14, y, "REQUEST_COMPLETE", color=TEAL), 28)[1],
              "request done", TEAL),
             (lambda c, x, y: (marker(c, x + 14, y, "PREEMPT", color=RED), 28)[1],
              "preempt", RED),
             (lambda c, x, y: (marker(c, x + 14, y, "REQUEST_COMPLETE", crossed=True), 28)[1],
              "rolled back", RED)]
    A.draw_legend(c, items, y)


def make_draw(trace, tmax):
    records = trace["records"]
    cfg = trace["meta"]["config"]
    cap, bs = cfg["kv_blocks"], cfg["block_size"]
    first = records[0]["state"]
    workload = sorted(
        {r["rid"]: r for rec in records for inst in rec["state"]["instances"]
         for r in inst["running"] + inst["waiting"]}.values(), key=lambda r: r["rid"])
    assert [r["rid"] for r in workload] == sorted(COLORS), "every request needs a colour"
    del first

    def draw(c, f, queue_rows):
        state = records[f["index"]]["state"]
        focus = f.get("focus", {})
        draw_lanes(c, records, f, tmax)
        draw_cards(c, records, f, cap)
        bottom = A.queue_panel(c, PANEL_X, CLOCK_Y, PANEL_W, queue_rows, state["queue"],
                               popped=f.get("popped"), focus=focus.get("queue", False),
                               note_size=A.PANEL_NOTE)
        router_y = bottom + 16
        A.router_panel(c, PANEL_X, router_y, PANEL_W, ROUTER_H, state, placed=f.get("placed"),
                       focus=focus.get("router", False), note=f.get("note"))
        top = router_y + ROUTER_H + 16
        example_panel(c, PANEL_X, top, PANEL_W, CARD_Y + CARD_H - top, workload, cap, bs)
        legend(c, CARD_Y + CARD_H + 32)

    return draw


def render(trace):
    """Draw the story's keyframes and return their manifest entries."""
    records = trace["records"]
    frames = story_frames(trace)
    order = [f["index"] for f in frames]
    assert order == sorted(order) and len(set(order)) == len(order), order
    for k in order:
        waiting = Q.unqueued(records, k)
        assert not waiting, f"Record {k} draws instances {waiting} before their entries are pushed."
    drawn = [0.0]
    for f in frames:
        st = records[f["index"]]["state"]
        drawn.append(st["t"])
        drawn += [i["speculation"]["t"] for i in st["instances"] if i["speculation"]]
        if f.get("rolled") is not None:
            drawn += [t for _, _, t in records[f["rolled"]]["events"]]
    tmax = 2 * math.ceil((max(drawn) + 1) / 2)
    queue_rows = max(len(records[f["index"]]["state"]["queue"]) + bool(f.get("popped"))
                     for f in frames)
    draw = make_draw(trace, tmax)
    out = []
    for n, f in enumerate(frames, 1):
        name = f"{NAME}-k{n}"
        c = A.new_canvas(name, CANVAS_H, f"SimRL stage 2: {name}")
        draw(c, f, queue_rows)
        rec = records[f["index"]]
        out.append({"file": A.save(c), "svg": f"{name}.svg", "record": f["index"],
                    "op": rec["op"], "clock": rec["t"], "caption": f["caption"]})
    return out


def main():
    for entry in render(A.load(2)):
        print(entry)


if __name__ == "__main__":
    main()
