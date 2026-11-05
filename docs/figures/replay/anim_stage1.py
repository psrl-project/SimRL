"""Stage 1 keyframes: inside one rollout instance.

One engine, so the view is its interior: what it runs, what waits, and what the
KV pool holds, next to the shared queue, the router and the event just
committed. Three moments, each located in the trace by the same query the
replay's `verify()` passed on:

- `engine-k1` shows chunked prefill, with a prompt longer than the token budget.
- `engine-k2` shows the pool overflowing and a request being preempted.
- `engine-k3` shows the victim re-prefilling and hitting blocks it left cached.

Run `python anim_stage1.py` to draw them.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import anim_common as A  # noqa: E402
import trace_query as Q  # noqa: E402
from canvas import (  # noqa: E402
    BLUE,
    GOLD,
    INK,
    LINE,
    MUTED,
    PALE_BLUE,
    PALE_GOLD,
    PALE_RED,
    PALE_TEAL,
    RED,
    TEAL,
    WHITE,
    mix,
)

STAGE = 1
HEIGHT = 712

LEFT, BAR_W = 40, 560
RUN_Y, WAIT_Y = 84, 268
POOL_Y = 458
SIDE_X, SIDE_W = 1010, 550
QUEUE_ROWS = 2
EVENT_Y = 194
ROUTER_Y, ROUTER_H = 460, 182
LEGEND_Y = HEIGHT - 40
MAX_ROWS = 2


# --------------------------------------------------------------------- frames


def iteration_lines(records, i):
    """What the committed iteration at `i` spent its budget on, as panel lines.

    Every number is a difference between two committed snapshots.
    """
    budget = None
    lines = []
    tokens = Q.iteration_tokens(records, i)
    j = Q.speculation_base(records, i)
    computed = 0
    for rid, (decode, prefill) in sorted(tokens.items()):
        before = Q.request_in(records[j]["state"], rid)
        now = Q.request_in(records[i]["state"], rid)
        hit = now["hit"] - before["hit"]
        if decode:
            lines.append((f"decode r{rid}:  {decode} token{'s' * (decode != 1)}", BLUE))
            computed += decode
        if hit:
            lines.append((f"cache hit r{rid}:  {hit} tokens, not computed", TEAL))
        if prefill - hit > 0:
            lines.append((f"prefill r{rid}:  {prefill - hit} tokens", GOLD))
            computed += prefill - hit
    return lines, computed, budget


def preempt_lines(records, i):
    """The decode segment that ended in a preemption, and what the victim lost."""
    rec = records[i]
    j = Q.speculation_base(records, i)
    victim = rec["event"]["preempted"][0]
    lines = []
    for rid in sorted({r["rid"] for inst in rec["state"]["instances"]
                       for r in inst["running"] + inst["waiting"]}):
        before = Q.request_in(records[j]["state"], rid)
        now = Q.request_in(rec["state"], rid)
        if before is not None and now["generated"] > before["generated"]:
            n = now["generated"] - before["generated"]
            lines.append((f"decode r{rid}:  {n} tokens", BLUE))
    # How many blocks the victim held at the instant it was evicted is not in
    # the trace (the segment ran inside one speculation), so only what the
    # committed state shows is stated: which freed blocks still carry its hashes.
    owners = A.last_owners(records, i)
    cached = sum(1 for b in rec["state"]["instances"][0]["blocks"]
                 if b["ref"] == 0 and b["cached"] and owners.get((0, b["id"])) == victim)
    lines.append((f"out of KV blocks:  r{victim} preempted", RED))
    lines.append((f"its blocks freed, {cached} keep their hashes", TEAL))
    return lines, victim, cached


def keyframes(trace):
    """The three moments, located by the queries `verify()` checked."""
    records = trace["records"]
    budget = trace["meta"]["config"]["token_budget"]
    out = []

    i = Q.chunked_prefill(records)
    assert i is not None
    tokens = Q.iteration_tokens(records, i)
    decoded = [(rid, d) for rid, (d, p) in sorted(tokens.items()) if d]
    prefilled = [(rid, p) for rid, (d, p) in sorted(tokens.items()) if p > 0]
    rid, p = prefilled[0]
    req = Q.request_in(records[i]["state"], rid)
    dec_text = " and ".join(f"{d} token{'s' * (d != 1)} for r{r}" for r, d in decoded)
    out.append(dict(
        name="engine-k1", index=i, focus="prefill",
        caption=(f"With a budget of {budget} tokens per iteration, the iteration ending at "
                 f"t = {A.num(records[i]['t'])} first decodes {dec_text}, then spends the "
                 f"remaining {p} on r{rid}'s prompt, which reaches {req['prefilled']} of "
                 f"{req['prompt_len']} tokens: a prompt longer than the budget is prefilled "
                 f"in chunks."),
    ))

    found = Q.victim_hit(records)
    assert found is not None
    pre_i, hit_i, victim, hit_tokens = found
    _, _, cached = preempt_lines(records, pre_i)
    cap = records[pre_i]["state"]["instances"][0]["kv_capacity"]
    out.append(dict(
        name="engine-k2", index=pre_i, focus="kv",
        caption=(f"At t = {A.num(records[pre_i]['t'])} decoding runs out of the pool's {cap} "
                 f"KV blocks, so r{victim} is preempted: it goes back to the head of the "
                 f"waiting queue and its blocks are freed, {cached} of them keeping their "
                 f"hashes."),
    ))

    req = Q.request_in(records[hit_i]["state"], victim)
    ctx = req["prompt_len"] + req["generated"]
    out.append(dict(
        name="engine-k3", index=hit_i, focus="hit",
        caption=(f"When r{victim} is admitted again, its {ctx}-token context hits "
                 f"{hit_tokens} tokens in the blocks it left cached, so the iteration ending "
                 f"at t = {A.num(records[hit_i]['t'])} recomputes only {ctx - hit_tokens} of "
                 f"them."),
    ))
    return out


# --------------------------------------------------------------------- drawing


def row_note(req, running):
    """What a row's note says, read off the request's own committed state."""
    if running:
        if req["hit"] > 0:
            return (f"re-prefilled: {req['hit']} tokens came from its own cached blocks",
                    TEAL, (f"hit {req['hit']}", TEAL, PALE_TEAL))
        return None, MUTED, None
    if req["preemptions"] and req["prefilled"] == 0:
        return ("preempted: back at the head, blocks freed, hashes kept", RED, None)
    if req["prefilled"]:
        return (f"prefill {req['prefilled']} of {req['prompt_len']} prompt tokens done",
                GOLD, None)
    return ("placed, not started", MUTED, None)


def draw(c, trace, kf):
    records = trace["records"]
    i = kf["index"]
    rec = records[i]
    state = rec["state"]
    inst = state["instances"][0]
    cfg = trace["meta"]["config"]

    # --- top strip: the clock and the two capacities everything below obeys
    c.chip(LEFT, 14, f"clock  t = {A.num(rec['t'])}", TEAL, PALE_TEAL, size=A.CLOCK)
    c.text(LEFT + 250, 22,
           f"token budget {cfg['token_budget']} per iteration  ·  KV pool "
           f"{cfg['kv_blocks']} blocks of {cfg['block_size']} tokens",
           A.CARD_NOTE, MUTED)

    # --- left: running and waiting
    c.text(LEFT, RUN_Y, "running", A.CARD_TITLE, INK, bold=True)
    y = RUN_Y + 40
    assert len(inst["running"]) <= MAX_ROWS and len(inst["waiting"]) <= MAX_ROWS
    if not inst["running"]:
        c.text(LEFT, y, "nothing running", A.CARD_BODY, MUTED)
    for req in inst["running"]:
        note, tone, chip = row_note(req, True)
        y = A.request_row(c, LEFT, y, req, BAR_W, note=note, note_color=tone, chip=chip)
    assert y <= WAIT_Y - 8, y

    c.text(LEFT, WAIT_Y, "waiting", A.CARD_TITLE, GOLD, bold=True)
    y = WAIT_Y + 40
    if not inst["waiting"]:
        c.text(LEFT, y, "queue empty", A.CARD_BODY, MUTED)
    for req in inst["waiting"]:
        note, tone, chip = row_note(req, False)
        y = A.request_row(c, LEFT, y, req, BAR_W, note=note, note_color=tone, chip=chip)
    assert y <= POOL_Y - 8, y

    # --- the pool
    owners = A.last_owners(records, i)
    used, cap = inst["kv_used"], inst["kv_capacity"]
    cached_free = sum(1 for b in inst["blocks"] if b["ref"] == 0 and b["cached"])
    c.text(LEFT, POOL_Y, "KV pool", A.CARD_TITLE, INK, bold=True)
    sub = f"{used} of {cap} blocks held"
    if cached_free:
        sub += f"  ·  {cached_free} free but still cached"
    c.text(LEFT + 120, POOL_Y + 4, sub, A.CARD_NOTE, MUTED)
    cell, gap = 72, 10
    assert cap * (cell + gap) <= SIDE_X - 40 - LEFT
    bottom = A.kv_grid(c, LEFT, POOL_Y + 44, inst["blocks"], owners, 0, cols=cap,
                       cell=cell, gap=gap)
    assert bottom <= LEGEND_Y - 30, bottom

    # --- right: the queue, the committed event, the router
    pop = Q.prev_op(records, i, "pop")
    A.queue_panel(c, SIDE_X, 14, SIDE_W, QUEUE_ROWS, state["queue"],
                  popped=records[pop]["entry"])
    event_panel(c, records, i, cfg)
    A.router_panel(c, SIDE_X, ROUTER_Y, SIDE_W, ROUTER_H, state)

    A.draw_legend(c, [
        (A.block_swatch(mix(BLUE, WHITE, 0.72), BLUE), "held, tinted by owner", INK),
        (A.block_swatch(PALE_TEAL, TEAL, dashed=True), "free, still cached", TEAL),
        (A.block_swatch(WHITE, LINE), "free", MUTED),
        (A.swatch(PALE_GOLD, GOLD), "prompt", GOLD),
        (A.swatch(PALE_BLUE, BLUE), "generated", BLUE),
        (A.block_swatch(PALE_RED, RED, dashed=True), "still to compute", RED),
    ], LEGEND_Y)


def event_panel(c, records, i, cfg):
    """The event that just committed, broken down from the two snapshots around it."""
    rec = records[i]
    x, y, w, h = SIDE_X, EVENT_Y, SIDE_W, 250
    c.rect(x, y, w, h, fill=WHITE)
    j = Q.speculation_base(records, i)
    start = records[j]["state"]["instances"][rec["instance"]]["t_local"]
    span = f"t = {A.num(start)} → {A.num(rec['event']['t'])}"
    kind = rec["event"]["kind"]
    if kind == "PREEMPT":
        title, tone = "committed: preemption", RED
        lines = preempt_lines(records, i)[0]
        footer = None
    else:
        title, tone = "committed: one iteration", INK
        lines, computed, _ = iteration_lines(records, i)
        footer = f"computed {computed} of the {cfg['token_budget']}-token budget"
    c.text(x + 20, y + 14, title, A.PANEL_TITLE, tone, bold=True)
    c.text_right(x + w - 20, y + 18, span, A.PANEL_NOTE, MUTED)
    ly = y + 60
    for text, color in lines:
        c.text(x + 20, ly, text, A.PANEL_BODY, color, maxw=w - 40)
        ly += 38
    if footer:
        c.rule(x + 20, ly + 4, x + w - 20, LINE, 1.4)
        c.text(x + 20, ly + 14, footer, A.PANEL_NOTE, MUTED, maxw=w - 40)
        ly += 48
    assert ly <= y + h, f"event panel overflows: {ly} > {y + h}"


def render(trace):
    """Draw every keyframe and return their manifest entries."""
    out = []
    for kf in keyframes(trace):
        c = A.new_canvas(kf["name"], HEIGHT, f"SimRL stage 1: {kf['name']}")
        draw(c, trace, kf)
        rec = trace["records"][kf["index"]]
        out.append({"file": A.save(c), "svg": f"{kf['name']}.svg",
                    "record": kf["index"], "op": rec["op"], "clock": rec["t"],
                    "caption": kf["caption"]})
    return out


if __name__ == "__main__":
    for entry in render(A.load(STAGE)):
        print(entry)
