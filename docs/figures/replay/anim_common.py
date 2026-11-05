"""Shared rendering for the keyframes of the four replayed stages.

- A wide canvas, 1600 px, with body text at 22 px or more, so a figure stays
  legible when scaled down.
- No title and no caption band. The page carries both, and the caption for every
  keyframe is written to `manifest.json` next to the images instead.
- Keyframes only, no GIF.
- The loop vocabulary: queue entries read `t = 6 · instance 0`, an instance
  holds a *speculation* that is *committed* or *rolled back*, and the fleet is
  *aligned* to the clock.

Colour means the same thing everywhere. Blue is committed, gold is speculative,
teal is the clock and anything complete, red is a rollback or a preemption, and a
parked tool call is violet so it never reads as speculative.

Kalam sets a "1" that reads as "l" next to letters ("r1" becomes "rl"), so every
token that carries a digit is set in WenKai on the same baseline.
"""
from __future__ import annotations

import json
import re
import sys

sys.dont_write_bytecode = True

# `common` puts `docs/figures` on `sys.path`, which is where `canvas` lives.
import common  # noqa: E402
from canvas import (  # noqa: E402
    BLUE,
    CJK,
    GOLD,
    INK,
    LATIN,
    LINE,
    MUTED,
    PALE_BLUE,
    PALE_GOLD,
    PALE_RED,
    PALE_TEAL,
    RED,
    TEAL,
    WHITE,
    Canvas,
    _escape,
    font_of,
    is_latin,
    mix,
)

VIOLET = "#6E5A8E"
PALE_VIOLET = "#EFEAF5"

W = 1600
MARGIN = 40
CLOCK = 30
LABEL, TICK, STAMP = 28, 26, 26
CARD_TITLE, CARD_BODY, CARD_NOTE = 30, 28, 26
PANEL_TITLE, PANEL_BODY, PANEL_NOTE = 30, 28, 26
LEGEND = 26

# Per-request accent, so the same rid keeps its colour across the KV blocks, the
# request rows and the lanes.
RID_COLORS = (BLUE, TEAL, GOLD, VIOLET, RED, "#3F7E8C", "#8C6B3F", "#7E3F6B")

KIND_WORDS = {"ROLLOUT_INSTANCE": "instance", "TRAINING_SYSTEM": "training",
              "AGENT_PROXY": "agent proxy"}
KIND_TONES = {"ROLLOUT_INSTANCE": INK, "TRAINING_SYSTEM": BLUE, "AGENT_PROXY": VIOLET}


def rid_color(rid):
    return RID_COLORS[rid % len(RID_COLORS)]


def num(t):
    """A clock value as drawn: integral times without a decimal point."""
    return f"{t:g}" if abs(t - round(t)) > 1e-9 else str(int(round(t)))


def entry_text(entry):
    """`[t, kind, cid]` as the figures name it: `t = 6 · instance 0`."""
    t, kind, cid = entry
    who = f"instance {cid}" if kind == "ROLLOUT_INSTANCE" else KIND_WORDS[kind]
    return f"t = {num(t)} · {who}"


def rids(xs):
    return ", ".join(f"r{x}" for x in xs)


def load(stage):
    path = common.TRACES / f"stage-{stage}.json"
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------- canvas


_DIGIT = re.compile(r"\d")


class SlideCanvas(Canvas):
    """The shared canvas, with digits set in WenKai and a faux bold for it.

    WenKai ships without a bold face here, so a bold digit run gets a thin
    stroke in its own colour, in both the raster and the SVG.
    """

    PNG_SCALE = 2

    @staticmethod
    def _runs(s, cjk=False):
        if cjk:
            return [[CJK["family"], s]]
        runs = []
        for token in re.split(r"(\s+)", s):
            if not token:
                continue
            if token.isspace():
                family = runs[-1][0] if runs else LATIN["family"]
            elif _DIGIT.search(token) or not all(is_latin(ch) for ch in token):
                family = CJK["family"]
            else:
                family = LATIN["family"]
            if runs and runs[-1][0] == family:
                runs[-1][1] += token
            else:
                runs.append([family, token])
        return runs

    def text(self, x, y, s, size=28, color=INK, bold=False, maxw=None, cjk=False):
        runs = self._checked_runs(s, bold, cjk)
        length = sum(self.d.textlength(run, font=font_of(fam, size, bold)) for fam, run in runs)
        if maxw is not None and length > maxw:
            raise ValueError(f"{self.name}: text too wide ({length:.1f} > {maxw}): {s}")
        if x < 0 or x + length > self.w - 12:
            raise ValueError(f"{self.name}: text outside canvas: {s}")
        baseline = y + max(-font_of(fam, size, bold).getbbox(run, anchor="ls")[1]
                           for fam, run in runs)
        bottom = baseline + max(font_of(fam, size, bold).getbbox(run, anchor="ls")[3]
                                for fam, run in runs)
        if y < 0 or bottom > self.h - 8:
            raise ValueError(f"{self.name}: text outside canvas vertically: {s}")
        svg_runs = []
        cursor = x
        ss = self.SUPERSAMPLE
        for family, run in runs:
            f = font_of(family, size, bold)
            f_ss = font_of(family, size * ss, bold)
            fake_bold = bold and family == CJK["family"]
            stroke = max(1, round(size * ss * 0.025)) if fake_bold else 0
            self.d.text((cursor * ss, baseline * ss), run, font=f_ss, fill=color, anchor="ls",
                        stroke_width=stroke, stroke_fill=color)
            extra = (f' stroke="{color}" stroke-width="{size * 0.025:.2f}"'
                     if fake_bold else "")
            svg_runs.append(f'<tspan x="{cursor:.2f}" font-family="{family}"{extra}>'
                            f'{_escape(run)}</tspan>')
            cursor += self.d.textlength(run, font=f)
        self.svg.append(f'<text x="{x:.2f}" y="{baseline:.2f}" font-size="{size}" '
                        f'font-weight="{700 if bold else 400}" fill="{color}">'
                        f'{"".join(svg_runs)}</text>')
        return length


def new_canvas(name, height, title):
    return SlideCanvas(name, W, height, title, out_dir=common.DEMO)


# --------------------------------------------------------------------- chrome


def clock_chip(c, x, y, t):
    """The global clock, as a chip centred on `x` and kept on the canvas."""
    label = f"clock  t = {num(t)}"
    width = c.measure(label, CLOCK, bold=True)[0] + 28
    left = min(max(x - width / 2, MARGIN), c.w - MARGIN - width)
    c.chip(left, y, label, TEAL, PALE_TEAL, size=CLOCK)
    return left, width


def draw_legend(c, items, y, x=MARGIN):
    """Swatch first, then its label, each pair spaced off the one before."""
    for draw, label, color in items:
        x += draw(c, x, y) + 12
        x += c.text(x, y - 15, label, LEGEND, color) + 38
    assert x - 38 <= c.w - MARGIN, f"legend overflows: {x}"


def swatch(fill, stroke):
    def draw(c, x, y):
        c.rect(x, y - 8, 40, 16, fill=fill, radius=8, stroke=stroke, width=1.6)
        return 40
    return draw


def dash_swatch(color):
    def draw(c, x, y):
        c.dashes(x, y, x + 42, y, color, 2.6, dash=9, gap=7)
        return 42
    return draw


def block_swatch(fill, stroke, dashed=False):
    def draw(c, x, y):
        if dashed:
            c.dashed_rect(x, y - 11, 22, 22, stroke, 1.8, fill=fill, dash=5, gap=4)
        else:
            c.rect(x, y - 11, 22, 22, fill=fill, radius=4, stroke=stroke, width=1.6)
        return 22
    return draw


# --------------------------------------------------------------------- widgets


def last_owners(records, upto):
    """Per instance, which rid last held each block, up to record `upto`.

    A freed block keeps its hash but no owner. That is what lets a cached block
    still be labelled with the request whose content it holds.

    A block taken and freed inside one speculated event is never recorded as
    held, so the walk can name an older holder whose content is gone. A response
    hash is keyed by rid, so it names its holder outright and overrides a
    recorded holder that disagrees. A prompt hash is keyed by source group,
    which siblings share, so it cannot.
    """
    owners = {}
    for rec in records[:upto + 1]:
        for i, inst in enumerate(rec["state"]["instances"]):
            for b in inst["blocks"]:
                if b["owner"] is not None:
                    owners[(i, b["id"])] = b["owner"]
                elif not b["cached"] and b["ref"] == 0:
                    owners.pop((i, b["id"]), None)
    for i, inst in enumerate(records[upto]["state"]["instances"]):
        for b in inst["blocks"]:
            if (i, b["id"]) in owners and b["hash"] and b["hash"][0] == "r":
                owners[(i, b["id"])] = b["hash"][1]
    return owners


def kv_grid(c, x, y, blocks, owners, instance, cols, cell, gap, labels=True):
    """The pool, one cell per block.

    Filled in its owner's colour: held. Dashed teal: free, but still carrying
    its content hash, so a later request with that prefix hits it. Plain
    outline: free and empty.
    """
    for i, b in enumerate(blocks):
        bx = x + (i % cols) * (cell + gap)
        by = y + (i // cols) * (cell + gap)
        if b["ref"] > 0:
            color = rid_color(b["owner"]) if b["owner"] is not None else MUTED
            c.rect(bx, by, cell, cell, fill=mix(color, WHITE, 0.72), radius=6,
                   stroke=color, width=1.8)
            if labels and b["owner"] is not None:
                c.box_text(bx, by, cell, cell, f"r{b['owner']}", CARD_NOTE, color, bold=True)
        elif b["cached"]:
            c.dashed_rect(bx, by, cell, cell, TEAL, 1.8, fill=PALE_TEAL, dash=5, gap=4)
            last = owners.get((instance, b["id"]))
            if labels and last is not None:
                c.box_text(bx, by, cell, cell, f"r{last}", CARD_NOTE, TEAL)
        else:
            c.rect(bx, by, cell, cell, fill=WHITE, radius=6, stroke=LINE, width=1.4)
    rows = (len(blocks) + cols - 1) // cols
    return y + rows * (cell + gap) - gap


def request_row(c, x, y, req, width, note=None, note_color=MUTED, chip=None):
    """One request, as three spans of a single bar.

    The engine's remaining prefill work is `prompt_len + generated - prefilled`,
    which is zero whenever a request is simply decoding. So the bar shows:

        gold: the prompt, as far as it is resident
        blue: generated tokens, which are resident
        red: context the engine still has to compute, dashed

    Returns the y below the row.
    """
    c.text(x, y, f"r{req['rid']}", CARD_BODY, rid_color(req["rid"]), bold=True)
    bar_x, bar_y, h = x + 52, y + 5, 22
    prompt, gen, pre = req["prompt_len"], req["generated"], req["prefilled"]
    total = max(prompt + req["target"], 1)
    span = lambda n: width * n / total                      # noqa: E731

    c.rect(bar_x, bar_y, width, h, fill=WHITE, radius=10, stroke=LINE, width=1.4)
    resident_prompt = min(pre, prompt)
    if resident_prompt > 0:
        c.rect(bar_x, bar_y, max(span(resident_prompt), 6), h, fill=PALE_GOLD,
               radius=10, stroke=GOLD, width=1.4)
    resident_gen = max(min(pre, prompt + gen) - prompt, 0)
    if resident_gen > 0:
        c.rect(bar_x + span(prompt), bar_y, max(span(resident_gen), 6), h,
               fill=PALE_BLUE, radius=10, stroke=BLUE, width=1.4)
    pending = prompt + gen - pre
    if pending > 0:
        c.dashed_rect(bar_x + span(pre), bar_y, max(span(pending), 6), h, RED, 1.8,
                      fill=PALE_RED, dash=5, gap=4)
    end = bar_x + width + 14
    end += c.text(end, y, f"{gen}/{req['target']}", CARD_NOTE, MUTED)
    if chip is not None:
        text, color, fill = chip
        c.chip(end + 14, y - 2, text, color, fill, size=CARD_NOTE, h=32)
    if note:
        c.text(bar_x, y + 34, note, CARD_NOTE, note_color)
        return y + 66
    return y + 40


def queue_panel(c, x, y, w, rows, entries, popped=None, focus=False, note_size=None):
    """The shared event queue, earliest first, with what was just popped on top.

    `note_size` sizes the "popped" and "next" tags, a little under the panel
    note size unless a caller needs the full size.

    Returns the panel's bottom edge.
    """
    note_size = PANEL_NOTE - 4 if note_size is None else note_size
    h = 62 + rows * 50
    c.rect(x, y, w, h, fill=WHITE, stroke=TEAL if focus else None,
           width=2.6 if focus else None)
    end = x + 20 + c.text(x + 20, y + 14, "event queue", PANEL_TITLE, INK, bold=True)
    c.text(end + 12, y + 18, "(t, kind, id)", PANEL_NOTE, MUTED)
    shown = ([("popped", popped)] if popped else []) + [("queued", e) for e in entries]
    assert len(shown) <= rows, f"{len(shown)} queue rows, room for {rows}"
    if not shown:
        c.text(x + 20, y + 72, "empty", PANEL_BODY, MUTED)
    elif not entries and len(shown) < rows:
        c.text(x + 30, y + 60 + len(shown) * 50 + 8, "nothing else queued", PANEL_NOTE, MUTED)
    first_queued = True
    for n, (role, e) in enumerate(shown):
        ey = y + 60 + n * 50
        tone = KIND_TONES[e[1]]
        if role == "popped":
            c.dashed_rect(x + 14, ey, w - 28, 42, TEAL, 2.2, fill=PALE_TEAL, dash=8, gap=6)
            c.text(x + 30, ey + 7, entry_text(e), PANEL_BODY, TEAL, bold=True)
            c.text_right(x + w - 28, ey + 11, "popped", note_size, TEAL)
            continue
        c.rect(x + 14, ey, w - 28, 42, fill=PALE_GOLD if first_queued else WHITE, radius=11,
               stroke=GOLD if first_queued else LINE, width=2.0 if first_queued else 1.3)
        c.text(x + 30, ey + 7, entry_text(e), PANEL_BODY, tone, bold=first_queued)
        if first_queued:
            c.text_right(x + w - 28, ey + 11, "next", note_size, GOLD)
        first_queued = False
    return y + h


def router_panel(c, x, y, w, h, state, placed=None, focus=False, note=None):
    """What the router holds, and what it just placed. `note` is a `(text, colour)`
    chip for something the router just did that is not a placement."""
    c.rect(x, y, w, h, fill=PALE_GOLD, radius=11, outline=False)
    if focus:
        c.stroke_rect(x, y, w, h, GOLD, width=2.6, radius=11)
    c.text(x + 20, y + 14, "router", PANEL_TITLE, GOLD, bold=True)
    queued = state["router_queue"]
    cy = y + 56
    if queued:
        assert len(queued) <= 6, queued
        for i, rid in enumerate(queued):
            bx = x + 20 + i * 56
            c.rect(bx, cy, 48, 40, fill=WHITE, radius=8, stroke=GOLD, width=1.8)
            c.box_text(bx, cy, 48, 40, f"r{rid}", PANEL_NOTE, GOLD, bold=True)
    else:
        c.text(x + 20, cy + 6, "empty", PANEL_BODY, MUTED)
    ly = cy + 54
    if placed:
        by_inst = {}
        for rid, iid in placed:
            by_inst.setdefault(iid, []).append(rid)
        for iid, rs in sorted(by_inst.items()):
            c.chip(x + 20, ly, f"placed {rids(rs)} → instance {iid}", TEAL, WHITE,
                   size=PANEL_NOTE, h=34)
            ly += 42
    if note is not None:
        c.chip(x + 20, ly, note[0], note[1], WHITE, size=PANEL_NOTE, h=34)
        ly += 42
    c.text(x + 20, y + h - 40,
           f"ready {state['ready']}  ·  consumed {state['consumed']}", PANEL_NOTE, MUTED)
    assert ly <= y + h - 40, "router panel content overlaps its footer"


def proxy_panel(c, x, y, w, h, parked, focus=False, returning=None):
    """What the agent proxy holds: one row per trajectory parked for a tool call."""
    c.rect(x, y, w, h, fill=PALE_VIOLET, radius=11, outline=False)
    if focus:
        c.stroke_rect(x, y, w, h, VIOLET, width=2.6, radius=11)
    end = x + 20 + c.text(x + 20, y + 14, "agent proxy", PANEL_TITLE, VIOLET, bold=True)
    c.text(end + 12, y + 18, "tool calls", PANEL_NOTE, MUTED)
    if not parked:
        c.text(x + 20, y + 60, "nothing parked", PANEL_BODY, MUTED)
        return
    assert 60 + len(parked) * 40 <= h, "agent proxy rows overflow"
    for i, p in enumerate(parked):
        ry = y + 58 + i * 40
        c.text(x + 20, ry, f"r{p['tid']}", PANEL_BODY, rid_color(p["tid"]), bold=True)
        word = "returning now" if p["tid"] == returning else "returns at"
        c.text(x + 76, ry + 2, f"{word}  t = {num(p['fire_time'])}", PANEL_NOTE, VIOLET)


def save(c):
    c.save()
    return f"{c.name}.png"
