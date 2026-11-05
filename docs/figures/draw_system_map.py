"""Render the SimRL system map figure to SVG and PNG."""
from __future__ import annotations

from canvas import BLUE, GOLD, INK, MUTED, OUT_DIRS, PALE_BLUE, PALE_GOLD, PALE_GRAY, PALE_TEAL, TEAL, WHITE, Canvas

W, H = 1500, 700
VIOLET, PALE_VIOLET = "#6E5A8E", "#EFEAF5"

LX0, LX1 = 10, 282  # profilers / cost models
SX0, SX1 = 320, 1170  # simulator frame
RX0, RX1 = 1210, 1490  # workload / policy / analyze
SY0, SY1 = 10, 690

CLOCK = (336, 92, 220, 586)  # x, y, w, h
COMP = (596, 92, 558, 586)

PROF = (LX0, 10, LX1 - LX0, 330)
COST = (LX0, 380, LX1 - LX0, 310)
WORK = (RX0, 10, RX1 - RX0, 130)
POLICY = (RX0, 190, RX1 - RX0, 330)
ANALYZE = (RX0, 570, RX1 - RX0, 120)


def header(c, box, title, sub, color, pale):
    x, y, w, h = box
    c.rect(x, y, w, h, fill=pale, radius=18, outline=False)
    c.text(x + 18, y + 12, title, 38, color, bold=True, maxw=w - 30)
    ty = y + 62
    for line in sub:
        c.text(x + 18, ty, line, 28, MUTED, maxw=w - 30)
        ty += 36
    return ty


def chips(c, x, y, w, items, color):
    for text in items:
        c.rect(x, y, w, 46, fill=WHITE, radius=10)
        c.text(x + 12, y + 7, text, 28, color, bold=True, maxw=w - 20)
        y += 56


def clock_icon(c, cx, cy, r):
    c.circle(cx, cy, r, WHITE, stroke=TEAL, width=4)
    c.line(cx, cy, cx, cy - r * 0.6, TEAL, 4)
    c.line(cx, cy, cx + r * 0.45, cy + r * 0.2, TEAL, 4)


def hook(c, cx, cy, label, r=24):
    c.circle(cx, cy, r, GOLD)
    c.text_center(cx, cy - 16, label, 27, WHITE, bold=True, cjk=True)


def engine(c, x, y, k, kv, bars):
    c.rect(x, y, 200, 150, fill=PALE_TEAL, radius=12, outline=False)
    c.text(x + 14, y + 8, f"engine {k}", 30, TEAL, bold=True)
    c.text(x + 14, y + 54, "KV", 28, MUTED)
    c.rect(x + 70, y + 62, 112, 18, fill=WHITE, radius=8, outline=False)
    c.rect(x + 70, y + 62, kv, 18, fill=TEAL, radius=8, outline=False)
    for i, bw in enumerate(bars):
        c.rect(x + 14, y + 100 + i * 15, bw, 9, fill=WHITE, radius=4, stroke=TEAL, width=2)


def draw(out_dir, only=None, bg="#ffffff"):
    c = Canvas("simrl-system-map", W, H, "The SimRL system map",
               out_dir=out_dir, bg=bg, only=only)

    c.layer(0)
    x, y, w, h = PROF
    ty = header(c, PROF, "Profilers", ["the only stage", "that needs GPUs"], BLUE, PALE_BLUE)
    chips(c, x + 12, ty + 6, w - 24, ["Kernel shapes", "vLLM server", "Megatron, FSDP"], BLUE)

    # 1: the arrow from the profilers, before the cost models themselves
    c.layer(1)
    cxl = (LX0 + LX1) / 2
    c.arrow(cxl, PROF[1] + PROF[3] + 2, cxl, COST[1] - 2, MUTED, 4)

    # 2: cost models
    c.layer(2)
    x, y, w, h = COST
    ty = header(c, COST, "Cost models", ["fitted on profiles"], GOLD, PALE_GOLD)
    chips(c, x + 12, ty + 6, w - 24, ["Kernel latency", "Prefill, decode", "Time, memory"], GOLD)

    # 3: the simulator frame alone
    c.layer(3)
    c.rect(SX0, SY0, SX1 - SX0, SY1 - SY0, fill=PALE_TEAL, radius=20, stroke=TEAL, width=4)
    c.text(SX0 + 20, SY0 + 14, "Simulator", 44, TEAL, bold=True)

    # 4: the arrow from the cost models into it
    c.layer(4)
    c.arrow(LX1 + 2, COST[1] + COST[3] / 2, SX0 - 2, COST[1] + COST[3] / 2, MUTED, 4)

    # 5: workload, then 6: its arrow in
    c.layer(5)
    header(c, WORK, "Workload", ["prompts, lengths"], BLUE, PALE_BLUE)
    c.layer(6)
    c.arrow(RX0 - 2, WORK[1] + WORK[3] / 2, SX1 + 2, WORK[1] + WORK[3] / 2, MUTED, 4)

    # 7: the components, as boxes only
    c.layer(7)
    x, y, w, h = COMP
    c.rect(x, y, w, h, fill=WHITE, radius=16)
    c.text(x + 18, y + 12, "Components", 36, INK, bold=True)
    c.rect(x + 115, y + 56, 270, 60, fill=PALE_VIOLET, radius=12, outline=False)
    c.box_text(x + 115, y + 56, 270, 60, "Agent proxy", 31, VIOLET, bold=True)
    c.rect(x + 10, y + 240, 110, 184, fill=PALE_GOLD, radius=12, outline=False)
    c.box_text(x + 10, y + 244, 110, 50, "Router", 31, GOLD, bold=True)
    for k in range(3):
        c.rect(x + 20 + k * 30, y + 330, 22, 22, fill=WHITE, radius=4, stroke=GOLD, width=3)
    engine(c, x + 150, y + 170, 0, 70, [150, 110, 130])
    engine(c, x + 150, y + 345, 1, 40, [120, 160, 90])
    c.rect(x + 390, y + 240, 158, 184, fill=PALE_BLUE, radius=12, outline=False)
    c.box_text(x + 390, y + 276, 158, 50, "Training", 31, BLUE, bold=True)
    c.box_text(x + 390, y + 318, 158, 50, "system", 31, BLUE, bold=True)

    # 8: every arrow inside the components, and the three hook marks
    c.layer(8)
    cx, cy, _, _ = COMP
    for yy in (270, 400):
        c.arrow(cx + 122, cy + yy, cx + 148, cy + yy, MUTED, 4)
        c.arrow(cx + 352, cy + yy, cx + 388, cy + yy, MUTED, 4)
    c.arrow_both(cx + 250, cy + 118, cx + 250, cy + 168, VIOLET, 4)
    c.polyline([(cx + 469, cy + 426), (cx + 469, cy + 526), (cx + 250, cy + 526)], MUTED, 4)
    c.arrow(cx + 250, cy + 526, cx + 250, cy + 497, MUTED, 4)
    c.text(cx + 150, cy + 534, "publish weights", 28, MUTED)
    hook(c, cx + 65, cy + 205, "L1")
    hook(c, cx + 469, cy + 476, "L2")
    hook(c, cx + 469, cy + 205, "L3")

    # 9: the policy module and its arrow into the simulator, whose rows name the L1 to L3 hook marks
    c.layer(9)
    x, y, w, h = POLICY
    ty = header(c, POLICY, "Policy", ["12 presets"], GOLD, PALE_GOLD)
    for k, (tag, word) in enumerate((("L1", "admit groups"), ("L2", "cancel work"), ("L3", "filter batch"))):
        ry = ty + 14 + k * 66
        hook(c, x + 40, ry + 24, tag)
        c.text(x + 76, ry + 8, word, 29, INK, bold=True, maxw=w - 88)
    c.arrow(RX0 - 2, POLICY[1] + POLICY[3] / 2, SX1 + 2, POLICY[1] + POLICY[3] / 2, MUTED, 4)

    # 10: the clock and its queue
    c.layer(10)
    x, y, w, h = CLOCK
    c.rect(x, y, w, h, fill=WHITE, radius=16)
    clock_icon(c, x + 44, y + 48, 28)
    c.text(x + 18, y + 92, "one global", 31, INK, bold=True)
    c.text(x + 18, y + 128, "clock", 31, INK, bold=True)
    c.text(x + 18, y + 178, "event queue", 29, MUTED, maxw=w - 30)
    rows = [("t = 6", "engine 1"), ("t = 9", "engine 0"), ("t = 13", "training"), ("t = 16", "tool call")]
    for k, (t, who) in enumerate(rows):
        ry = y + 226 + k * 84
        first = k == 0
        c.rect(x + 14, ry, w - 28, 72, fill=PALE_TEAL if first else WHITE, radius=10,
               stroke=TEAL if first else None, width=3)
        c.text(x + 26, ry + 6, t, 29, TEAL if first else INK, bold=True)
        c.text(x + 26, ry + 38, who, 28, MUTED)
    c.arrow_both(CLOCK[0] + CLOCK[2] + 2, 380, COMP[0] - 2, 380, TEAL, 4)

    # 11: analyze, and the arrow that feeds it
    c.layer(11)
    header(c, ANALYZE, "Analyze", ["logs, plots"], INK, PALE_GRAY)
    c.arrow(SX1 + 2, ANALYZE[1] + ANALYZE[3] / 2, RX0 - 2, ANALYZE[1] + ANALYZE[3] / 2, MUTED, 4)
    return c


def build(out_dirs=None):
    for out_dir in out_dirs or OUT_DIRS:
        draw(out_dir).save()


if __name__ == "__main__":
    build()
