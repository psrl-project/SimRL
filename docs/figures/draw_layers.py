"""Render the four-layer 'How SimRL is built' figure to SVG and PNG."""
from __future__ import annotations

from canvas import BLUE, GOLD, INK, MUTED, OUT_DIRS, PALE_BLUE, PALE_GOLD, PALE_GRAY, PALE_TEAL, TEAL, Canvas

W, H = 1500, 700
BAND_H, GAP = 136, 48
CARD_X0, CARD_X1 = 310, 1480

LAYERS = [
    ("Profile", "on GPUs", BLUE, PALE_BLUE,
     [("Kernel", "one op, one shape"), ("Rollout", "a live vLLM server"),
      ("Training", "Megatron, FSDP")]),
    ("Model", "on CPU", GOLD, PALE_GOLD,
     [("Kernel cost", "one call"), ("Rollout cost", "prefill, decode"),
      ("Training cost", "latency, memory")]),
    ("Simulate", "on CPU", TEAL, PALE_TEAL,
     [("Workload", "what to run"), ("Simulator", "one event queue"),
      ("Components", "rollout, training"), ("Policy", "admit, cancel")]),
    ("Analyze", "on CPU", INK, PALE_GRAY,
     [("Telemetry", "event logs"), ("Visualizer", "plots"),
      ("Diagnosis", "critical path"), ("Forecast", "predict mid-run")]),
]
LINKS = ["profile records, kernel tables", "cost artifacts", "event logs"]


def band_y(i):
    return 6 + i * (BAND_H + GAP)


def draw(out_dir, only=None, bg="#ffffff"):
    c = Canvas("simrl-layers", W, H, "How SimRL is built",
               out_dir=out_dir, bg=bg, only=only)
    for i, (name, where, color, pale, cards) in enumerate(LAYERS):
        c.layer(i)
        y = band_y(i)
        c.rect(10, y, W - 20, BAND_H, fill=pale, radius=18, outline=False)
        c.text(36, y + 22, name, 44, color, bold=True)
        c.text(38, y + 84, where, 30, color, bold=True)
        n = len(cards)
        gap = 22
        cw = (CARD_X1 - CARD_X0 - gap * (n - 1)) / n
        for k, (title, sub) in enumerate(cards):
            x = CARD_X0 + k * (cw + gap)
            c.rect(x, y + 14, cw, BAND_H - 28, fill="#ffffff", radius=12)
            c.text(x + 18, y + 24, title, 33, color, bold=True, maxw=cw - 30)
            c.text(x + 18, y + 72, sub, 28, MUTED, maxw=cw - 30)
    c.layer(4)
    for i, label in enumerate(LINKS):
        y0 = band_y(i) + BAND_H
        y1 = band_y(i + 1)
        c.arrow(150, y0 + 2, 150, y1 - 2, MUTED, 4)
        c.text(182, y0 + (GAP - 30) / 2 - 2, label, 29, MUTED)
    return c


def build(out_dirs=None):
    for out_dir in out_dirs or OUT_DIRS:
        draw(out_dir).save()


if __name__ == "__main__":
    build()
