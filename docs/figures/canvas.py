"""Drawing primitives for the figures in the README and the docs site.

Colors, shapes and line widths come from `docs/figures/style.json` and the
faces from `docs/figures/fonts/`. A `Canvas` turns one set of drawing calls into
a PNG and an SVG, written to `assets/` and `docs/_static/img/`. A panel or a
line of text that would fall outside the canvas raises instead of being clipped,
and so does a character its face has no glyph for.
"""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from functools import lru_cache
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

FIGURES = Path(__file__).resolve().parent
REPO = FIGURES.parents[1]
STYLE_PATH = FIGURES / "style.json"
FONT_DIR = FIGURES / "fonts"
ASSETS = REPO / "assets"
DOCS_IMG = REPO / "docs" / "_static" / "img"
OUT_DIRS = [ASSETS, DOCS_IMG]

STYLE = json.loads(STYLE_PATH.read_text(encoding="utf-8"))
COLORS = STYLE["colors"]
BG, INK, MUTED = COLORS["background"], COLORS["ink"], COLORS["muted"]
TEAL, GOLD, RED = COLORS["teal"], COLORS["gold"], COLORS["red"]
BLUE, WHITE, LINE = COLORS["blue"], COLORS["white"], COLORS["line"]
PALE_TEAL, PALE_GOLD = COLORS["pale_teal"], COLORS["pale_gold"]
PALE_BLUE, PALE_GRAY, PALE_RED = COLORS["pale_blue"], COLORS["pale_gray"], COLORS["pale_red"]

LATIN, CJK = STYLE["fonts"]["latin"], STYLE["fonts"]["cjk"]
FONT_LATIN = FONT_DIR / LATIN["regular"]
BOLD_LATIN = FONT_DIR / LATIN["bold"]
FONT_CJK = FONT_DIR / CJK["regular"]
BOLD_CJK = FONT_DIR / CJK["bold"]
# The SVG and the raster text both resolve their file through `FACES`. The CJK slot
# has no bold face, so its bold entry is the regular file.
FACES = {
    (LATIN["family"], False): FONT_LATIN,
    (LATIN["family"], True): BOLD_LATIN,
    (CJK["family"], False): FONT_CJK,
    (CJK["family"], True): BOLD_CJK,
}
# The SVG names the font by a relative URL, so the string depends on how deep
# the published copy sits. Every directory this repository writes to is listed,
# and an unlisted one is an error rather than a guessed path.
FONT_RELATIVE = {
    ASSETS: "../docs/figures/fonts",
    DOCS_IMG: "../../figures/fonts",
    DOCS_IMG / "replay": "../../../figures/fonts",
}
SVG_NAMESPACES = 'xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'


def font_relative(out_dir):
    """Return the relative URL from SVGs written to ``out_dir`` to the font directory."""
    try:
        return FONT_RELATIVE[out_dir]
    except KeyError:
        listed = ", ".join(str(d) for d in FONT_RELATIVE)
        raise KeyError(f"Unlisted output directory {str(out_dir)!r}. Use one of {listed}, "
                       "or add the directory to FONT_RELATIVE.") from None


@lru_cache(maxsize=400)
def load_font(path, size):
    return ImageFont.truetype(str(path), max(1, round(size)))


@lru_cache(maxsize=None)
def glyph_coverage(path):
    """Return the code points that the face at ``path`` has a glyph for."""
    with TTFont(str(path)) as font:
        return frozenset(font.getBestCmap())


def is_latin(char):
    return ord(char) < 256 and unicodedata.east_asian_width(char) not in ("W", "F")


def svg_family(char):
    return LATIN["family"] if is_latin(char) else CJK["family"]


def font_of(family, size, bold):
    return load_font(FACES[(family, bold)], size)


def mix(color, other, t):
    """Blend two ``#rrggbb`` colors, ``t`` of the way toward ``other``."""
    a = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    b = tuple(int(other[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def _escape(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class _Gate:
    """Forwards drawing calls to an ImageDraw only while `on`. Measurement always works."""

    _MEASURE = ("textlength", "textbbox", "textsize")

    def __init__(self, real):
        self._real = real
        self.on = True

    def __getattr__(self, name):
        attr = getattr(self._real, name)
        if self.on or name in self._MEASURE:
            return attr
        return lambda *a, **k: None


class _GateList(list):
    """A list whose `append` is dropped while `on` is False (SVG element sink)."""

    on = True

    def append(self, item):
        if self.on:
            super().append(item)


class Canvas:
    # PIL draws lines and rounded rects aliased. Rendering at this multiple and
    # downsampling with LANCZOS in save() is what actually antialiases them.
    SUPERSAMPLE = 4
    # PNGs are written at this multiple of the authored coordinates.
    PNG_SCALE = 3
    MARGIN = 60

    def __init__(self, name, w, h, title, out_dir, bg=BG, only=None):
        self.name, self.w, self.h, self.title = name, w, h, title
        self.out_dir = out_dir
        # How far down the content reaches. `footer` checks it so a chart or a
        # panel can never be drawn over the takeaway rule.
        self._content_bottom = 0.0
        font_base = font_relative(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        s = self.SUPERSAMPLE
        self.bg, self.only = bg, only
        self.im = Image.new("RGB", (w * s, h * s), bg)
        self._gate = _Gate(ImageDraw.Draw(self.im))
        self.d = self._gate
        css = []
        for family in (LATIN, CJK):
            for weight, bold in ((400, False), (700, True)):
                # Read the face out of `FACES` so the SVG cannot reference a file the
                # raster path does not use.
                face = FACES[(family["family"], bold)].name
                css.append(f'@font-face{{font-family:"{family["family"]}";'
                           f'src:url("{font_base}/{face}");font-weight:{weight}}}')
        self.svg = [
            f'<svg {SVG_NAMESPACES} width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img"><title>{_escape(title)}</title>',
            f'<style>{"".join(css)}</style>',
            f'<rect width="{w}" height="{h}" fill="{bg}"/>',
        ]
        self.svg = _GateList(self.svg)

    def layer(self, k):
        """Start animation layer `k`. When `only` is set, only that layer is drawn."""
        on = self.only is None or self.only == k
        self._gate.on = on
        self.svg.on = on

    # ------------------------------------------------------------------ shapes

    def rect(self, x, y, w, h, fill=WHITE, radius=16, stroke=None, outline=True, width=None):
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > self.w or y + h > self.h:
            raise ValueError(f"{self.name}: panel outside canvas: {(x, y, w, h)}")
        self._content_bottom = max(self._content_bottom, y + h)
        radius *= STYLE["shapes"]["corner_radius_scale"]
        if outline and fill == WHITE and STYLE["shapes"]["outline_white_panels"] and stroke is None:
            stroke = LINE
        border = max(1, round(width if width is not None else STYLE["lines"]["border_width"]))
        s = self.SUPERSAMPLE
        self.d.rounded_rectangle((x * s, y * s, (x + w) * s, (y + h) * s), radius * s,
                                 fill, outline=stroke, width=border * s)
        self.svg.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{radius:.1f}" fill="{fill}"'
            + (f' stroke="{stroke}" stroke-width="{border}"' if stroke else "")
            + "/>")

    def stroke_rect(self, x, y, w, h, color, width=3, radius=10):
        radius *= STYLE["shapes"]["corner_radius_scale"]
        s = self.SUPERSAMPLE
        self.d.rounded_rectangle((x * s, y * s, (x + w) * s, (y + h) * s), radius * s,
                                 fill=None, outline=color, width=max(1, round(width)) * s)
        self.svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                        f'rx="{radius:.1f}" fill="none" stroke="{color}" '
                        f'stroke-width="{width}"/>')

    def dashed_rect(self, x, y, w, h, color, width=2, fill=None, dash=10, gap=7):
        if fill:
            self.rect(x, y, w, h, fill=fill, outline=False)
        for x1, y1, x2, y2 in ((x, y, x + w, y), (x + w, y, x + w, y + h),
                               (x + w, y + h, x, y + h), (x, y + h, x, y)):
            self._straight_dashes(x1, y1, x2, y2, color, width, dash, gap)

    def circle(self, cx, cy, r, fill, stroke=None, width=2):
        s = self.SUPERSAMPLE
        self.d.ellipse(((cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s),
                       fill=fill, outline=stroke, width=max(1, round(width)) * s)
        self.svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"'
                        + (f' stroke="{stroke}" stroke-width="{width}"' if stroke else "")
                        + "/>")

    def polygon(self, points, fill, stroke=None, width=2):
        s = self.SUPERSAMPLE
        self.d.polygon([(px * s, py * s) for px, py in points], fill=fill,
                       outline=stroke, width=max(1, round(width)) * s)
        path = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
        self.svg.append(f'<polygon points="{path}" fill="{fill}"'
                        + (f' stroke="{stroke}" stroke-width="{width}"' if stroke else "")
                        + "/>")

    def polyline(self, points, color, width=2):
        s = self.SUPERSAMPLE
        self.d.line([(px * s, py * s) for px, py in points], fill=color,
                    width=max(1, round(width)) * s, joint="curve")
        path = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
        self.svg.append(f'<polyline points="{path}" fill="none" stroke="{color}" '
                        f'stroke-width="{width}"/>')

    # ------------------------------------------------------------------ lines

    def line(self, x1, y1, x2, y2, color=LINE, width=2):
        """A connector with a slight hand-drawn bow."""
        width = max(1, round(width * STYLE["lines"]["width_scale"]))
        distance = math.hypot(x2 - x1, y2 - y1)
        seed = hashlib.sha256(f"{x1},{y1},{x2},{y2}".encode()).digest()[0] / 255 - 0.5
        offset = STYLE["lines"]["sketch_offset"] * seed * 2 if distance > 40 else 0
        cx = (x1 + x2) / 2 - (y2 - y1) / max(1, distance) * offset
        cy = (y1 + y2) / 2 + (x2 - x1) / max(1, distance) * offset
        s = self.SUPERSAMPLE
        points = []
        for step in range(21):
            t = step / 20
            points.append(((1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t * t * x2,
                           (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t * t * y2))
        self.d.line([(px * s, py * s) for px, py in points], fill=color, width=width * s)
        self.svg.append(f'<path d="M {x1:.1f} {y1:.1f} Q {cx:.2f} {cy:.2f} {x2:.1f} {y2:.1f}" '
                        f'fill="none" stroke="{color}" stroke-width="{width}"/>')

    def _straight(self, x1, y1, x2, y2, color, width):
        s = self.SUPERSAMPLE
        self.d.line((x1 * s, y1 * s, x2 * s, y2 * s), fill=color,
                    width=max(1, round(width)) * s)
        self.svg.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                        f'stroke="{color}" stroke-width="{width}"/>')

    def _straight_dashes(self, x1, y1, x2, y2, color, width, dash, gap):
        length = math.hypot(x2 - x1, y2 - y1)
        if length <= 0:
            return
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        cursor = 0.0
        while cursor < length:
            end = min(cursor + dash, length)
            self._straight(x1 + ux * cursor, y1 + uy * cursor,
                           x1 + ux * end, y1 + uy * end, color, width)
            cursor = end + gap

    def rule(self, x1, y, x2, color=LINE, width=1.5):
        """A straight horizontal line, without the hand-drawn wobble of `line`."""
        self._straight(x1, y, x2, y, color, width)

    def vrule(self, x, y1, y2, color=LINE, width=1.5):
        """A straight vertical line."""
        self._straight(x, y1, x, y2, color, width)

    def _head(self, x, y, angle, color, width):
        for delta in (-0.52, 0.52):
            self.line(x, y,
                      x - 15 * math.cos(angle + delta), y - 15 * math.sin(angle + delta),
                      color, width)

    def arrow(self, x1, y1, x2, y2, color=MUTED, width=3):
        self.line(x1, y1, x2, y2, color, width)
        self._head(x2, y2, math.atan2(y2 - y1, x2 - x1), color, width)

    def arrow_both(self, x1, y1, x2, y2, color=MUTED, width=2):
        self.line(x1, y1, x2, y2, color, width)
        angle = math.atan2(y2 - y1, x2 - x1)
        self._head(x2, y2, angle, color, width)
        self._head(x1, y1, angle + math.pi, color, width)

    def curve_arrow(self, x1, y1, x2, y2, ctrl_x, ctrl_y, color=MUTED, width=2):
        s = self.SUPERSAMPLE
        points = []
        for step in range(25):
            t = step / 24
            points.append(((1 - t) ** 2 * x1 + 2 * (1 - t) * t * ctrl_x + t * t * x2,
                           (1 - t) ** 2 * y1 + 2 * (1 - t) * t * ctrl_y + t * t * y2))
        self.d.line([(px * s, py * s) for px, py in points], fill=color,
                    width=max(1, round(width)) * s)
        self.svg.append(f'<path d="M {x1:.1f} {y1:.1f} Q {ctrl_x:.1f} {ctrl_y:.1f} '
                        f'{x2:.1f} {y2:.1f}" fill="none" stroke="{color}" '
                        f'stroke-width="{width}"/>')
        self._head(x2, y2, math.atan2(y2 - ctrl_y, x2 - ctrl_x), color, width)

    def dashes(self, x1, y1, x2, y2, color=MUTED, width=2, dash=12, gap=10):
        self._straight_dashes(x1, y1, x2, y2, color, width, dash, gap)

    def dashed_arrow(self, x1, y1, x2, y2, color=MUTED, width=2):
        self._straight_dashes(x1, y1, x2, y2, color, width, 12, 9)
        self._head(x2, y2, math.atan2(y2 - y1, x2 - x1), color, width)

    # ------------------------------------------------------------------ text

    @staticmethod
    def _runs(s, cjk=False):
        """Split ``s`` into same-font runs. ``cjk=True`` sets the whole string in the CJK family."""
        if cjk:
            return [[CJK["family"], s]]
        runs = []
        for ch in s:
            family = svg_family(ch)
            if runs and runs[-1][0] == family:
                runs[-1][1] += ch
            else:
                runs.append([family, ch])
        return runs

    def _checked_runs(self, s, bold, cjk):
        """Split ``s`` into same-font runs, raising if a face has no glyph for one of them.

        PIL draws a character its face lacks as that face's notdef glyph instead of
        failing, which is a blank in the arrow subset.
        """
        runs = self._runs(s, cjk)
        for family, run in runs:
            face = FACES[(family, bold)]
            covered = glyph_coverage(face)
            if not covered.issuperset(map(ord, run)):
                char = next(ch for ch in run if ord(ch) not in covered)
                raise ValueError(f"{self.name}: Cannot draw {char!r} (U+{ord(char):04X}) because "
                                 f"{face.name} has no glyph for it. Text: {s!r}.")
        return runs

    def measure(self, s, size=28, bold=False, cjk=False):
        runs = self._checked_runs(s, bold, cjk)
        width = sum(self.d.textlength(run, font=font_of(fam, size, bold)) for fam, run in runs)
        top = min(font_of(fam, size, bold).getbbox(run, anchor="ls")[1] for fam, run in runs)
        bottom = max(font_of(fam, size, bold).getbbox(run, anchor="ls")[3] for fam, run in runs)
        return width, bottom - top

    def text(self, x, y, s, size=28, color=INK, bold=False, maxw=None, cjk=False):
        """Draw ``s`` with its top edge at ``y`` and return the advance width.

        Raises rather than drawing out of bounds, so a type-size change fails
        loudly instead of quietly overlapping something. It also raises for a
        character the face has no glyph for.
        """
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
            self.d.text((cursor * ss, baseline * ss), run, font=f_ss, fill=color, anchor="ls")
            svg_runs.append(f'<tspan x="{cursor:.2f}" font-family="{family}">'
                            f'{_escape(run)}</tspan>')
            cursor += self.d.textlength(run, font=f)
        self.svg.append(f'<text x="{x:.2f}" y="{baseline:.2f}" font-size="{size}" '
                        f'font-weight="{700 if bold else 400}" fill="{color}">'
                        f'{"".join(svg_runs)}</text>')
        return length

    def rich(self, x, y, parts, size=28, color=INK, bold=False):
        """Draw ``(text, cjk)`` parts side by side, each part choosing its own font family."""
        for s, cjk in parts:
            x += self.text(x, y, s, size, color, bold, cjk=cjk)
        return x

    def text_center(self, cx, y, s, size=28, color=INK, bold=False, cjk=False):
        width, _ = self.measure(s, size, bold, cjk)
        return self.text(cx - width / 2, y, s, size, color, bold, cjk=cjk)

    def text_right(self, rx, y, s, size=28, color=INK, bold=False, cjk=False):
        width, _ = self.measure(s, size, bold, cjk)
        return self.text(rx - width, y, s, size, color, bold, cjk=cjk)

    def box_text(self, x, y, w, h, s, size=28, color=INK, bold=False, cjk=False):
        width, height = self.measure(s, size, bold, cjk)
        self.text(x + (w - width) / 2, y + (h - height) / 2, s, size, color, bold,
                  maxw=w, cjk=cjk)

    def wrap(self, s, width, size=28, bold=False, cjk=False):
        """Greedily break ``s`` into lines no wider than ``width``.

        Breaks on spaces for Latin text and between characters for CJK, which
        has none.
        """
        words = s.split(" ") if " " in s else list(s)
        joiner = " " if " " in s else ""
        lines, current = [], ""
        for word in words:
            candidate = f"{current}{joiner}{word}" if current else word
            if current and self.measure(candidate, size, bold, cjk)[0] > width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

    def paragraph(self, x, y, s, width, size=20, color=MUTED, bold=False, cjk=False, gap=None):
        """Draw wrapped text and return the y below the last line."""
        gap = gap or size + 10
        lines = self.wrap(s, width, size, bold, cjk)
        for i, line in enumerate(lines):
            self.text(x, y + i * gap, line, size, color, bold, cjk=cjk)
        return y + len(lines) * gap

    # ------------------------------------------------------------------ panels

    def card(self, x, y, w, h, title, lines=(), color=INK, fill=WHITE, title_size=25,
             line_size=20, gap=31, pad=20):
        """A panel with a bold colored title and muted body lines."""
        self.rect(x, y, w, h, fill=fill)
        self.text(x + pad, y + pad - 2, title, title_size, color, bold=True, maxw=w - 2 * pad)
        ty = y + pad + title_size + 16
        for line in lines:
            self.text(x + pad, ty, line, line_size, MUTED, maxw=w - 2 * pad)
            ty += gap
        return ty

    def chip(self, x, y, s, color, fill, size=19, bold=True, pad=12, h=None, cjk=False):
        """A pill-shaped label sized to its text. Returns its width."""
        width, _ = self.measure(s, size, bold, cjk)
        h = h or size + 18
        self.rect(x, y, width + 2 * pad, h, fill=fill, radius=h, outline=False)
        self.box_text(x, y, width + 2 * pad, h, s, size, color, bold, cjk=cjk)
        return width + 2 * pad

    def header(self, tag, claim, subtitle=None):
        """Section tag, one-line claim and optional wrapped subtitle. Returns the
        y below the block."""
        self.text(self.MARGIN, 34, tag, 24, TEAL, bold=True)
        self.text(self.MARGIN, 74, claim, 42, INK, bold=True)
        if subtitle is None:
            return 140
        return self.paragraph(self.MARGIN, 136, subtitle, self.w - 2 * self.MARGIN,
                              size=23, gap=32) + 14

    def footer(self, takeaway):
        """A rule and a wrapped takeaway line pinned to the bottom margin."""
        lines = self.wrap(takeaway, self.w - 2 * self.MARGIN, 22)
        y = self.h - 52 - 30 * len(lines)
        if self._content_bottom > y - 16:
            raise ValueError(
                f"{self.name}: content reaches {self._content_bottom:.0f} but the footer "
                f"rule sits at {y:.0f}. Make the canvas "
                f"{self._content_bottom + 16 - y:.0f}px taller.")
        self.rule(self.MARGIN, y, self.w - self.MARGIN)
        self.paragraph(self.MARGIN, y + 20, takeaway, self.w - 2 * self.MARGIN, size=22, gap=30)

    # ------------------------------------------------------------------ output

    def paste(self, im, x, y, w, h):
        """Place a raster image in the ``w``x``h`` region at ``(x, y)``.

        The SVG embeds it base64 so the vector file stays self-contained.
        """
        import base64
        import io

        self._content_bottom = max(self._content_bottom, y + h)
        if not self._gate.on:
            return

        s = self.SUPERSAMPLE
        scaled = im.convert("RGB").resize((round(w * s), round(h * s)), Image.LANCZOS)
        self.im.paste(scaled, (round(x * s), round(y * s)))
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="PNG", optimize=True)
        data = base64.b64encode(buf.getvalue()).decode()
        self.svg.append(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                        f'xlink:href="data:image/png;base64,{data}"/>')

    def chart(self, fig, x, y, w, h):
        """Render a matplotlib figure into the ``w``x``h`` region at ``(x, y)``.

        Drawn at the supersampled resolution so its text is as sharp as the
        canvas's own.
        """
        import io

        fig.set_size_inches(w / 100, h / 100)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100 * self.SUPERSAMPLE, facecolor=self.bg)
        buf.seek(0)
        self.paste(Image.open(buf), x, y, w, h)

    def frame(self, width):
        """The current drawing as an RGB image ``width`` pixels wide (GIF frames)."""
        return self.im.resize((width, round(self.h * width / self.w)), Image.LANCZOS)

    def rendered(self):
        return self.im.resize((self.w * self.PNG_SCALE, self.h * self.PNG_SCALE), Image.LANCZOS)

    def save(self):
        self.rendered().save(self.out_dir / f"{self.name}.png", optimize=True)
        (self.out_dir / f"{self.name}.svg").write_text(
            "\n".join(self.svg + ["</svg>"]), encoding="utf-8")

    def save_plain(self, crop_top, suffix="-plain"):
        """Save a variant with the in-figure title band cropped off.

        Pans the SVG viewBox and crops the PNG instead of redrawing, so the
        titled and plain variants cannot drift apart.
        """
        name = f"{self.name}{suffix}"
        new_h = self.h - crop_top
        s = self.SUPERSAMPLE
        cropped = self.im.crop((0, crop_top * s, self.w * s, self.h * s))
        cropped.resize(
            (self.w * self.PNG_SCALE, new_h * self.PNG_SCALE), Image.LANCZOS
        ).save(self.out_dir / f"{name}.png", optimize=True)
        head = (
            f'<svg {SVG_NAMESPACES} width="{self.w}" height="{new_h}" '
            f'viewBox="0 {crop_top} {self.w} {new_h}" role="img">'
            f"<title>{_escape(self.title)}</title>"
        )
        svg = [head, *self.svg[1:], "</svg>"]
        (self.out_dir / f"{name}.svg").write_text("\n".join(svg), encoding="utf-8")


def save_gif(frames, durations_ms, path, colors=128):
    """Write ``frames`` as a looping GIF with one palette shared by every frame.

    A per-frame palette makes flat panel fills flicker between near-identical
    colors. Quantizing a montage of all frames once keeps them stable.
    """
    w, h = frames[0].size
    step = max(1, len(frames) // 12)
    sample = frames[::step]
    montage = Image.new("RGB", (w, h * len(sample)), BG)
    for i, im in enumerate(sample):
        montage.paste(im, (0, i * h))
    palette = montage.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    indexed = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    indexed[0].save(path, save_all=True, append_images=indexed[1:], duration=durations_ms,
                    loop=0, disposal=1, optimize=False)
