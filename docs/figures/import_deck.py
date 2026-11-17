"""Copy the conceptual figures the deck draws into the docs image tree.

The deck under the blog directory already draws the mechanism diagrams this site
uses, in the same visual family. Importing them keeps the two in step without a
second drawing implementation, and the mapping below is the only list that says
which deck figure belongs to which docs page.

The SVG copies have their font URLs rewritten to this repository's vendored
fonts. The deck embeds them relative to its own directory, and its CJK face is
the full LXGW WenKai rather than the ASCII subset here, so a figure with a glyph
outside ASCII is refused instead of imported with a box.

Usage:
    python import_deck.py --from <deck>/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

FIGURES = Path(__file__).resolve().parent
IMG = FIGURES.parent / "_static" / "img" / "deck"

# Deck stem -> docs asset stem. The captions live on the pages, not here.
IMPORTS = {
    "s14_profiler": "profiler",
    "s15_workload": "workload",
    "cost_models": "cost-models",
    "s18_kernel_cost": "kernel-sol",
    "s18b_caches": "shape-cache-lattice",
    "s19_stages": "participant-stages",
    "s20_naive_vs_jump": "naive-vs-jump",
    "s21_closed_form": "closed-form",
    "jump_decision": "jump-decision",
    "s22_block_identity": "block-identity",
    "s26_loop": "speculate-commit-rollback",
    "s26b_rollback_scope": "rollback-scope",
    "s26c_advance_tradeoff": "lock-step-vs-queue",
    "s27_undo": "undo",
    "s31_policy_table": "policy-layers",
}

# The deck writes its own directory into every face, and names the CJK face after
# the upstream font. Both change when the file moves into `_static/img/deck/`.
REWRITES = {
    "src:url(\"../scripts/fonts/Kalam-Regular.ttf\")": "src:url(\"../../../figures/fonts/Kalam-Regular.ttf\")",
    "src:url(\"../scripts/fonts/Kalam-Bold.ttf\")": "src:url(\"../../../figures/fonts/Kalam-Bold.ttf\")",
    "src:url(\"../scripts/fonts/LXGWWenKai-Regular.ttf\")": "src:url(\"../../../figures/fonts/WenKai-Arrow.ttf\")",
    'font-family:"LXGW WenKai"': 'font-family:"SimRL Figure"',
    'font-family="LXGW WenKai"': 'font-family="SimRL Figure"',
}


def rewrite_svg(text: str, stem: str) -> str:
    """Point one deck SVG at this repository's fonts.

    Args:
        text: The SVG as the deck wrote it.
        stem: Deck stem, used only in the error message.

    Returns:
        str: The SVG with its face URLs and CJK family name replaced.

    Raises:
        ValueError: If the figure contains a non-ASCII character, because the
            vendored face is an ASCII subset and would draw a missing glyph.
    """
    bad = sorted({ch for ch in text if ord(ch) > 0x7E})
    if bad:
        raise ValueError(f"{stem} contains non-ASCII text {bad!r} and cannot use the vendored face.")
    for old, new in REWRITES.items():
        text = text.replace(old, new)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="source", required=True, type=Path,
                        help="The deck's figures directory, the one holding the sNN_*.svg files.")
    args = parser.parse_args()
    if not args.source.is_dir():
        parser.error(f"{args.source} is not a directory.")
    IMG.mkdir(parents=True, exist_ok=True)
    for stem, name in IMPORTS.items():
        svg = args.source / f"{stem}.svg"
        png = args.source / f"{stem}.png"
        if not svg.is_file() or not png.is_file():
            raise FileNotFoundError(f"{stem} needs both {svg.name} and {png.name} in {args.source}.")
        (IMG / f"{name}.svg").write_text(rewrite_svg(svg.read_text(encoding="utf-8"), stem), encoding="utf-8")
        (IMG / f"{name}.png").write_bytes(png.read_bytes())
        print(f"Wrote {IMG / name}.png and .svg.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
