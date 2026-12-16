# Figures

Every figure in the README and the docs site is drawn by a script. Most are drawn here.
The mechanism diagrams are drawn by the deck's scripts and imported, because the deck and
the site share one visual family and a second implementation would drift from it.

```bash
make -C docs figures
```

Outputs go to `assets/` for the README and `docs/_static/img/` for the site, so
an embed and its source cannot drift apart.

| Script | Produces |
|---|---|
| `draw_layers.py` | the four-layer pipeline |
| `draw_system_map.py` | one clock, one queue, three kinds of participant |
| `draw_capabilities.py` | the four things you can do with SimRL |
| `draw_verl_alignment.py` | a real verl run against its SimRL simulation, read from two run directories under `outputs/` and described below |
| `replay/render_demo.py` | the keyframe sequences used by the simulator pages, redrawn from the committed traces without running a simulation |
| `replay/replay_stages.py` | the traces in `replay/traces/`, re-recorded by running a simulation. `make -C docs figures` does not run it |
| `import_deck.py` | the mechanism diagrams, copied from the deck that lives beside this repository |

## The deck figures are imported, not redrawn

`import_deck.py` holds the one mapping from a deck figure to its docs asset name. Run it with
the deck's figures directory, which is not in this repository:

```bash
python docs/figures/import_deck.py --from $DECK_FIGURES
```

The script copies both the PNG and the SVG into `docs/_static/img/deck/`, and rewrites the SVG
font URLs to the faces vendored here. It refuses a figure with a character outside ASCII,
because the vendored CJK face is a subset and would draw a box for anything else.

`make -C docs figures` does not run it, because the deck is not part of a clone. An imported
figure changes when the deck is redrawn, so copy it again and reread the page's caption, which
states what the figure shows rather than how it was measured.

## The verl alignment figure reads two runs

`draw_verl_alignment.py` draws from run directories that are not committed, so on a clean clone
`make -C docs figures` stops at it until both exist. `outputs/simulate/verl_aligned` is what
`bash examples/simulate/verl_aligned.sh` writes. `outputs/simulate/verl_aligned_drop_real` is the real
verl run, converted from its telemetry directory by
`srl-verl-plot <telemetry dir> --output-dir outputs/simulate/verl_aligned_drop_real`.

The script prints the span and the two busy-time means drawn in its footer, each against the real run.
The README's `Run a simulation` section quotes them, so update it whenever the figure is redrawn.

## Replay frames are an archive

The keyframes on the simulator pages describe one recorded run of each stage, at the commit
pinned as `COMMIT` in `replay/common.py`. That run passed its own checks and agreed on both
engines, but the frames say nothing about what the simulator does today or under its default
settings.

`render_demo.py` only redraws them from the committed traces, so its output is deterministic,
and it refuses a trace that failed a check or whose engines disagreed. `replay_stages.py` is
the one script that re-records. It exports `srl/` at the pinned commit into the git-ignored
`.pinned/`, runs each stage on the native and the C++ engine, and overwrites the tracked
`replay/traces/stage-*.json`.

## Style and fonts

`style.json` and `fonts/` are vendored here, so a clean clone has every color and face the scripts
draw with. Text is set in Kalam, which has no `→`. Characters above U+00FF go
to the CJK slot of `style.json`, and so does any string drawn with `cjk=True`.

The slot holds `WenKai-Arrow.ttf`, a subset of
[LXGW WenKai](https://github.com/lxgw/LxgwWenKai) that keeps ASCII and `→`. It
is renamed to `SimRL Figure` because the upstream name is reserved. The
licence, SIL Open Font License 1.1, is in `fonts/OFL.txt`.

`canvas.py` checks every character against the face that will draw it and
raises `ValueError` when the face has no glyph, because PIL would otherwise
draw a box or nothing. The check reads each face with `fonttools`, so redrawing
requires it, and so does rebuilding the subset. `matplotlib` already brings it
in.

To draw another character, add its code point to `--unicodes` and rebuild from
the upstream `LXGWWenKai-Regular.ttf`, run from the repository root. Keep the
rename, because the licence does not let a modified copy carry the reserved
name:

```bash
python -m fontTools.subset LXGWWenKai-Regular.ttf \
    --unicodes="U+0020-007E,U+2192" --name-IDs+=13,14 \
    --output-file=docs/figures/fonts/WenKai-Arrow.ttf
python - <<'EOF'
from fontTools.ttLib import TTFont

path = "docs/figures/fonts/WenKai-Arrow.ttf"
font = TTFont(path, recalcBBoxes=False, recalcTimestamp=False)
names = {1: "SimRL Figure", 3: "SimRL Figure 1.530", 4: "SimRL Figure",
         6: "SimRL Figure-Regular", 16: "SimRL Figure"}
for name_id, value in names.items():
    font["name"].setName(value, name_id, 3, 1, 0x409)
font.save(path)
EOF
```

`--name-IDs+=13,14` keeps the licence entries that the subsetter drops by
default. Name ID 3 carries the upstream version, so update it when building from
a newer release.
