# Figures

Every figure in the README and the docs site is drawn by a script here.

```bash
make -C docs figures
```

Outputs go to `assets/` for the README and `docs/_static/img/` for the site, so
an embed and its source cannot drift apart.

| Script | Draws |
|---|---|
| `draw_layers.py` | the four-layer pipeline |
| `draw_system_map.py` | one clock, one queue, three kinds of participant |
| `draw_capabilities.py` | the four things you can do with SimRL |
| `replay/render_demo.py` | the keyframe sequences used by the simulator pages |

## Style and fonts

`style.json` and `fonts/` are vendored here, so a clean clone can redraw
everything. Text is set in Kalam, which has no `→`. Characters above U+00FF go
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
