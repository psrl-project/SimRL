# Figures

Every figure in the README and the docs site is drawn by a script here.

```bash
make -C docs figures
```

Outputs go to `assets/` for the README and `docs/_static/img/` for the site, so
an embed and its source cannot drift apart.

| Script | Draws |
|---|---|
| `draw_architecture.py` | the three-stage pipeline |
| `draw_capabilities.py` | the four things you can do with SimRL |

## Style and fonts

`style.json` and `fonts/` are vendored here, so a clean clone can redraw
everything. Text is set in Kalam, which has no `→`. Characters above U+00FF go
to the CJK slot of `style.json`, which holds `WenKai-Arrow.ttf`, a one-glyph
subset of [LXGW WenKai](https://github.com/lxgw/LxgwWenKai) (SIL Open Font
License 1.1) that draws only that arrow.

`canvas.py` checks every character against the face that will draw it and
raises `ValueError` when the face has no glyph, because PIL would otherwise
draw a box or nothing. The check reads each face with `fonttools`, so redrawing
requires it. `matplotlib` already brings it in.

To draw another character above U+00FF, add its code point to `--unicodes` and
rebuild the subset from the full `LXGWWenKai-Regular.ttf`:

```bash
python -m fontTools.subset LXGWWenKai-Regular.ttf \
    --unicodes=U+2192 --output-file=docs/figures/fonts/WenKai-Arrow.ttf
```
