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

## Style

`style.json` and the two Kalam faces are vendored here, so a clean clone can
redraw everything. The CJK entry in `style.json` points at the Latin face
because every figure in this repository is set in English.
