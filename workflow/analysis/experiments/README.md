# Experiments

Generated files, gitignored except this one. They are scratch for the analysis agent, the way
`workflow/validate/experiments/` is for validate.

| Where | What |
|---|---|
| `*.py` here | Rerun drivers. Each exposes `build(spec: dict, output_dir: Path | None) -> tuple[Simulator, int]` so `scripts/rerun.py` can re-run one row with full telemetry. See `workflow/validate/experiments/smoke.py` for the shape. |
| `readers/*.py` | Diagnosis readers. Each registers with `@register_reader`, and `scripts/diagnose.py` loads every file. |
| `probes/*.py` | Probes. Each registers with `@register_probe`, and `scripts/rerun.py` loads every file when you ask for a probe. |
| `figures/*.py` | Figures. Each registers with `@register_figure`, and `scripts/diagnose.py` loads every file. |
| `standalone/*.py` | Freely-designed scripts testing a mechanism by changing a config field and running a fresh `simulate`, when no existing bundle holds that change. No `build(spec, output_dir)` contract, no fidelity gate -- this is not a rerun of a row. Run by the caller under a 10-minute wall-clock cap (`timeout 600`); must write `<out_dir>/progress.log` incrementally. Keep telemetry narrow (no `full`-level-equivalent streams) and the design no slower than the question needs. |

A file whose name starts with an underscore is skipped. A plugin that proved worth keeping is moved
into `srl/diagnosis/` by a person. See `workflow/_shared/PERMISSIONS.md` for when, and delete the scratch
copy when you do, because a registered name can only exist in one place.

A `standalone/` script's progress log is `<out_dir>/progress.log`: open it for append, write one
line per unit of work (one grid point, one iteration range, one step), each line starting with a
wall-clock timestamp, and `flush()` after every line. A `timeout 600` kill leaves this file exactly
as it was at the last flushed line and nothing else, which is what makes a killed run still
interpretable. A final summary line is welcome but is not a substitute for the incremental ones.
