# Experiments

Generated files, gitignored except this one. They are scratch for the analysis agent, the way
`workflow/validate/experiments/` is for validate.

| Where | What |
|---|---|
| `*.py` here | Replay drivers. Each exposes `build(spec: dict, output_dir: Path | None) -> tuple[Simulator, int]` so `scripts/replay.py` can re-run one row with full telemetry. See `workflow/validate/experiments/smoke.py` for the shape. |
| `readers/*.py` | Diagnosis readers. Each registers with `@register_reader`, and `scripts/diagnose.py` loads every file. |
| `probes/*.py` | Probes. Each registers with `@register_probe`, and `scripts/replay.py` loads every file when you ask for a probe. |
| `figures/*.py` | Figures. Each registers with `@register_figure`, and `scripts/diagnose.py` loads every file. |

A file whose name starts with an underscore is skipped. A plugin that proved worth keeping is moved
into `srl/diagnosis/` by a person. See `workflow/_shared/PERMISSIONS.md` for when, and delete the scratch
copy when you do, because a registered name can only exist in one place.
