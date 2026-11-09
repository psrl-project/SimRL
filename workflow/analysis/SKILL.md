---
name: analysis
description: Diagnose where span goes in one simulator run. Replays a selected validate row with full telemetry and attributes its idle time to the requests that bound each training step.
---

# Analysis

## Non-negotiable

1. **Diagnose, never claim a speedup.** A speedup is the `validate` unit's output. This unit
   explains a run. If a diagnosis suggests a mechanism, say what experiment would test it and
   stop there.
2. **Every number comes from a replayed real run that passed the fidelity gate.** If the replay
   disagrees with the row on any gated field, stop and report the mismatch. Do not diagnose a run
   that is not the one the row measured.
3. **Every cross-source check must pass.** The reconstruction is checked against streams it did not
   read. A failure means the reconstruction or the telemetry is wrong. Fix the simulator's missing
   sync point, do not widen the tolerance.
4. **A bound is reported with its assumptions.** `span_solo_all` ignores fleet capacity entirely.
   Large headroom is necessary for a mechanism to win, never sufficient.
5. **Rank hypotheses by share of total idle time.** Each hypothesis names the measurement that
   supports it and the `validate` experiment that would falsify it.

**Model split.** Choosing what to observe, writing a reader or a probe, reading a diff of two
diagnoses, and deciding the loop has converged need judgment, so do them at the caller's own model
(Sonnet or above). The mechanical steps have a pass or fail answer and can go to the `analysis`
subagent with an explicit `model: "haiku"` on that `Agent` call: preflight, the permission check,
`replay.run` and `fidelity`, `diagnose.write`, and appending a round to `deepen.json`. A Haiku run may
stop the loop on a `cap` or `invalid` result. It may not stop it on `progress` and may not append to
any `lessons.md`.

## Steps

1. Export `SIMRL_WORKSPACE` and run `python workflow/analysis/scripts/preflight.py`. Stop on a
   non-zero exit.
2. Load the `summary.json` you were given. If no row ids were named, run
   `scripts/select.py`'s `pick` to choose at most 6, and record each row's reason.
3. For each row: `scripts/replay.py`'s `run` into `/tmp/simrl_analysis/<experiment>/<row>/`, then
   `fidelity` against the row. Any False means stop.
4. `scripts/diagnose.py`'s `write` into `outputs/analysis/<experiment>/<row>/`.
5. When a point has both a control and a treatment row, diff their diagnoses: which components of
   idle time moved, and by how much. That diff is what explains a win or a loss.
6. Fill `reference/report.md`. Append mechanism lessons to `memory/lessons.md` under its own rules.

## Deepening

The first diagnosis often leaves idle time it cannot pin on a request. Deepen by adding one
observation, replaying, and diagnosing again. There are three tools, and the first one that fits is
the right one.

| The observation is | Use | Add a file to |
|---|---|---|
| Already in a stream, or derivable from the reconstruction | A reader | `srl/diagnosis/readers/` |
| Not in any stream, and visible at a simulator event | A probe | `srl/diagnosis/probes/` |
| A different view of numbers you already have | A figure | `srl/visualizer/figures/` |

`docs/development/diagnosis-extensions.md` has the protocol of each. `workflow/_shared/PERMISSIONS.md`
says what you may and may not touch, and the short version is: add files, never edit an existing one.
Pass `readers=[...]` to `diagnose.write` to run yours, `figures=[...]` to draw yours, and
`probes=[...]` to `replay.run` to attach one.

A probe is only usable if the replay with it attached still passes `fidelity` against the original
row. If it does not, the probe changed the run. Drop it and say so.

Each round appends to `outputs/analysis/<experiment>/<row>/deepen.json`:
`{"round", "unexplained_share", "fidelity_ok", "new_probes"}`, where `unexplained_share` is
`scripts/deepen.py`'s `unexplained_share(diagnosis)`. Then run
`python workflow/analysis/scripts/deepen.py decide --history <that file>`. Exit 1 means stop.

| `kind` | Meaning | Who may stop on it |
|---|---|---|
| `cap` | Three rounds, or two probes added | Anyone |
| `invalid` | The last replay disagrees with its row | Anyone |
| `progress` | The last round lowered the share by under 0.05, or it is zero | The caller's model only |

Every round replays the same `replay.spec`. Changing a config field or a workload is a different run,
which is `validate`'s job, and you never claim a speedup.

## Reference

| File | Holds |
|---|---|
| `reference/metrics.md` | Exact definition of every quantity reported |
| `reference/report.md` | The report template to fill |
| `memory/lessons.md` | Cross-run gotchas, never result numbers |
| `workflow/_shared/lessons.md` | Gotchas every unit shares |
| `workflow/_shared/PERMISSIONS.md` | What this unit may create, edit and never touch |
| `scripts/` | Deterministic work: preflight, select, replay, diagnose, deepen |
