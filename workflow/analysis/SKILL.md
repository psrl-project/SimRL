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
   supports it and the `validate` experiment that would falsify it. Deepening's hypothesis tree
   (below) is where they come from.

**Model split.** Choosing what to observe, writing a reader or a probe, reading a diff of two
diagnoses, and deciding the loop has converged need judgment, so do them at the caller's own model
(Sonnet or above). The mechanical steps have a pass or fail answer and can go to the `analysis`
subagent with an explicit `model: "haiku"` on that `Agent` call: preflight, the permission check,
`replay.run` and `fidelity`, `diagnose.write`, `observe.py`, and `hypotheses.py decide`. A Haiku run may stop on a
`cap` or `invalid` result. It may not `add`, `conclude`, `erratum` or `synthesize`, give a confidence, declare
`converged`, or append to any `lessons.md`.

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

The first diagnosis shows where time went. Deepening asks why, as a tree of hypotheses kept in
`outputs/analysis/<experiment>/<row>/hypotheses.json` and driven by `scripts/hypotheses.py`.

1. **List hypotheses first.** Each is a node with a `claim`, a `prediction` (what you will see if it is
   true), `refutes_if` (what you will see if it is false) and a free-text `phenomenon`. Start with several.
   They may compete to explain one phenomenon, or concern different ones. The prediction is frozen when
   the node is added, so evidence cannot rewrite it.
2. **Test a node.** Write the reader, probe or figure its prediction needs (table below), replay, read the
   logs, and `conclude` the node as `confirmed`, `refuted` or `inconclusive`. A node may use several tools.
3. **Give a confidence** between 0 and 1 in the *conclusion*, not in the hypothesis. A refuted claim held
   at 0.9 is understood. Every conclusion points at the files that justify it as `<file>#<where>`, and the
   file must exist. A node with no pointer is capped at 0.5.
4. **Go deeper.** A concluded node may get children, which are more specific hypotheses. A node still open
   cannot have any.
5. Run `python workflow/analysis/scripts/hypotheses.py decide --file <hypotheses.json>`. Exit 1 means stop.

6. **Conclude the tree.** When no node is open, write one conclusion with `hypotheses.py synthesize`. It
   answers the questions the analysis started from, one `--answer "question::answer"` each. It must name every
   node exactly once, as something the answer `--rests-on` or as `--unresolved`, and every `inconclusive` node
   or node below 0.8 must be unresolved. Its confidence is capped at the weakest node it rests on. Only the
   caller's model writes it, because it needs the whole tree and every diagnosis in view.

A tree holds at most 10 roots and goes at most 10 levels deep. Nothing else is limited: any number of
children, probes, readers and replays (`select.pick` still bounds the rows). A concluded node cannot be
rewritten, but `hypotheses.py erratum` appends a correction to it.

| `kind` | Meaning | Who may stop on it |
|---|---|---|
| `invalid` | A node's replay disagrees with its row | Anyone |
| `cap` | No hypothesis can be added and the tree has not converged | Anyone |
| `converged` | No node is open, none is `inconclusive`, and every confidence is at least 0.8 | The caller's model only |

`decide` also says whether the conclusion is `missing`, `current`, or `stale` because nodes were added
after it was written. A `cap` is a result: report what it left open, and do not raise the limits.

| The observation is | Use | Write the file in |
|---|---|---|
| Already in a stream, or derivable from the reconstruction | A reader | `workflow/analysis/experiments/readers/` |
| Not in any stream, and visible at a simulator event | A probe | `workflow/analysis/experiments/probes/` |
| A different view of numbers you already have | A figure | `workflow/analysis/experiments/figures/` |

**Look before you write.** `srl/diagnosis/readers/README.md` and `srl/diagnosis/probes/README.md` list the
readers and probes the repository already has, with the streams each needs and the question each answers. If
one fits, use it by name instead of writing another. The agentic and session scheduler readers there are not
default, so pass them as `readers=[...]`. To replay a row with probes and run only the readers you name, or to
run readers on a trace that has already passed the gate, use `scripts/observe.py`.

What you write is scratch, like `validate`'s experiment scripts. You never write into `srl/`. The
scripts load everything in those directories, so there is nothing to register by hand. Whether a
plugin is worth keeping is not your call. If one proved itself, say so in the report and name its
file, and a person decides whether to move it into `srl/diagnosis/`.

`docs/development/diagnosis-extensions.md` has the protocol of each. `workflow/_shared/PERMISSIONS.md`
says what you may and may not touch, and when a plugin is worth promoting. Pass `readers=[...]` to
`diagnose.write` to run yours, `figures=[...]` to draw yours, and `probes=[...]` to `replay.run` to
attach one.

A probe is only usable if the replay with it attached still passes `fidelity` against the original
row. If it does not, the probe changed the run: `conclude` the node with `--fidelity-failed`, which
marks it `invalid`, drop the probe and say so.

Cite evidence from `outputs/analysis/`, not from the replay's `/tmp` trace: re-replaying into a trace directory
deletes the probe files cited there. A node that is only half proven should be split into two nodes, one claim each.

Every replay uses the same `replay.spec`. Changing a config field or a workload is a different run,
which is `validate`'s job, and you never claim a speedup.

## Reference

| File | Holds |
|---|---|
| `reference/metrics.md` | Exact definition of every quantity reported |
| `reference/report.md` | The report template to fill |
| `memory/lessons.md` | Cross-run gotchas, never result numbers |
| `workflow/_shared/lessons.md` | Gotchas every unit shares |
| `workflow/_shared/PERMISSIONS.md` | What this unit may create, edit and never touch |
| `scripts/` | Deterministic work: preflight, select, replay, diagnose, observe, hypotheses |
| `srl/diagnosis/readers/README.md`, `srl/diagnosis/probes/README.md` | The readers and probes that already exist, and what each answers |
