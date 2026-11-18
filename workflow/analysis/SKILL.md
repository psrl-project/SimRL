---
name: analysis
description: Diagnose where span goes in one simulator run, or how two runs (a simulation against a reference, or a treatment against a control) differ. Replays a selected validate row, or prepares any row, script or bundle, with full telemetry, and attributes idle time to the requests that bound each training step.
---

# Analysis

## Non-negotiable

1. **Diagnose, never claim a speedup.** A speedup is the `validate` unit's output. This unit
   explains a run. If a diagnosis suggests a mechanism, say what experiment would test it and
   stop there.
2. **Every number comes from a replayed real run that passed the fidelity gate.** If the replay
   disagrees with the row on any gated field, stop and report the mismatch. Do not diagnose a run
   that is not the one the row measured. A real-run bundle (`manifest.json`'s `source` is `verl` or
   `psrl`) is never replayed. Its numbers come straight from its own streams, and there is nothing
   to gate them against.
3. **Every cross-source check must pass.** The reconstruction is checked against streams it did not
   read. A failure means the reconstruction or the telemetry is wrong. Fix the simulator's missing
   sync point, do not widen the tolerance.
4. **A bound is reported with its assumptions.** `span_solo_all` ignores fleet capacity entirely.
   Large headroom is necessary for a mechanism to win, never sufficient.
5. **Rank hypotheses by share of total idle time.** Each hypothesis names the measurement that
   supports it and the `validate` experiment that would falsify it. Deepening's hypothesis tree
   (below) is where they come from.

**Model split.** Choosing what to observe, writing a reader or a probe, reading a diff of two
diagnoses, running the observer step, and deciding the loop has converged need judgment, so do
them at the caller's own model (Sonnet or above). The observer subagent itself is never dispatched
at a cheaper model, for the same reason. The mechanical steps have a pass or fail answer and can
go to the `analysis` subagent with an explicit `model: "haiku"` on that `Agent` call: preflight,
the permission check, `scripts/prepare.py`, `replay.run` and `fidelity`, `diagnose.write`,
`observe.py`, `observations.py check`, and `hypotheses.py decide`. A Haiku run may stop on a `cap`
or `invalid` result. It may not `add`, `conclude`, `erratum` or `synthesize`, give a confidence,
declare `converged`, or append to any `lessons.md`.

## Steps

1. Export `SIMRL_ENV_HOME`. Run every script of this unit that imports `srl` as
   `python workflow/_shared/scripts/workspace.py run --commit <commit> -- python workflow/analysis/scripts/<script>.py ...`,
   where `<commit>` is the commit recorded under `code` in the rows or bundles under study, see step 3. The commit
   pins the drivers under `experiments/`, not the scratch plugins. A new run of your own needs a new commit: once
   its driver is written, snap ONCE with `python workflow/_shared/scripts/pin.py snap`, which prints it, run
   every command of that comparison with that commit, and snap again only when you mean to change the code.
   `run root` is for a single one-off command. Start with `preflight.py`. Stop on a non-zero exit.
2. Load the `summary.json` you were given. If no row ids were named, run
   `scripts/select.py`'s `pick` to choose at most 6, and record each row's reason.
3. For each row: `scripts/replay.py`'s `run` into `/tmp/simrl_analysis/<workspace>/<experiment>/<row>/`, then
   `fidelity` against the row. `<workspace>` is the name of the dev workspace the command ran in, or the 12 hex
   digits of the commit for `run root` and `run --commit`, so two workspaces replaying one row never overwrite
   each other's trace. `pin.scratch_root()` returns `/tmp/simrl_analysis/<workspace>`, and `observe.py` uses it.
   Any False means stop. A replay also refuses a row whose `code.commit`
   differs from the commit it is pinned to, and the error names the `workspace.py run --commit <sha>` that pins the
   right one.

   Replaying or zooming something that was already recorded, which includes `prepare.py --row`, always uses
   `--commit` with the commit it recorded. A snapshot of a changed tree is a different commit and a replay on it
   is refused, so a snapshot is for a new run only.
   Scratch probes, readers and figures are read from `workflow/analysis/experiments/` of the code root, the workspace
   the command runs in. A run of an old commit happens in a replay workspace that is given the scratch plugins of the
   main checkout each time, so a plugin written after the row was recorded still attaches. That copy adds new
   plugins and updates changed ones and never deletes, so a plugin removed from the main checkout stays in a replay
   workspace that already holds it and is still loaded there. A dev workspace holds the plugins it was given when
   `new` made it. They are not part of the snapshot, which keeps writing a plugin from changing the code identity.
4. `scripts/diagnose.py`'s `write` into `outputs/analysis/<experiment>/<row>/`.
5. When a point has both a control and a treatment row, diff their diagnoses: which components of
   idle time moved, and by how much. That diff is what explains a win or a loss.
6. Fill `reference/report.md`. Append mechanism lessons to `memory/lessons.md` under its own rules.

## Observing

Every run, comparison or sweep row alike, starts before any hypothesis, with `scripts/prepare.py`:
a single sweep row needs this step too, with no reference, so that its one hypothesis root has an
observation to cite.

1. Build the bundle(s): `--row`/`--script`/`--bundle` for the run under study, optionally
   `--ref-row`/`--ref-script`/`--ref-bundle`/`--expect` for what it is compared against (a sweep
   row with nothing to compare against passes none of these). This writes `session.json` naming
   each bundle's directory, from which its `brief.json` and `plots/instance_load.png` are found by
   convention, and `diff.json` when there are two bundles. `--row` and `--ref-row` replay the row through
   `replay.run`, so run `prepare.py` under `python workflow/_shared/scripts/workspace.py run --commit <commit> --`,
   with the commit the row recorded in its `code`. A row and its reference row must have been recorded on that
   same commit.
2. Dispatch the `observer` subagent (`.claude/agents/observer.md`) with that `session.json`, at
   Sonnet or above. It writes `observations.json`: at most 10 observations, each backed by
   pointers into a brief or the diff, or marked `source: figure` when only the PNG shows it so
   far.
3. Run `scripts/observations.py check` against it. A non-empty result means the observer's file
   is wrong, not that the run is: send it back to the observer, do not patch its output yourself.

Every hypothesis root in the next section cites one of these observations by id. A `source:
figure` observation is not citable until a reader confirms it in the streams and the observation
is rewritten with real pointers.

## Zooming

An observation that names windows is not yet something a hypothesis can cite a probe or finer
telemetry against: the coarse bundle's brief has no more detail than a window summary. Run this
step when an observation names windows and the hypothesis you are about to write needs a probe or
a reader at full telemetry to test its prediction there. Skip it, and use readers directly on the
coarse bundle instead, when `session.json` reports the bundle `bundle_replayable: false`: that
bundle's manifest names a source other than `sim`, or is `sim`-sourced but carries no config, so
there is no run `zoom.py` can rebuild.

Zoom into one window of interest per run: one zoom bundle covers one window, never several at
once, and the same window is not re-zoomed again and again without a reason (a code change, a
different probe set, a cache gone stale). `zoom.py` caches a breakpoint of the prefix it rebuilds
up to each window's start in `breakpoints/` inside the PARENT bundle's own directory, not under
`outputs/analysis/`, so nothing that cleans up analysis outputs removes it.

1. Run `python workflow/_shared/scripts/workspace.py run --commit <commit> -- python workflow/analysis/scripts/zoom.py
   --bundle <session bundle> --window <index> --probe <name> --out <dir>`. `<commit>` is the commit in the
   bundle's `manifest.json` under `code`. `<index>` is the window index the observation gave in its `windows`
   field, and `<name>` is the probe the hypothesis needs (repeatable, omit it for readers only). Pass
   `--t0 <seconds> --t1 <seconds>` instead of `--window` to name an explicit span, when the window of interest
   is not one of the brief's own windows.
2. Read the zoom bundle's `brief.json` and, when a probe was attached, its `probe/<name>` records
   under `<dir>/logs`.
3. Cite these pointers from the hypothesis node, the same way a reader's output is cited. Record
   the zoom in `reference/report.md`: window, probes, `from_breakpoint`, fidelity.

## Deepening

The first diagnosis shows where time went. Deepening asks why, as a tree of hypotheses kept in
`outputs/analysis/<experiment>/<row>/hypotheses.json` and driven by `scripts/hypotheses.py`.

1. **List hypotheses first.** Each root cites an observation from `observations.json` by id
   (`--observation O3`), which must exist and must not be `source: figure`. Each node is a
   `claim`, a `prediction` (what you will see if it is true), `refutes_if` (what you will see if
   it is false) and a free-text `phenomenon`. Start with several. They may compete to explain one
   observation, or concern different ones. The prediction is frozen when the node is added, so
   evidence cannot rewrite it.
2. **Test a node.** Write the reader, probe or figure its prediction needs (table below), replay, read the
   logs, and `conclude` the node as `confirmed`, `refuted` or `inconclusive`. A node may use several tools.
3. **Give a confidence** between 0 and 1 in the *conclusion*, not in the hypothesis. A refuted claim held
   at 0.9 is understood. Every conclusion points at the files that justify it as `<file>#<where>`, and the
   file must exist. A node with no pointer is capped at 0.5.
4. **Go deeper.** A concluded node may get children, which are more specific hypotheses. A node still open
   cannot have any.
5. Run `python workflow/analysis/scripts/hypotheses.py decide --file <hypotheses.json>`. Exit 1 means stop.

6. **Conclude the tree.** When no node is open, write one conclusion with `hypotheses.py
   synthesize`. It answers the questions the analysis started from, one `--answer
   "question::answer"` each. It must name every node exactly once, as something the answer
   `--rests-on` or as `--unresolved`, and every `inconclusive` node or node below 0.8 must be
   unresolved. It must also give every observation in `observations.json` exactly one `--verdict
   "<id>::<verdict>"` (`explained`, `unexplained`, `expectation_met` or `expectation_unmet`), so
   an observation nobody got around to investigating is still accounted for, not silently
   dropped. Its confidence is capped at the weakest node it rests on. Only the caller's model
   writes it, because it needs the whole tree and every diagnosis in view.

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

| The signal you want to measure is | Use | Write the file in |
|---|---|---|
| Already in a stream, or derivable from the reconstruction | A reader | `workflow/analysis/experiments/readers/` |
| Not in any stream, and visible at a simulator event | A probe | `workflow/analysis/experiments/probes/` |
| A different view of numbers you already have | A figure | `workflow/analysis/experiments/figures/` |

**Look before you write.** `srl/diagnosis/readers/README.md` and `srl/diagnosis/probes/README.md` list the
readers and probes the repository already has, with the streams each needs and the question each answers. If
one fits, use it by name instead of writing another. The agentic and session scheduler readers there are not
default, so pass them as `readers=[...]`. To replay a row with probes and run only the readers you name, or to
run readers on a trace that has already passed the gate, use `scripts/observe.py`. `observe.py run` prints the
trace directory it wrote. `observe.py read` finds the trace only in the scratch directory of its own code root, so
run it in the same dev workspace, or on the same commit (`workspace.py run --commit <sha>`), as the `run` that wrote
the trace. In any other workspace it exits 2 and creates nothing, even though the gate record in `outputs/` is
shared.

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
| `scripts/` | Deterministic work: preflight, select, replay, diagnose, observe, prepare, observations, hypotheses, zoom |
| `srl/diagnosis/readers/README.md`, `srl/diagnosis/probes/README.md` | The readers and probes that already exist, and what each answers |
| `observer/AGENT.md` | The observer subagent's system prompt, dispatched via `.claude/agents/observer.md` |
