---
name: analysis
description: Diagnose where span goes in one simulator run, or how two runs (a simulation against a reference, or a treatment against a control) differ. Re-runs a selected validate row, or prepares any row, script or bundle, with full telemetry, and attributes idle time to the requests that bound each training step.
---

# Analysis

## Non-negotiable

1. **Diagnose, never claim a speedup.** A speedup is the `validate` unit's output. This unit
   explains a run. If a diagnosis suggests a mechanism, say what experiment would test it and
   stop there.
2. **Every number comes from a re-run of a real row that passed the fidelity gate.** If the re-run
   disagrees with the row on any gated field, stop and report the mismatch. Do not diagnose a run
   that is not the one the row measured. A real-run bundle (`manifest.json`'s `source` is `verl` or
   `psrl`) is never re-run. Its numbers come straight from its own streams, and there is nothing
   to gate them against.
3. **Every cross-source check must pass.** The reconstruction is checked against streams it did not
   read. A failure means the reconstruction or the telemetry is wrong. Fix the simulator's missing
   sync point, do not widen the tolerance.
4. **A bound is reported with its assumptions.** `span_solo_all` ignores fleet capacity entirely.
   Large headroom is necessary for a mechanism to win, never sufficient.
5. **Rank answers by the share of the effect they account for.** Every answer to a root question
   names the measurement behind it, the share of the measured effect it explains, the residual, and
   the `validate` experiment that would falsify it. The hypothesis tree (below) is where they come from.

**Who runs what.** The main session loads this skill and is the dispatcher. It dispatches the
`observer` and the `hypothesis` subagents in their own contexts, and is responsible for `prepare.py`,
for every test each round designs, and for the evidence files; it may hand the mechanical ones to the
`analysis-runner` subagent (below), and where it does, the runner executes them and writes the
evidence. A subagent cannot dispatch a subagent, so a session that hands this whole unit to one agent
gets the observer and the hypothesis agent role-played in a single context, which is how a tree of
thin nodes gets built.

Excavating, asking questions, proposing hypotheses, judging them and writing the conclusion belong to
the `hypothesis` subagent (`.claude/agents/hypothesis.md`), dispatched at Sonnet or above and never at
a cheaper model. Observing belongs to the `observer` subagent, under the same rule. The mechanical
steps have a pass or fail answer and the main session may hand them to the `analysis-runner` subagent with an explicit
`model: "haiku"`: preflight, the permission check, `scripts/prepare.py`, `rerun.run` and `fidelity`,
`diagnose.write`, `observe.py`, `zoom.py`, `observations.py check` and `check-evidence`,
`dossier.py check`, and `hypotheses.py decide`. A Haiku run may stop on a `cap` or `invalid` result.
It may not write `dossier.md`, nor add, conclude, correct or synthesize anything in the tree, run
`close-question` or `accept-unresolved`, give a confidence, declare `converged`, or append to any
`lessons.md`.

## Steps

This path is for covering a sweep: no question, only rows to diagnose. When the request asks WHY
something happened, use Observing and Deepening below, which begin with excavation, and write the
report from the dossier and the tree. This path alone produces no dossier and no tree, so it never
answers a "why" question.

1. Export `SIMRL_ENV_HOME`. Run every script of this unit that imports `srl` as
   `python workflow/_shared/scripts/workspace run <workspace> -- python workflow/analysis/scripts/<script>.py ...`,
   where `<workspace>` is the workspace holding the code the rows or bundles under study were recorded on, named by
   the `code.root` they carry, see step 3, or `root` for the main checkout. A new run of your own is run in one
   workspace: once its driver is written, run every command of that comparison there and change `srl/` no more
   after the first one starts. `run root` is for a single one-off command. Start with `preflight.py`. Stop on a
   non-zero exit.
2. Load the `summary.json` you were given. If no row ids were named, run
   `scripts/pick_rows.py`'s `pick` to choose at most 6, and record each row's reason.
3. For each row: `scripts/rerun.py`'s `run` into `/tmp/simrl_analysis/<workspace>/<experiment>/<row>/`, then
   `fidelity` against the row. `<workspace>` is the name of the dev workspace the command ran in, or the directory
   name of the main checkout for `run root`, so two workspaces re-running one row never overwrite each other's
   trace. `identity.scratch_root()` returns `/tmp/simrl_analysis/<workspace>`, and `observe.py` uses it. Any False
   means stop. A re-run also refuses a row whose `code.fingerprint` differs from the fingerprint the process is
   pinned to, and the error names both.

   A row is re-run on the current code of the workspace the command runs in, and an output whose code has changed
   cannot be re-run or zoomed: `rerun` and `zoom` stop with the fingerprint message, and the answer is to produce the
   output again on the code as it stands. This holds for `prepare.py --row` too.
   Scratch probes, readers and figures are read from `workflow/analysis/experiments/` of the code root, the workspace
   the command runs in. A dev workspace holds the drivers and plugins it was given when `new` made it, copied once
   from its parent, and nothing refreshes them, so a plugin written in the main checkout after that is not there:
   write it in the workspace you run in. The scratch plugins and the drivers are gitignored, so they are not part of
   the fingerprint, and writing a plugin does not change the code identity. A diagnosis is therefore not
   reproducible from the fingerprint alone: the plugin files are not in it and their version is not recorded. The
   exact command of an evidence file names the probes and readers it attached, so keep their content beside that
   file too.
4. `scripts/diagnose.py`'s `write` into `outputs/analysis/<experiment>/<row>/`.
5. When a point has both a control and a treatment row, diff their diagnoses: which components of
   idle time moved, and by how much. That diff is what explains a win or a loss.
6. Write the report to `workflow/analysis/reports/<YYYY-MM-DD>-<topic>.md` following
   `reference/report.md`, and return its opening paragraph plus sections 2 to 4. Append mechanism
   lessons to `memory/lessons.md` under its own rules.

## Observing

Every run, comparison or sweep row alike, starts before any hypothesis, with `scripts/prepare.py`:
a single sweep row needs this step too, with no reference, so that its one root question has an
observation to cite.

1. Build the bundle(s) with `python workflow/analysis/scripts/prepare.py`, run directly, never
   wrapped in `workspace run`: it runs unpinned and runs each side itself, in that side's own
   `workspace run` subprocess, which starts `prepare_side.py` by absolute path from the checkout `prepare.py` is run from, so a side
   can be any workspace whatever its code lacks. The subject side needs at least one of four facets, each mirrored
   for the optional reference side with a `--ref-` prefix:

   - `--row <summary.json>#<row_id>` re-runs the row through `rerun.run`, full telemetry, on the current
     code of `--workspace` (`root` by default), which must still hold the fingerprint the row recorded under `code`
   - `--script <path.sh> [--override ...]` runs once, `output_dir` and `telemetry.level=full`
     injected through `EXTRA_OVERRIDES`, in `--workspace <name>` or `root`. A simulate script roots itself to
     the checkout it lies in, so pass the copy of it inside that workspace. A script in another checkout is
     refused before it runs, and a script outside every checkout is accepted
   - `--output <dir> [--bundle-source verl|psrl]` an existing bundle, used as is; a raw verl/psrl
     directory with no `manifest.json` is converted first

   `--output` wins when a side is given more than one facet: the output is the evidence, the
   script is still read (for its config, and as the baseline for a `tool: new experiment` test) but
   never re-run wholesale. The top-level `--question` is required, recorded in `session.json` and
   given to both subagents, and `--expect` is optional and free-standing (literal text, or a path
   to a file) -- neither is grouped with a side.

   Each side runs independently, in its own subprocess, in `--workspace <name>` or `root` by default.
   Nothing compares the two sides' fingerprints, so a subject and its reference may legitimately be
   built from two different codebases. `identity.same_code` still runs, but only within a side,
   checking that side's own row against that side's own fingerprint -- there is no cross-side check. This
   is the asymmetry with `validate`: `analysis` is forbidden from claiming a speedup (non-negotiable
   #1), so explaining a difference across two codebases cannot smuggle in an unguarded performance
   comparison the way a validated speedup would; in `validate` itself, G5 `gate_same_code` still
   refuses a comparison whose rows carry two fingerprints.

   This writes `session.json` naming `question`; each side's bundle directory, script, and
   workspace/fingerprint (`bundle`/`bundle_script`/`bundle_workspace`/`bundle_fingerprint`, mirrored as
   `ref_bundle`/`ref_bundle_script`/`ref_bundle_workspace`/`ref_bundle_fingerprint`, each `None` when
   there is no reference side); whether each bundle is zoomable (`bundle_zoomable`/
   `ref_bundle_zoomable`); `diff.json` when there is a reference side; and `expect`. A bundle's
   `brief.json` and `plots/instance_load.png` are found under its directory by convention.

   **Naming a workspace.** When a side names `--workspace <name>`, get that name by describing the
   workspace to the user in words, matching the description against
   `python workflow/_shared/scripts/workspace ls --json` (every dev workspace, its one-line
   `why`, and its notes), confirming the match back to the user, and only then passing the exact
   `--workspace <name>`. The main checkout is always `root`.
2. Dispatch the `observer` subagent (`.claude/agents/observer.md`) with that `session.json`, at
   Sonnet or above. It writes `observations.json`: at most 10 observations, each backed by
   pointers into a brief or the diff, or marked `source: figure` when only the PNG shows it so
   far.
3. Run `scripts/observations.py check` against it. A non-empty result means the observer's file
   is wrong, not that the run is: send it back to the observer, do not patch its output yourself.

Every root question in the next section cites one of these observations by id. A `source:
figure` observation is not citable until a reader confirms it in the streams and the observation
is rewritten with real pointers.

## Zooming

`scripts/zoom.py` reruns any span of a zoomable bundle alone, with probes, readers and a telemetry
level of the hypothesis agent's choosing. Which spans to zoom, how long and how often is that agent's
call, written in each test it designs. Run each test as written.

1. `python workflow/_shared/scripts/workspace run <workspace> -- python workflow/analysis/scripts/zoom.py
   --bundle <bundle> (--window <i> | --t0 <s> --t1 <s>) [--probe <name> ...] [--reader <name> ...]
   [--level standard|full] --out <dir>`, where `<workspace>` is the workspace the bundle's `manifest.json` names under
   `code.root` (its last path component, or `root` for the main checkout). A zoom runs in the workspace its own side
   recorded and refuses a bundle whose `code.fingerprint` differs from the one the process is pinned to. A zoom resumes from
   the newest breakpoint at or before its start under `breakpoints/` inside the PARENT bundle's own
   directory, and leaves one at its own start, so later zooms nearby are cheap. Nothing that cleans up
   `outputs/analysis/` removes them. A zoom lands exactly at its requested bounds, except in two cases
   that report a later time instead: a target that lands exactly on a training publish, and a target
   an instance's own clock has already passed. The zoom result and its own manifest both carry
   `requested_t0`/`requested_t1` alongside the actual `t0`/`t1`, so you can always tell whether a span
   landed where it asked. A step already running at `t0` is not in the span's rows.
2. The same span may be zoomed in both arms of a pair, at several levels, or again with other probes.
   Each zoom answers a test, and the test says why that span was chosen.
3. A bundle `session.json` reports `bundle_zoomable: false` cannot be zoomed. Its tests run readers
   on its streams only.
4. On a span that starts mid-run, a reader that needs the phase reconstruction may fail its
   cross-source checks. `diagnosis.json` then holds that reader's message in `readers_failed`. Report it
   in the evidence file as it is. Never widen a tolerance to make it pass.
   `readers_failed` is always present, a mapping of reader name to message that is empty when nothing
   failed. Any other reader that raises is recorded under its name, and the readers after it still run,
   so read `readers_ran`, `readers_skipped`, `readers_failed` and `scratch_load_error` together.
   A scratch plugin file that fails to import is recorded in `scratch_load_error`, and every reader
   whose own file imported cleanly still runs. Only a reader whose plugin file itself failed to
   import, or whose own `read` raised, shows up in `readers_failed`.

## Deepening

Deepening is a loop between the `hypothesis` subagent and you. The tree lives in
`outputs/analysis/<experiment>/<row>/hypotheses.json`, driven by `scripts/hypotheses.py`, beside the
hypothesis agent's `mechanisms.md` and `rounds/round_<k>.md` and your `evidence/<H>/<T>.md`.

1. **Excavation.** Dispatch the `hypothesis` subagent with the analysis directory, `session.json`,
   `observations.json`, and the starting point in the user's own words. Before it asks anything it
   reads the available artifacts to the bottom and writes `<dir>/dossier.md`: the facts those
   artifacts settle (`F1..Fn`, each with a pointer and the question it makes unnecessary) and the
   residuals they cannot (`U1..Un`, each with what was already asked of them and the class of new
   observation it would take). Run `python workflow/analysis/scripts/dossier.py check --file
   <dir>/dossier.md`; a non-empty result goes back to that agent, never patched by you. **A dossier
   with no residual is a legitimate ending**: write the report from it and build no tree.
2. **Round 1.** The same agent then asks the root questions that close its own residuals, each
   citing a `U` row, the facts it takes as settled, what the available results already failed to
   settle with a real pointer, and the class of new observation it needs. It proposes competing
   hypotheses that reconcile with those facts and predict different numbers, and returns the tests to
   run as `H<n>/T<m>: <test>` lines.
3. **Run every test as written.** Zoom, attach probes, run readers, and write a scratch reader or
   probe when a test specifies one (table below). A test's default shape is a probe on a
   breakpoint-narrowed span at `level: standard`; `--level full` is the last resort and its test says
   which quantity no `HOOKS` event can see. Before writing a new one, check
   `workflow/analysis/experiments/{readers,probes,figures}/` itself, not only the promoted READMEs --
   it is gitignored but not cleared between analyses, so an earlier session may have already written
   what this test needs. When a new scratch reader or probe is needed, record in its evidence file how
   long it took to get it running and what it was blocked on (a field name that did not match the real
   stream, most often): this work is invisible to `git log` otherwise, and was the largest single cost
   in a prior analysis of this kind. Tests that need different, unrelated readers or probes and do not
   write the same scratch file may be run in parallel; do this by default rather than queuing them one
   at a time.

   A test that specifies `tool: new experiment <name>` is written to
   `workflow/analysis/experiments/standalone/<name>.py` (progress-log convention in that directory's
   README) and run wall-clock capped at 10 minutes:
   `timeout 600 python workflow/analysis/experiments/standalone/<name>.py ...`. Exit code 124 means
   `timeout` killed it. The evidence file records the command, the exit code, and the last flushed
   line of `<out_dir>/progress.log` reached before the kill. On a kill, ask the hypothesis agent
   whether that partial log already answers the test, or whether the script needs a narrower, faster
   redesign and a retry -- never silently rerun a killed script unchanged.

   Write one evidence file per test,
   `evidence/<H>/<T>.md`: the exact command, the output bundle, its fidelity, `from_breakpoint`,
   `scratch_load_error`, its `streams` line counts, and then the numbers the test asked for, each
   with a `<file>#<where>` pointer. Numbers and pointers only, never an explanation. Run `python
   workflow/analysis/scripts/observations.py check-evidence --dir <dir>/evidence` and fix any hit. A
   test that cannot run (a known gap, a failed fidelity compare) gets an evidence file saying exactly
   what failed and how.
4. **Round k.** Dispatch the hypothesis agent again, naming the new evidence files. It concludes what
   has evidence, asks narrower questions, adds tests, and returns the next tests to run.
5. Repeat 3 and 4 until a round returns `converged`, `cap` or `invalid`. The final round writes the
   conclusion with `synthesize` and an Answers section with its magnitude accounting.
6. Write the report to `workflow/analysis/reports/<YYYY-MM-DD>-<topic>.md` from the round files,
   following `reference/report.md`.

The tree holds at most 10 root questions, 10 question levels deep, and 6 hypotheses per question.
Tests, zooms, probes and readers are not limited. A concluded hypothesis is never rewritten, only
corrected with an `erratum`.

| `kind` | Meaning | Who may stop on it |
|---|---|---|
| `invalid` | A hypothesis's re-run or zoom failed its fidelity compare | Anyone |
| `cap` | Nothing can be added and the tree has not converged | Anyone |
| `converged` | Nothing open, no hypothesis below 0.8 or inconclusive unless explicitly accepted as unresolved, every question answered or explicitly closed as unresolved | The hypothesis agent only |

| The signal you want to measure is | Use | Write the file in |
|---|---|---|
| Already in a stream, or derivable from the reconstruction | A reader | `workflow/analysis/experiments/readers/` |
| Not in any stream, and visible at a simulator event | A probe | `workflow/analysis/experiments/probes/` |
| A different view of numbers you already have | A figure | `workflow/analysis/experiments/figures/` |

**Look before you write.** `srl/diagnosis/readers/README.md` and `srl/diagnosis/probes/README.md` list the
readers and probes the repository already has, with the streams each needs and the question each answers. If
one fits, use it by name instead of writing another. The agentic and session scheduler readers there are not
default, so pass them as `readers=[...]`. To re-run a row with probes and run only the readers you name, or to
run readers on a trace that has already passed the gate, use `scripts/observe.py`. `observe.py run` prints the
trace directory it wrote. `observe.py read` finds the trace only in the scratch directory of its own code root, so
run it in the same workspace as the `run` that wrote the trace. In any other workspace it exits 2 and creates nothing, even though the gate record in `outputs/` is
shared.

What you write is scratch, like `validate`'s experiment scripts. You never write into `srl/`. The
scripts load everything in those directories, so there is nothing to register by hand. Whether a
plugin is worth keeping is not your call. If one proved itself, say so in the report and name its
file, and a person decides whether to move it into `srl/diagnosis/`.

`docs/development/diagnosis-extensions.md` has the protocol of each. `workflow/_shared/PERMISSIONS.md`
says what you may and may not touch, and when a plugin is worth promoting. Pass `readers=[...]` to
`diagnose.write` to run yours, `figures=[...]` to draw yours, and `probes=[...]` to `rerun.run` to
attach one.

A probe is only usable if the re-run with it attached still passes `fidelity` against the original
row. If it does not, the probe changed the run: when a re-run or zoom with a probe attached fails its
fidelity compare, you record the failed compare in that test's evidence file, drop the probe and say
so. The hypothesis agent then concludes that hypothesis with `--fidelity-failed`, which marks it
`invalid`.

Cite evidence from `outputs/analysis/`, not from a `/tmp` trace, which the next re-run into the same
directory overwrites.

Every re-run uses the row's own `rerun.spec`. Changing a config field or a workload is a different run,
which is `validate`'s job, and you never claim a speedup.

## Reference

| File | Holds |
|---|---|
| `reference/metrics.md` | Exact definition of every quantity reported |
| `reference/report.md` | The report's shape, and the rules that keep it readable by a person |
| `memory/lessons.md` | Cross-run gotchas, never result numbers |
| `workflow/_shared/lessons.md` | Gotchas every unit shares |
| `workflow/_shared/PERMISSIONS.md` | What this unit may create, edit and never touch |
| `scripts/` | Deterministic work: preflight, pick_rows, rerun, diagnose, observe, prepare, observations, dossier, hypotheses, zoom |
| `scripts/dossier.py` | The register of established facts and residuals, written before any question and checked with `check` |
| `srl/diagnosis/readers/README.md`, `srl/diagnosis/probes/README.md` | The readers and probes that already exist, and what each answers |
| `observer/AGENT.md` | The observer subagent's system prompt, dispatched via `.claude/agents/observer.md` |
| `hypothesis/AGENT.md` | The hypothesis subagent's system prompt, dispatched via `.claude/agents/hypothesis.md` |
