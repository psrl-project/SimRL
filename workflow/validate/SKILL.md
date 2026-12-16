---
name: validate
description: Use when deciding whether a scheduling or system change in this simulator actually improves end-to-end performance, or when asked to validate a knob, a policy, a routing change, or a new scheduler against a baseline.
---

# Validate performance

Decide, from real simulator runs, whether a change improves end-to-end performance. The hard part
is not running a simulation. It is refusing to report a speedup that came from a different workload,
a stale baseline, a different consumed set, or a run that quietly stopped early.

## Non-negotiable foundations

These are the only fixed rules. Everything else, including how you slice the experiment, is yours.

1. **Real simulator runs.** Every performance number comes from a completed run of
   `examples/simulate/simulate.sh` (or the in-process harness that drives the same `Simulator`).
   Never substitute an analytic estimate, a microbenchmark, a single-instance timing, or a partial
   re-run.
2. **Baselines are re-run, not remembered.** Every comparison arm is produced in the same session
   with the same workload, the same model, the same TP, and the same code, either one workspace for
   every arm or two declared workspaces each at its latest state. A number from an old results file
   is a hint, not a baseline.
3. **Same consumed work.** A speedup counts only if the arm consumed the same work as the
   baseline. Check `consumed_groups == batch_size * n_versions` and
   `tokens_per_group` within 1% of the baseline. If either fails, the run ended early or trained
   on different samples, and its span is meaningless as a speedup.
4. **Byte-identical means not wired.** If the treatment arm is exactly identical to the control,
   the switch did not take effect. That is a wiring bug, not "no effect".
5. **Report what survived.** State the gates each result passed. Drop the ones that failed rather
   than explaining them away.

Analysis is free. Write whatever script, table, or plot answers the question, as long as it reads
real simulator output.

**You never change code.** Your only product is an experiment script under `experiments/` and a
report. If a run needs a change to `srl/`, that is a finding to report, not an edit to make.
`workflow/_shared/PERMISSIONS.md` is the full list, and `tier_check.py` checks it.

**Log nothing in a sweep, and let the re-run write everything.** A sweep needs `collect.measure`'s
numbers and nothing else, so run it with `telemetry_level="off"` and no store. That is also the fastest
way to run. The rollout engine then commits runs of consecutive iterations itself instead of handing
each one to the simulator loop, which gives the same committed state and the same rows. The re-run
writes full telemetry with `JsonlStore` and `telemetry_level="full"`, and `fidelity` against the
original row is the check that the two runs agree. `measure` records how each run logged under
`logging`, which is the first thing to read if a re-run does not match.

For a long sweep, delegate to the `validate` subagent so run logs stay out of the
caller's context.

**Parallelize a grid of independent points.** A sweep over independent `(spec) -> build -> run`
points (no point's result depends on another's) gains nothing from a plain `for` loop on a
real-engine workload: a 12-point sweep once ran ~2 hours on one core of a 384-core host. Use
`scripts/parallel.run_grid(fn, specs, on_result=...)` instead of writing your own loop, and pass an
explicit `max_workers` for any grid you care about the wall clock of: the default is deliberately
conservative (capped at 8, further cut by the current load average), not `os.cpu_count()` -- see the
module docstring for why (redundant per-worker cost-model loads, a shared host, and the
`ProcessPoolExecutor` import race `workflow/_shared/lessons.md` already records). Read the run log's
per-point timings before choosing the count: cost scales with the work a point consumes
(`batch_size * group_size * turns`), so on this deployment a `batch_size=64` point takes ~10x a
`batch_size=16` one and dominates the total. Keep writing the partial summary from `on_result`, the
same way a serial loop writes it after every point.

**Opt a point into full telemetry only when its deliverable needs it.** The sweep default above stays
`"off"`. Turn `telemetry_level="full"` on per point for exactly two things: the re-run fidelity
check, and a point whose deliverable is a figure or a reader-backed diagnosis. It is also a
wall-clock cost -- on an agentic run it dominates the per-point time -- so a 12-point grid that only
needs spans must not pay it. Never put a full-telemetry arm and an off arm in one comparison table:
the logging level changes the simulated trajectory itself (`workflow/_shared/lessons.md`), so their
spans are not comparable. When a figure-producing sweep wants to shed the per-step stream instead,
`reference/telemetry-exclude.md` says which streams each deliverable reads and how to pass
`exclude`; `rollout_step` is the largest stream and is safe to drop for an instance-load figure.

**Model split, to control cost.** Writing the experiment script (step 2) and reading the gated
result to write the report (step 7) are the steps that need judgment: which arms, which workload
shape, which failure is a real gate miss versus an unwired flag, what the report's "Not
established" section should say. Do those at the caller's own model (Sonnet or above). The
mechanical middle (run every arm in its workspace, smoke it, run the sweep, check `gates.py`, write `results.json` and plots, steps
3-6) is comparatively rote once the script exists, and is the part worth delegating to
the `validate` subagent with an explicit `model: "haiku"` override on that `Agent` call. Do not
delegate script-authoring or report-writing to a Haiku-backed call: that is where a wrong workload
shape, a silently-dropped failing point, or an overclaimed "Not established" section would slip
through uncaught.

## Workflow

0. **Preflight.** Run `python workflow/_shared/scripts/workspace run root -- python workflow/validate/scripts/preflight.py`
   as a one-off command, with `run <name>` in place of `run root` in a dev workspace. It needs `SIMRL_ENV_HOME` and
   prints where `srl` was imported from, the binary hashes, the git head, and uncommitted `srl/` files. Those are the
   files of the tree it runs in: the main checkout under `run root`, the dev workspace under `run <name>`. It blocks
   when `srl` was imported from outside the tree the script belongs to, and it does not check that the process was
   started by `run`. A non-zero exit means stop. Quote its warnings in the report. `tier_check.py snapshot` and
   `check` stay bare, because they must see the real working tree.
1. **Stack the change.** Put the mechanism behind a flag with a default that reproduces the
   baseline exactly.
2. **Write the experiment.** Create `experiments/<name>.py` from `experiments/smoke.py`. Declare
   the controls, the treatments, the workload points, and the gates. A matrix is a script, not a
   fixed table in the framework.
3. **Run every arm in one workspace, or each side in its own.** Only now do the change and the driver exist. Run the
   smoke, the sweep and every arm as `python workflow/_shared/scripts/workspace run <workspace> -- <command>`. The arms
   of one workspace report one fingerprint: the fingerprint is taken per run, so two arms with no edit between them
   already share it, and gate G5 checks exactly that. An edit to `srl/` or to any other file that is not under
   `docs/`, `notes/` or `tests/` and is not a `*.md` file gives the later arms another fingerprint, and G5 then fails
   after the compute is spent, so finish the change first and start the arms from one `run` when you can: exit 70 then
   names an edit made while it ran. To compare two workspaces each at its latest state, run each side's arms in its
   own workspace with `--arms <arm,...> --rows-out <file>`, then gate them together with `scripts/gates.py combine`,
   declaring every arm's workspace with `--workspace <arm>=<workspace>`. Both workspaces must hold the same copy of the
   experiment script, which gate `same_driver` checks. The script is gitignored and not in the fingerprint, so after
   editing it, run every arm again. `run root` runs in the main checkout where it stands, which other sessions may
   edit, so use it for a single one-off command, or as one side of a comparison when its current state is the point.
   A workspace made before this version of `gates.py`, `rerunspec.py` and the driver lacks `--arms` and
   `script_sha256`, so bring a workspace used as a side up to date first, with `git merge` of the main branch run
   inside that workspace.
4. **Smoke it.** Run one point first, in a workspace of step 3. Confirm the control arm reproduces the baseline
   and the treatment arm differs. Read `reference/gates.md` before trusting anything.
5. **Run the sweep.** One process per point, results under `outputs/simulate/<experiment>/`. Start it with
   `workspace run <workspace> -- python workflow/validate/experiments/<name>.py`, and pass
   `identity.launched_identity()` to `rerunspec.attach` so every row names the code it ran on.
6. **Gate it.** An experiment that ran every arm in one process gates itself through `gates.judge`, as `smoke.py`
   does. A comparison split across workspaces is gated by `scripts/gates.py combine`. Fix or drop failing points.
7. **Report.** Fill `reference/report.md`. Lead with the gated table. State the geometric mean
   across points, the concurrency the treatment chose for itself, and every gate that failed.

## Red flags

Stop and re-check when you catch yourself:

- Quoting a speedup whose `consumed_groups` or `tokens_per_group` you did not check.
- Comparing against a baseline from another session or another workload, or from other code that was not re-run in
  this session as a declared side of the comparison.
- Using `root` as a side without saying in the report whether it held uncommitted `srl/` files.
- Explaining a failing gate instead of dropping the point.
- Treating a treatment arm that matches the control exactly as evidence of "no effect".
- Using a microbenchmark, an analytic model, or a single instance to argue an end-to-end result.
- Tuning a knob on the points you report generalization over.
- Reporting a speedup from the grid the knob was tuned on without also running points that
  played no part in choosing it.
- Reading a pre-existing results file as the baseline because re-running it takes time.

## Failure modes seen in practice

An agent given only "does this knob improve performance" produced a correct tuning-grid number
and still had to be caught on four things. Each is a rule above for this reason.

| What it did | What the rule is |
|---|---|
| Reported +4.6% on the six points the knob had been tuned on as the headline | Headline is the untuned points. Tuned points are an upper bound. |
| Kept a point that lost 8% out of the summary sentence's numbers | Dropped points go in the failure list, all of them, with the value. |
| Accepted a 1.7% `tokens_per_group` drift on two arms as a minor caveat | Above 1% the span is not a speedup. Drop the point. |
| Ran one deterministic workload per point with no seed variation | State that the comparison is deterministic and that no seed variance was measured. |

## Reference

| File | Contents |
|---|---|
| `AGENT.md` | System prompt of the subagent: inputs, output, stop conditions, memory |
| `memory/lessons.md` | Lessons kept across runs, read at start, appended at end |
| `CHECKLIST.md` | Ordered execution checklist, tick each item |
| `reference/simulate.md` | Exact `simulate.sh` invocation, env vars, output layout |
| `reference/gates.md` | Gate definitions, thresholds, and why each exists |
| `reference/report.md` | Report template and the fields every report must carry |
| `scripts/preflight.py` | Session check: environment home, env script, binary hashes, dirty tree, and that `srl` was imported from the tree the script belongs to |
| `scripts/parallel.py` | Run an independent-point grid across worker processes |
| `workflow/_shared/scripts/workspace/identity.py` | Fingerprint a working tree and record which `srl` a process imported |
| `workflow/_shared/scripts/workspace` | Run a command in a workspace or the main checkout and check that its code held still, and make, list and check dev workspaces |
| `reference/reading-results.md` | Result fields, telemetry layout, reusable analysis entry points |
| `reference/telemetry-exclude.md` | Which streams each deliverable reads, and when a sweep may drop `rollout_step` |
| `experiments/smoke.py` | Smallest experiment that exercises both arms and every gate |
