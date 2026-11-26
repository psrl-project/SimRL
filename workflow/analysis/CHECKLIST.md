# Analysis checklist

Tick in order. A box that cannot be ticked is a stop condition, not a note.

## Setup

- [ ] `SIMRL_ENV_HOME` exported and `scripts/preflight.py`, run under `workspace run`, exits 0
- [ ] `env/simrl.sh` sourced
- [ ] The input `summary.json` exists and every row carries `row_id`, `rerun` and `code`
- [ ] Row selection recorded, with one reason per row, at most 6 rows
- [ ] Traces go to `/tmp/simrl_analysis/<workspace>/`, a local disk, not the shared filesystem
- [ ] `session.json` carries a `question`, and it is the question the user actually asked
- [ ] Each side's `workspace` and `fingerprint` are recorded, and each named workspace was confirmed
      with the user before the run

## Preparing and observing (every run, including a single sweep row)

- [ ] `prepare.py` produced `session.json`, and every bundle it names has `brief.json` and
      `plots/instance_load.png`
- [ ] The observer ran at Sonnet or above, never at a delegated model
- [ ] `observations.py check` printed nothing against every bundle `session.json` names
- [ ] At most 10 observations, every id unique, no statement contains a causal word
- [ ] A `source: figure` observation has no pointers yet and is not cited by any root question
- [ ] At least two observations are marked `unasked: true`

## Zooming (each one runs a test the hypothesis agent designed)

- [ ] `session.json` reports the bundle `bundle_zoomable: true` before `zoom.py` runs against it
- [ ] The zoom used the span, level, probes and readers the test named
- [ ] The zoom's fidelity is `ok`, or the evidence file says exactly how it failed
- [ ] `diagnosis.json`'s `readers_failed`, when non-empty, is reported as it is and no tolerance was widened
- [ ] `scratch_load_error` is `None`, or named and reported if not
- [ ] The evidence file records the command, `from_breakpoint` and the zoom's `streams` line counts
- [ ] A zoom ran in the workspace its own side recorded, and its fingerprint matched the output's

## Standalone experiments (each one runs a `tool: new experiment` test)

- [ ] The test's evidence states why zoom, probe and reader on the existing bundle(s) could not
      answer it
- [ ] The script ran under `timeout 600`, and the evidence file records the exit code
- [ ] An exit code of 124 is reported as a kill in the evidence file, with the last progress-log line
      reached, and either used as partial evidence or followed by a faster redesign -- never a silent
      unchanged rerun
- [ ] `<out_dir>/progress.log` exists and has more than one line before the run's end
- [ ] No number from a standalone script is reported anywhere as a validated speedup

## Per row

- [ ] The re-run completed without livelock
- [ ] Fidelity: every gated field matches the row, floats to 1e-9 relative and counts exactly
- [ ] Every cross-source check passed
- [ ] `diagnosis.json` and all four figures written under `outputs/analysis/`

## Excavation and the tree

- [ ] `dossier.md` exists and `dossier.py check --file <dir>/dossier.md` is clean
- [ ] every `observations.json` entry is explained by an `F` row or carried into a `U` row
- [ ] every candidate the user named is an `F` row or a `U` row, none left unexamined
- [ ] the dossier apportions the magnitude in numbers, with the residual named
- [ ] no tree was built when the dossier had no residual
- [ ] every question cites a `U` row, names at least one and at most 5 facts, and carries a `--tried`
      or `--absent` whose pointer resolves to a file that exists
- [ ] every question's `--needs` equals its residual's `Would need`, is `probe`, `experiment` or
      `full`, and a `full` one names the event no probe can hook
- [ ] every hypothesis reconciles with exactly the facts its question named, and no two siblings
      predict the same thing, a negation in different words included (the tool catches only a repeat
      after case and whitespace)

## Reporting

- [ ] The report is at `workflow/analysis/reports/<YYYY-MM-DD>-<topic>.md`, and the handback is its
      opening paragraph plus sections 2 to 4
- [ ] The opening paragraph has no symbol, path or log field name, and at most one number, said as a
      share
- [ ] Every symbol or coined term in sections 2 to 4 has a row in the glossary, and first appears
      after that row
- [ ] Section 2 is a chain in causal order, each step naming its actor and the fact that shows it
- [ ] Every candidate the analysis considered is in section 3 with what killed it, including the one
      that looked most likely at the start
- [ ] No sentence carries three or more numbers; three or more are in a table with units
- [ ] Every mechanism statement is tagged measured, inferred or not tested, and every inference names
      the measured facts it follows from
- [ ] No raw `hypotheses.py render`, observations list or round file appears outside the appendix
- [ ] Every bound carries its assumptions
- [ ] Idle breakdown shares sum to within 1% of 1.0, or the residual is named
- [ ] Answers ranked by the share of the measured effect they account for
- [ ] Each answer names the `validate` experiment that would falsify each mechanism it rests on
- [ ] No speedup claimed anywhere
- [ ] Unexplained waits reported with their count and total seconds

## Deepening

- [ ] Every round was a `hypothesis` subagent dispatch at Sonnet or above
- [ ] `mechanisms.md` has a row for every mechanism a hypothesis cites, with file:line, and a
      side-by-side table for every pair of overlapping mechanisms
- [ ] Every root question cites an observation that exists and is not `source: figure`
- [ ] Every question had at least two hypotheses before any was concluded, none the bare negation of
      another (the deflationary checks are `F` rows from excavation)
- [ ] Every test was run as written, and has `evidence/<H>/<T>.md` or a dropped reason
- [ ] Independent tests that need different scratch files were dispatched in parallel, not queued one
      at a time, unless one depends on another's output
- [ ] A `tool: new experiment` test names the frozen config field no zoom, probe or `full` run can
      change, and a probe on a breakpoint-narrowed span at `standard` was considered before `level: full`
- [ ] A closed question or an accepted-unresolved hypothesis carries a real, specific reason, and
      was done by the hypothesis agent, not a delegated run
- [ ] `observations.py check-evidence` printed nothing
- [ ] The readers and probes under `srl/diagnosis/` and under `workflow/analysis/experiments/` itself
      were checked before a new one was written; each new one's evidence file records how long it took
      to get running and what it was blocked on
- [ ] A test naming `level: full` states, in the round file, why no narrower span and no
      `standard`-level reader would answer the question; a whole-run zoom at `full` states this with
      particular care, since it is the most expensive thing this agent can ask for
- [ ] Each re-run or zoom with a probe attached passed its fidelity compare, or the hypothesis is `invalid`
- [ ] Every conclusion points at files that exist, and no confidence above 0.5 rests on no pointer
- [ ] A `converged` stop was declared by the hypothesis agent
- [ ] The conclusion answers every root question by id and accounts for the measured effect's size
- [ ] `synthesize`'s verdicts name every observation once
- [ ] The report carries `hypotheses.py render` and says what a `cap` left open
- [ ] Every plugin is a scratch file under `experiments/{readers,probes,figures}/`, none is in `srl/`,
      and `tier_check.py check` has an empty `blocking`
- [ ] A plugin that proved itself is named in the report, with the rows it ran on
