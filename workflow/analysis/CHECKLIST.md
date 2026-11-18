# Analysis checklist

Tick in order. A box that cannot be ticked is a stop condition, not a note.

## Setup

- [ ] `SIMRL_ENV_HOME` exported and `scripts/preflight.py`, run under `workspace.py run`, exits 0
- [ ] `env/simrl.sh` sourced
- [ ] The input `summary.json` exists and every row carries `row_id`, `replay` and `code`
- [ ] Row selection recorded, with one reason per row, at most 6 rows
- [ ] Traces go to `/tmp/simrl_analysis/<workspace>/`, a local disk, not the shared filesystem

## Preparing and observing (every run, including a single sweep row)

- [ ] `prepare.py` produced `session.json`, and every bundle it names has `brief.json` and
      `plots/instance_load.png`
- [ ] The observer ran at Sonnet or above, never at a delegated model
- [ ] `observations.py check` printed nothing against every bundle `session.json` names
- [ ] At most 10 observations, every id unique, no statement contains a causal word
- [ ] A `source: figure` observation has no pointers yet and is not cited by any hypothesis root

## Zooming (when an observation names windows a hypothesis needs a probe or finer telemetry for)

- [ ] `session.json`'s `bundle_replayable` (or `ref_bundle_replayable`) for the bundle is `true`
      before `zoom.py` is run against it, otherwise readers ran on the coarse bundle instead
- [ ] `zoom.py` was given the observation's window index and the probe(s) the hypothesis needs
- [ ] one zoom bundle covers one window of interest, not several windows at once, and the same
      window was not re-zoomed again and again without a reason
- [ ] aware that `zoom.py` caches a breakpoint of the rebuilt prefix under `breakpoints/` inside
      the PARENT bundle's own directory, not under `outputs/analysis/`
- [ ] the zoom's fidelity is `ok`
- [ ] the hypothesis cites the zoom bundle's brief and probe records, not the coarse bundle's
- [ ] the zoom is recorded in `reference/report.md`: window, probes, `from_breakpoint`, fidelity

## Per row

- [ ] Replay completed without livelock
- [ ] Fidelity: every gated field matches the row, floats to 1e-9 relative and counts exactly
- [ ] Every cross-source check passed
- [ ] `diagnosis.json` and all four figures written under `outputs/analysis/`

## Reporting

- [ ] Every bound carries its assumptions
- [ ] Idle breakdown shares sum to within 1% of 1.0, or the residual is named
- [ ] Hypotheses ranked by share of total idle time
- [ ] Each hypothesis names the `validate` experiment that would falsify it
- [ ] No speedup claimed anywhere
- [ ] Unexplained waits reported with their count and total seconds

## Deepening

- [ ] Every root hypothesis cites an `--observation <id>` from `observations.json` that exists and
      is not `source: figure`. A child cites none of its own
- [ ] Every node was added with its claim, prediction and `refutes_if` before its evidence was read
- [ ] The readers and probes under `srl/diagnosis/` were checked (their READMEs) before writing a new one
- [ ] Each replay's `replay.spec` is byte-identical to the first one's
- [ ] Each replay passed `fidelity` with its probes attached, or the node was concluded `--fidelity-failed`
- [ ] Every conclusion points at files under `outputs/analysis/` that exist, and no confidence above 0.5 rests on
      no pointer
- [ ] A node that is only half proven was split in two, or its correction was appended with `erratum`
- [ ] `hypotheses.py decide` was run after each conclusion
- [ ] A `converged` stop was declared by the caller's model, not a delegated one
- [ ] The conclusion (`synthesize`) was written by the caller's model after no node was open, names every node
      once, and `decide` reports it `current`
- [ ] `synthesize`'s `--verdict` flags name every observation in `observations.json` exactly once
- [ ] A node whose evidence comes from a bundle with `bundle_replayable: false` used reader tools
      only, and `conclude` was called with `--not-replayable`
- [ ] The report carries `hypotheses.py render` and says what a `cap` left open
- [ ] Every plugin is a scratch file under `experiments/{readers,probes,figures}/`, none is in `srl/`,
      and `tier_check.py check` has an empty `blocking`
- [ ] A plugin that proved itself is named in the report, with the rows it ran on
