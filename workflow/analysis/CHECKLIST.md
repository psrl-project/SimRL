# Analysis checklist

Tick in order. A box that cannot be ticked is a stop condition, not a note.

## Setup

- [ ] `SIMRL_WORKSPACE` exported and `scripts/preflight.py` exits 0
- [ ] `env/simrl.sh` sourced
- [ ] The input `summary.json` exists and every row carries `row_id` and `replay`
- [ ] Row selection recorded, with one reason per row, at most 6 rows
- [ ] Traces go to a local disk, not the shared filesystem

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
- [ ] The report carries `hypotheses.py render` and says what a `cap` left open
- [ ] Every plugin is a scratch file under `experiments/{readers,probes,figures}/`, none is in `srl/`,
      and `tier_check.py check` has an empty `blocking`
- [ ] A plugin that proved itself is named in the report, with the rows it ran on
