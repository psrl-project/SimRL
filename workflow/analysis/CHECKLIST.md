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

- [ ] Each round's `replay.spec` is byte-identical to round 0's
- [ ] Each round passed `fidelity` with its probes attached, or the probe was dropped and said so
- [ ] Each round appended to `deepen.json`, and `deepen.py decide` was run before the next
- [ ] A stop on `progress` was made by the caller's model, not a delegated one
- [ ] Every file added is under a create glob, and `tier_check.py check` has an empty `blocking`
