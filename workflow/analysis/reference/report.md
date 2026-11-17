# Diagnosis report

## 1. What was diagnosed

Experiment, `summary.json` path, rows selected and why. Workload shape in one line. For a
comparison: which entry point built each bundle (`--row`/`--script`/`--bundle`), and the
reference's form, or the written expectation verbatim.

## 2. Session

Git head. The pinned commit (`code.commit` of each replayed row or bundle). Preflight result. Replay wall time per row.

## 3. Fidelity

Per row, the gated-field comparison. Every row reported here passed. A row that failed is in
section 7 instead, never here.

## 4. Where the span went

Per row: total span, train compute, total idle, and idle as a share of span. Then the idle
breakdown by the binding request's phases, as shares summing to 1.

## 5. Bounds

Per row and per bound: span, headroom, and the assumptions verbatim. State plainly whether the
headroom is large enough for a mechanism to be worth building.

## 6. Fleet state

Per row: the idle windows table (busy fraction per instance, mean queue depth, reserve-at-limit),
and the instance imbalance table.

## 7. Paired diff

For each point with both arms, the component-by-component change from control to treatment. This is
the section that explains a win or a loss.

## 8. Stops and failures

Replays that failed fidelity, checks that failed, timeouts with exact elapsed time. The kind the
hypothesis tree stopped on (`converged`, `cap` or `invalid`), and for a `cap` the nodes it left open or
below 0.8. Empty is a valid answer.

## 9. Hypothesis tree and conclusion

First, the observations: paste `observations.json`'s list (at most 10 lines) and, for each, the
verdict `synthesize` gave it. Then paste `python
workflow/analysis/scripts/hypotheses.py render --file <hypotheses.json>`, which ends with the
conclusion. Then for each confirmed node: its share of total idle time, the evidence pointers, and the
`validate` experiment that would falsify it. Refuted nodes stay, with what refuted them, and so do their errata.
The conclusion answers each question the analysis started from. Put the nodes it lists as unresolved in section 10.
No speedup claims.

### Zooms

One row per zoom run against an observation's window: the bundle, the window index, the probes
attached, `from_breakpoint` (or that it rebuilt the prefix from the manifest), and the fidelity
result. Empty when no window needed a closer look. `from_breakpoint`, when not null, points into
`breakpoints/` inside the PARENT bundle's own directory, not under `outputs/analysis/`, where
`zoom.py` caches a breakpoint of each rebuilt prefix for a later zoom to start from.

## 10. Not established

What this diagnosis does not show. The nodes the conclusion lists as unresolved. Single seed, single workload,
assumptions of each bound.
