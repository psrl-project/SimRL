# Diagnosis report

## 1. What was diagnosed

Experiment, `summary.json` path, rows selected and why. Workload shape in one line. For a
comparison: which facet built each side (`--row`/`--script`/`--output [--bundle-source]`), and the
reference's form, or the written expectation verbatim.

## 2. Session

Git head. The fingerprint of the code (`code.fingerprint` of each re-run row or bundle). Preflight result. Re-run wall time per row.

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

Re-runs that failed fidelity, checks that failed, timeouts with exact elapsed time. The kind the
hypothesis tree stopped on (`converged`, `cap` or `invalid`), and for a `cap` the hypotheses and questions it left open or
below 0.8. Empty is a valid answer.

## 9. Question tree and conclusion

First, the observations: paste `observations.json`'s list and, for each, the verdict `synthesize` gave
it. Then the mechanisms: the side-by-side tables from `mechanisms.md` the confirmed hypotheses rest on.
Then paste `python workflow/analysis/scripts/hypotheses.py render --file <hypotheses.json>`, which ends
with the conclusion. Then, per root question, the Answers section from the final round file: the
measured effect, the share each confirmed mechanism accounts for with its evidence pointer, the
residual, and the `validate` experiment that would falsify each mechanism. Refuted hypotheses stay, with
what refuted them, and so do their errata. No speedup claims.

### Zooms

One row per zoom: the test it ran (`H<n>/T<m>`), the bundle, the span (`--window` or `t0`/`t1`), the
level, the probes and readers, `from_breakpoint` (or that it rebuilt the prefix from the manifest),
`scratch_load_error`, the fidelity result, and the zoom manifest's total line count. Empty when no
test needed a zoom.

## 10. Not established

What this diagnosis does not show. The hypotheses and questions the conclusion lists as unresolved. Single seed, single workload,
assumptions of each bound.
