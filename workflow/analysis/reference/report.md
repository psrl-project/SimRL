# Diagnosis report

The shape of a report, in the order a person reads it. Write it to
`workflow/analysis/reports/<YYYY-MM-DD>-<topic>.md` and return its opening paragraph and sections 2
to 4 as your handback.

## How to write this

The reader decides what to do next from this file. They have not read the evidence files, the round
files, or the tree, and they will stop reading after section 6 if those sections do not pay.

1. The opening paragraph answers the question. No symbols, no file paths, no log field names, and at
   most one number, said as a share ("about a third of the wall clock"). If it cannot be read aloud
   to someone who has not seen the run, it is not done.
2. Section 2 is a chain of causes, not a list of findings. Each step names its actor (the trainer,
   the rollout fleet, the buffer, the router) and the one fact that shows it. A step with no actor
   is not a step.
3. Section 3 says what else was considered and what killed it. A reader who cannot see why the
   obvious answer is wrong will not believe the right one.
4. Section 4 is the only place the reader learns what to do with the answer.
5. Every symbol and coined term is defined in section 5, in the order it first appeared, and used
   nowhere before it. Prefer the plain words through sections 0 to 4; keep the symbol for the
   evidence sections where the plain words get long.
6. One claim per paragraph, the claim in the first sentence.
7. At most two numbers per sentence. Three or more belong in a table, with units in the header and
   the comparison that makes each one meaningful.
8. Tag every mechanism statement `measured`, `inferred` or `not tested`, and make an inference name
   the measured facts it follows from.
9. A raw `hypotheses.py render`, an `observations.json` list or a round file pasted outside section
   13 is not a report. Translate it: the reader wants the conclusion, not the tree.

---

# <one line: the run, and the question>

<The opening paragraph. The answer, in the words a person would use, ending with what it changes.>

## 1. What was diagnosed

Experiment, `summary.json` path, rows selected and why. Workload in one line: model, fleet shape,
the number of groups and trajectories in flight, what one training step consumes. The question, in
the words the person asked it. For a comparison: which facet built each side, and the reference's
form or the written expectation verbatim.

| Row | span, s | why this row |
|---|---|---|

## 2. The chain

Numbered. Each step one or two sentences: the actor, what it does, and the fact that shows it. The
last step must be the thing the question asked about.

1. <actor> ... <fact: file#where>.
2. ...

## 3. What was considered and rejected

Every candidate the analysis took seriously, including the one that looked most likely at the start.
Give each its prediction and what disproved it, so the reader can see the search, not only its end.

| Candidate | what it predicted | what killed it | measured? |
|---|---|---|---|

## 4. What follows

Three short paragraphs, no tables:

- What this rules out.
- The one experiment that would test what is left, named concretely (`validate` for a speedup,
  `analysis` for a mechanism), and what result would falsify it.
- What it does not change: the parts of the decision this diagnosis has nothing to say about.

## 5. Terms used above

In the order they first appeared. A term with no plain-word equivalent is still defined here, and a
symbol that appears in sections 1 to 4 without an entry here is a defect.

| Term or symbol | means | first used at |
|---|---|---|

## 6. Measured, inferred, not tested

Three lists, one line each. This is where a reader calibrates how much of the answer to trust.

## 7. Fidelity and session

Git head. The fingerprint of the code of each row or bundle. Preflight result. Re-run wall time per
row. The gated-field comparison for every row reported here; a row that failed is in section 12.

## 8. Where the span went

Per row: total span, train compute, total idle, idle as a share of the span. Then the idle breakdown
by the binding request's phases, as shares summing to 1, with the unexplained residual named.

## 9. Bounds

Per row and per bound: span, headroom, the assumptions verbatim, and whether the headroom is large
enough for a mechanism to be worth building.

## 10. Fleet state

Per row: the idle-window table (busy fraction per instance, mean queue depth, reserve-at-limit), and
the instance-imbalance table.

## 11. Paired diff

For each point with both arms, the component-by-component change from control to treatment. This is
the section that explains a win or a loss.

## 12. Stops, failures and not established

Re-runs that failed fidelity, checks that failed, timeouts with exact elapsed time. The kind the tree
stopped on (`converged`, `cap` or `invalid`) and what a `cap` left open. What this diagnosis does not
show: unresolved questions, single seed, single workload, the assumptions of each bound.

## 13. Appendix: zooms, the tree, evidence pointers

One row per zoom: the test it ran, the bundle, the span, the probes and readers, `from_breakpoint`,
the fidelity result, the manifest's line counts. Then `python workflow/analysis/scripts/hypotheses.py
render --file <hypotheses.json>`, then the observations with their verdicts, then the pointer list.
This is the only place a raw machine view belongs.
