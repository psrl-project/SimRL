# Diagnosis

`srl.diagnosis` reads the JSONL streams a finished run already wrote and reduces them to an
answer about where its time went. It opens a `JsonlStore` read-only and never re-simulates, so
it cannot change the run it describes. {doc}`/pipeline/simulation/outputs` owns what each
stream records, and {doc}`/reference/schemas` owns every field name. Neither is repeated here.

## Five entry points

**`request_phases(store)`** reconstructs one `RequestTimeline` per consumed request. The phases
come from the per-resident `instance_detail/<id>` streams, whose fields {doc}`/reference/schemas`
owns, and the `request` stream supplies the consumed set and each request's totals. Each
timeline splits into `Phase` objects of kind `router_queue`, `engine_wait`, `prefill`,
`reprefill`, `decode` or `weight_load`. It needs a run started with `log_instance_detail=true`
and raises `ValueError` otherwise. The `Check` list it returns beside the timelines tests the
reconstruction against those `request` totals instead of trusting its own arithmetic.

**`steps(store, timelines)`** attributes each training step's idle time to the request that
bound it, the last member of its batch to complete. A `StepWait` carries `wait_cause`, which is
`"completion"` when that attribution holds, `"no_wait"` when the step never waited, and
`"unexplained"` when the idle time has some other cause. The companion function
`decompose(line, pricer, tp_by_instance)` does the same kind of split for one request's own
lifetime instead of one step's wait, into solo work, interference, queueing, re-prefill and
weight-load seconds.

**`staleness_breakdown(store)`** reduces the whole run's `request` stream to one run's worth of
throughput: generated tokens by `staleness_true` for consumed trajectories, generated tokens by
`drop_reason` for dropped ones, and the span both rates divide by. **`consumed_by_step(store)`**
keeps the same composition per training batch instead of summing over the run, in trajectory
counts rather than tokens, so a bound that holds on average but breaks in one batch stays
visible.

**`span_solo_all`** and **`span_tail_only`** (`srl/diagnosis/bounds.py`) price two optimistic
counterfactual spans: every request decoding alone from admission, or only each step's slowest
member running alone while its siblings keep their observed time. Both hold the consumed set
and every step's own training duration fixed and remove only contention.

They need more than the streams. Pricing a phase at a batch of one takes a `SoloPricer` that
maps each tensor-parallel degree in the fleet to the run's own rollout cost model, and
`span_solo_all` also requires the keyword `charge_reprefill`. Nothing in `srl.diagnosis` loads a
cost model from disk, so a bound is computed from the process that still holds one, typically
the script that launched the run. `workflow/analysis/scripts/diagnose.py` is the worked
example, including both values of `charge_reprefill`.

## What the fleet was doing while the trainer waited

**`idle_windows(store, steps_, timelines, staleness_horizon)`** and
**`instance_imbalance(store)`** answer a question `steps` does not: what every instance was
doing during a step's wait, and whether the fleet's load was even. An idle window where every
instance is busy means the fleet is saturated and the straggler is simply long. A window where
instances sit idle and the router queue (the `gateway` stream) is empty means the work does not
exist yet, which no placement rule can create. The two look identical in the `steps` output,
since either way the wait ends at the binding request's completion and `wait_cause` reads
`"completion"`, yet they imply opposite conclusions. `idle_windows` is what tells them apart:
it reports each instance's busy fraction and the mean router queue depth over the window.
`instance_imbalance` adds the whole-run version, busy seconds, tokens and last activity per
instance, so a fleet whose entries differ widely was unevenly loaded however even the mean
concurrency looked.

## What a bound is worth

Both `Bound` objects carry `headroom`, `observed / span`, and the assumptions that produced it.
Removing only contention and never capacity means no fleet could actually run every request
alone, so headroom is an upper bound on what routing, admission or fleet-shape changes could
still win. Large headroom is necessary for a scheduling mechanism to pay off. It is never
sufficient, the bound says nothing about whether any mechanism can reach it.

## A reproducible command

`staleness_breakdown` has one console-script consumer, `srl-staleness-plot`, which reduces
every run named in a manifest and refuses to compare runs that consumed different amounts of
training work unless told to allow it. The run has to exist first, so produce one with
`output_dir=outputs/analyze-demo/h2`, such as the `policy.max_head_offpolicyness=2` command in
{doc}`/getting-started/walkthrough/00-first-simulation`. Then, from the repository root:

```bash
OUT=outputs/analyze-demo
printf 'horizon\th2\t%s/h2\n' "$OUT" > "$OUT/points.tsv"
srl-staleness-plot "$OUT/points.tsv" \
    --primary-label "staleness horizon" \
    --out "$OUT/staleness.png"
```

The consumption check compares rows against each other, so a one-row manifest like this one
passes it trivially and only two or more rows exercise it. {doc}`/reference/cli` owns the
manifest format and every flag.

## What this does not guarantee

Diagnosis says where a finished run's time went. It never predicts what a change would do to
that run or the next one. That is {doc}`/pipeline/analyze/forecast`'s job, and a different kind
of claim.
