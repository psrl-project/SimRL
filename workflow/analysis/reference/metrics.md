# Metrics

Every quantity below is computed in `srl/diagnosis/`. This file is the definition, the code is the
implementation, and they must agree.

## Phases

A request's lifetime from `admit_time` to `complete_time` is tiled by phases with no gap and no
overlap. Reconstructed from `instance_detail/N` (which records each resident's `generated`, `ctx` and
`prefilled` at every committed change), with gaps labelled from `train`.

| Kind | Definition |
|---|---|
| `prefill` | On an instance, `prefilled < ctx`, first attempt |
| `reprefill` | Same, after a cache discard. `attempt` is 1 or more |
| `decode` | On an instance, `prefilled >= ctx`, `generated` rising |
| `engine_wait` | In the `waiting_len` of an `instance_detail` record |
| `router_queue` | Admitted, unfinished, on no instance |
| `weight_load` | An uncovered stretch overlapping a publish's weight-load window, which is `dt - train_time - sync_time - recompute_time` before `end` |
| `tool_wait` | Parked between agent turns, from a `park` row to the `hold` row that follows it, or to the `resume` row when none does |
| `hang` | Parked after the tool returned and withheld by a session scheduler, from a `hold` row to the `resume` row |

A request that parks has several generations, called turns. The `request` stream's `park` and `resume`
rows cut its lifetime into turns, and each turn is reconstructed from the instance records inside its
own window. The first computation of every turn is `prefill`, and only a computation repeated within a
turn is `reprefill`. A request that never parks has one turn and no `tool_wait` or `hang`. Every phase
carries its `turn`.

A step that finishes a prefill almost never emits a token. When one does, the token is carried on the
prefill phase as `emitted`, so that a request's phases account for every token it generated.

## Decomposition

For one request, with the observed lifetime held fixed:

- `interference = max(0, observed time of prefill and decode phases - their solo price)`
- `queue = router_queue + engine_wait`
- `reprefill`, `weight_load`, `tool_wait`, `hang`: the phase totals
- `recompute`: for each turn after the first, the turn's prefill time times `1 - fresh`, where `fresh` is
  the tokens the tool returned divided by the tokens the turn computed, capped at 1. A resumed turn whose
  context was evicted while it waited computes all of it again, and a solo run, whose cache nobody evicts,
  would compute only what the tool returned
- `solo = observed - interference - queue - reprefill - weight_load - tool_wait - hang - recompute`

Solo price uses the same cost model the engine used, at a batch of one. A resumed turn is priced on its
fresh tokens only. A request's own `tool_wait` stays in its solo lifetime, since a solo run waits for its
tools too, and `hang` and `recompute` do not.

## Critical path

Step `k`'s **binding request** is the member of `k`'s consumed batch with the largest
`complete_time`. `idle = start_k - end_(k-1)`, floored at zero. `wait_cause` is `completion` when
the binding request's `complete_time` equals `start_k`, `no_wait` when idle is zero, and
`unexplained` otherwise. **An unexplained wait is reported, never attributed.** It is a consistency hint
about the data, not a measure of how much the analysis understands, and no stop rule reads it.

`sibling_spread` is the gap between the first and last completion within the binding group, since
a group is ready only when its slowest member is.

## Bounds

Both hold the consumed set and every training step duration fixed, and ignore fleet capacity.

| Bound | What changes |
|---|---|
| `span_solo_all` | Every request runs at a batch of one from its admission, chained forward so an earlier step start pulls the next one in. A request starts at the earlier of the previous step's end and its own observed `admit_time`, because one admitted ahead of that was already running in the observed run. Two variants: re-prefill charged, re-prefill removed |
| `span_tail_only` | Only each step's binding request runs alone. Every other member keeps its observed completion, so the next-slowest becomes binding |

`headroom = observed span / bound span`, so it is at least 1. It caps what a routing, admission or
fleet-shape change could win. It does not say such a change exists.

## Fleet

Per idle window: each instance's `busy_fraction` (overlap of its `rollout_step` segments with the
window, over the window width), the mean router `queue_len` sampled inside it, and from `buffer`
whether the binding group is reserved at `buffer_id - v_traj == staleness_horizon`, which means its
reservation cannot move later.

Whole run, per instance: `busy_seconds`, `tokens`, `last_active`. Wide spread means an unevenly
loaded fleet regardless of the mean concurrency a sweep reported.
