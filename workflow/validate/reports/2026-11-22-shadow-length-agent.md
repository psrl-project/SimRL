# Does a turn-length estimate beat ThunderAgent-original's fixed buffer?

**Short answer: no.** With the two-threshold controller the user proposed, implemented and
calibrated as carefully as this study could manage, the best arm ties the incumbent at 0.998x and
the estimate itself contributes nothing — neutral at one setting, 2.2% *slower* at another. The
band does buy a much lower KV level (0.70–0.75 against 0.82) with zero engine preemptions.

Four designs were built in sequence. The first three are recorded because each failed for a
different reason, and two of those reasons were implementation errors that had been measured
before they were understood.

## 1. Question and setup

`thunder_agent_original` charges every active session a flat `buffer_per_session`. The 2026-11-20
sweep showed that constant dominates: 100 gives 57,607 s, 3,072 gives 32,185 s, and above 4,096 the
consumed set drifts past the 1% gate. The question: if the scheduler knows how long each turn will
generate, can it reach that operating point without the constant being tuned?

Information model, fixed by the user: the length is knowable only once a turn starts, because the
prediction comes from sending that turn's full context to the model. Nothing about a request is
known before admission; nothing about a parked session's next turn is known until it starts.

Point: 9B SWE-Gym, batch 64 x 16, 10 versions, 4 instances, KV 4,159,473 tokens per instance, trace
`keepctx10_20261112_141654`, tick 5,000 ms. Every arm in the final tables sets
`rollout.router.max_waiting_after_preempt=0`, so a preempted request returns to the router and the
session scheduler sees it.

Driver: `workflow/validate/experiments/shadow_length_agent.py`. Data: `outputs/simulate/shadow_phys/`.

## 2. Final design

`shadow_length_agent` is two thresholds over one quantity:

```
occupancy = pool held tokens + sum of remaining generation over running turns
admit     while occupancy + candidate context <= admit_below * pool
hold      while occupancy                     >  hang_above * pool
```

Three properties are load-bearing and each cost a wrong measurement to find:

- **Occupancy is physical, not a demand forecast.** The first version summed every attached
  session's context. On this deployment that sits at ~1.0 of the pool (several hundred sessions are
  parked at any moment), so a 0.6 admission line admits nothing: 3,656 continues against the
  incumbent's 15,153.
- **A hold subtracts only what it really frees.** Holding a parked session is real — it is already
  off an instance and stays off. Holding a running session only marks it, because
  `hang_generate_mode="deferred"` waits for the turn to end. The first version deducted both, so
  the next pass saw slack that did not exist and admitted into it: 1,280 engine preemptions against
  the incumbent's 50.
- **Parked sessions are held first.** Same reason, taken as an ordering rule rather than an
  accounting one.

`use_shadow=False` is the control arm: `_shadow` returns zero, so the occupancy is the pool's own
held count and the hold order degenerates to largest-current-context. It is not a weaker predictor;
it is the same controller with the information removed.

## 3. Results

| arm | admit / hang | span (s) | vs original | hit | drift | mean KV | preempt | conc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| original | — | 31,892.9 | 1.000x | 92.1% | 0 | 0.817 | 44 | 242.0 |
| band, no shadow | 0.80 / 0.95 | 31,966.9 | 0.998x | 92.5% | -1.65% | 0.745 | 0 | 211.5 |
| band, no shadow | 0.75 / 0.90 | 32,164.2 | 0.992x | 92.5% | -1.24% | 0.705 | 0 | 211.8 |
| **band, shadow** | 0.75 / 0.90 | 32,171.2 | 0.991x | 92.3% | **+0.00%** | 0.645 | 1 | 206.8 |
| band, shadow | 0.85 / 0.95 | 32,659.2 | 0.977x | 91.5% | -1.05% | 0.719 | 0 | 215.1 |
| band, shadow | 0.80 / 0.95 | 32,683.4 | 0.976x | 92.2% | -1.01% | 0.689 | 13 | 210.9 |
| band, shadow | 0.80 / 0.90 | 32,714.3 | 0.975x | 91.1% | -0.96% | 0.680 | 0 | 220.5 |
| band, shadow | 0.60 / 0.90 | 34,094.1 | 0.935x | 92.5% | -2.32% | 0.552 | 1 | 188.8 |

`original` improves from 32,185 s to 31,893 s under the preempt-to-router switch, so it is the
baseline here rather than the 2026-11-20 number.

### The estimate, isolated

| thresholds | with shadow | without | ratio | KV | concurrency |
|---|---:|---:|---:|---:|---:|
| 0.75 / 0.90 | 32,171.2 | 32,164.2 | 1.000x | 0.645 / 0.705 | 206.8 / 211.8 |
| 0.80 / 0.95 | 32,683.4 | 31,966.9 | **1.022x** | 0.689 / 0.745 | 210.9 / 211.5 |

At 0.75/0.90 the estimate is worth nothing and costs KV headroom for free. At 0.80/0.95 it costs
2.2% span, because adding every running turn's remaining generation to the occupancy inflates it and
suppresses admission without buying anything back.

## 4. What this establishes

- Under the stated information model, a turn-length estimate does not beat a tuned constant buffer
  on this deployment. The best band arm ties at 0.998x, and it does so *without* the estimate.
- The estimate's net contribution is neutral to negative. It is not that the information is
  misused: added to the occupancy reading, it makes the controller more conservative at the margin
  (lower KV, fewer concurrent sessions) and buys no throughput.
- The band's real property is the level: same span at KV 0.70–0.75 instead of 0.82, with zero
  preemptions. Whether that is worth anything depends on whether KV pressure is priced; in a
  span-only objective it is not.
- The incumbent's edge over a threshold controller is that its admission is a packing decision
  inside a residual token budget. It operates at 242 concurrent sessions; the band reaches 207–220
  at every calibration that does not start preempting.

## 5. Superseded designs

Measured earlier, on `fcb171b`/`5613114`, recorded because their failures are informative.

**Reserve = the plan's length (oracle).** Pricing every session by its remaining generation at every
decision, admission included, is an oracle under this information model. Two arms were nominally
faster than the incumbent — a watermark-only arm at 1.065x and a shadow arm at 1.057x — but
interpolating each onto the 2026-11-20 buffer curve explains both: their mean KV implies an
equivalent buffer of about 5,500 and 5,300 tokens, predicting 30,100 s and 30,222 s against 30,211
and 30,461 measured. The "watermark is a better level knob" claim is a larger buffer under another
name, and it fails the consumed-set gate exactly where larger buffers already did.

**Two thresholds over committed demand.** 0.6/0.9 against the sum of every attached session's
context starves admission (demand sits at ~1.0 of the pool), and raising the thresholds moves mean
KV monotonically from 0.704 to 0.923 without ever reaching the incumbent's operating point.

## 6. Not established

- Any seed variance. The simulator is deterministic on this trace; every comparison here is one
  run per setting, so differences below ~1% are differences between configurations, not estimates
  with error bars.
- Thresholds between the swept points, or band widths set from the tick interval rather than
  chosen. The band's width has to cover a tick of decode or it acts as a metronome; nothing here
  derives that width.
- Small pools. A band whose width cannot hold one session's working set livelocks. Neither arm has
  upstream's 30-minute forced resume, so this is a real hazard outside this deployment's scale.
- Real vLLM behaviour, other traces, other batch sizes. The constant's optimum is workload-tail
  driven, so a different generation distribution could move everything.
- Abandoning doomed trajectories, staleness-preferential admission, and heterogeneous placement
  with a length estimate. None was implemented. Abandonment is the one with a mechanism behind it —
  the estimate makes "cannot finish before this version's cutoff" computable, and the SCG work
  found its gain in exactly that decision — but it changes the consumed set and must clear the same
  drift gate as everything else here.
