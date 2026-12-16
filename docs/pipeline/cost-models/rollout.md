# Rollout cost models

Three fitted rollout models are provided: `roofline`, `psrl` and `distserve`. All three are fitted
from vLLM profiling data ({doc}`/pipeline/profiling/vllm`), stored as a `CostArtifact` JSON, and loaded
by the simulator without a code change. This page covers their formulas, the regression command,
and how each model's pure-decode terms are derived.

{doc}`/pipeline/cost-models/composed-rollout` covers the fourth rollout model, which sums measured kernels instead of
fitting.

## Fitting

```bash
srl-regress rollout --model roofline \
    --input  outputs/profile/qwen3_8b/vllm_tp1/profiles/vllm.jsonl \
    --output outputs/cost/qwen3_8b/rollout_roofline.json
# --model accepts: roofline | psrl | distserve
# --validation-fraction 0.0  default, set a fraction to reserve whole runs for validation
# --block-size 16            KV block size used in the prefill attention term
# --hidden-size / --intermediate-size   distserve only, default to the checkpoint's values
```

The command reads the JSONL, keeps successful rollout records, groups them by `parallelism`,
fits one entry per topology, and writes the artifact. A run split, when requested, is by
`run_id`, so one benchmark launch cannot straddle train and validation. When the records all come
from the vLLM backend it also writes diagnostic plots under `{output stem}_plots/`.

Every entry records `train_metrics`, `validation_metrics`, `feature_ranges` (the measured
minimum and maximum of `n_tokens`, `sum_l2`, `ctxsum` and `request_count`) and `diagnostics`
naming the fit method. The feature ranges are what the simulator gates queries on.

All three fits use non-negative least squares with a soft-L1 loss, then one MAD-based refit that
drops rows beyond 4.5 robust standard deviations when enough rows remain. Coefficients are
constrained non-negative, so a coefficient pinned at zero is a statement about identifiability,
not a measurement.

## Shared feature vocabulary

| feature | symbol | phase |
|---|---|---|
| tokens in the step | `n_tokens` | all |
| prefill-attention feature | `sum_l2` or `2 * prefill_work` | prefill, mixed |
| sum of decode context depths | `ctxsum` | decode, mixed |
| requests in the step | `request_count` | decode (PSRL), and `ComposedRollout`'s logits shape |

These are filled by the vLLM adapter from the scheduler iteration log, as described on
{doc}`/pipeline/profiling/vllm`. A pure prefill step has `ctxsum = 0`, a pure decode step has
`sum_l2 = 0`, and a mixed step has both. The models that distinguish phases zero the term that
does not belong.

Every rollout model takes `rollout_cost.prefill_attention`, which selects the quadratic prefill
feature. Under `mean_extent` it is `sum_l2`, the sum of squared extents every fitted artifact was
regressed against. Under `chunk_work`, the default, it is `2 * prefill_work`, where one prefilling
request contributes `chunk * (prefilled + chunk / 2)` and `prefilled` includes prefix-cache
hits. With nothing cached the two are exactly equal, so the switch is an identity on the
prefix-free traces these artifacts were fitted on, and only changes steps whose prefix was
served from the cache. A workload that did not separate chunks from cached tokens also falls
back to `sum_l2`. The formulas below spell the selected feature as `sum_l2`. The real-server
evidence for the difference is on {doc}`/reference/validation`.

## Unified roofline (`roofline`)

```text
latency = max(F, W + G * n_tokens + A_p * sum_l2 / b + A_d * ctxsum)
```

- `F` is a low-load floor: a fixed GPU overhead that dominates when the arithmetic workload is
  small.
- `W` is the linear branch's intercept, `G` the per-token cost, `A_p` the prefill-attention
  coefficient over `sum_l2 / b`, and `A_d` the decode-attention coefficient over `ctxsum`.
- `b` is the KV block size, recorded in the coefficients and in the entry selector.

The floor enters as a `max`, not as an additive term, so it cannot double-count in the
compute-bound regime. The fit is nonlinear only through the `max`. It initialises from a scan over
candidate floors, each solved as a non-negative linear least-squares problem, and keeps the
combination with the lowest squared error before the robust refit.

`LinearLPS` subclasses the roofline with `F = 1/r1`, `G = 1/(r1*K)` and zero attention terms. It
is a limited-processor-sharing model used to validate the simulator's closed-form advance against
a known answer, not a fitted model.

## PSRL fitted (`psrl`)

PSRL fits two additive components, each from its own phase's rows alone, and sums them for a
mixed step:

```text
prefill_component = prefill_other_b + prefill_other_k * n_tokens + prefill_attn_k * sum_l2
decode_component   = decode_other_b  + decode_other_k  * requests + decode_attn_k  * ctxsum

step = prefill_component  [phase in {prefill, mixed}]
     + decode_component   [phase in {decode, mixed}]
```

A pure prefill or pure decode step reduces to exactly its own component (the other is omitted,
not zeroed by a feature that happens to be zero). A mixed step pays for **both**: one forward
pass performs the prefilling chunk's GEMM/attention work and the decoding batch's
sampler/attention work in the same iteration, so the two costs add rather than one overriding
the other.

An earlier version combined a mixed step as `prefill_attention + decode_attention +
max(prefill_other, decode_other)`, where each phase's non-attention term was itself
`max(floor, linear)`. That nested `max` let the minority phase's floor (prefill has dozens of
profiled rows against decode's tens of thousands) override a well-measured decode floor whenever
it happened to be larger, which is exactly the shape a short, cache-hit-heavy mixed step takes.
A single 5-parameter formula pooled across all three phases was tried next and rejected: at a
fixed token count, the quadratic prefill-attention feature varies by orders of magnitude with
request count (balanced chunk packing makes `sum_l2 ~ n_tokens^2 / requests`), while measured
latency barely moves, so one coefficient fit jointly across phases with that different request
spread is numerically unstable. Fitting each phase alone and summing is well-conditioned on both
sides; decode's fitted intercept lands within a couple of percent of the real engine's own
measured single-request inter-token latency.

Decode's non-attention feature is the request count rather than the token count, because decode
throughput is limited by the number of KV-cache lookups, and the two are degenerate on pure
decode rows (`n_tokens == request_count`) anyway.

The fit needs at least five prefill and five decode observations per topology and raises
otherwise. Mixed observations are scored against the summed prediction but do not enter either
phase's own regression. Each entry records the prefill and decode design ranks separately, and
its `train_metrics` rank is the smaller of the two, plus a `per_phase_mre_percent` diagnostic so
a thin or noisy phase (prefill routinely has the fewest rows) is visible without re-deriving it.

`psrl` has no `artifact_path` default. It must be fitted before use, and
`build_rollout_cost` raises if the path is missing.

## DistServe (`distserve`)

DistServe maps the roofline form onto architecture constants from DistServe Appendix A. Rather
than free per-model coefficients it derives them from hidden size `h`, intermediate size `m` and
five effective hardware constants:

```text
gemm = 4*h*h + 2*h*m

W   = C3 + C4 * gemm
G   = C1 * gemm
A_p = C2 * 3*h
A_d = C5 * 3*h

latency = max(F, W + G*n_tokens + A_p*sum_l2/b + A_d*ctxsum)
```

`fit` first performs the roofline fit and then inverts it into `C1..C5`. A single-model fit can
identify the combined overhead `C3 + C4 * gemm` but not `C3` and `C4` separately, because the two
columns are linearly dependent for one architecture. The artifact records the minimum-norm
canonical solution (`C3 = W / (1 + gemm^2)`, `C4 = W * gemm / (1 + gemm^2)`), the effective
overhead, and a `c3_c4_identifiability: single-model-canonical-minimum-norm` diagnostic. Its
`from_artifact` reads `h`, `m` and the five constants back.

Because the constants are not separately identified from one model, a single-model DistServe
artifact predicts what the corresponding roofline artifact predicts. Its value would come from
calibrating several architectures jointly, which is not implemented.

## The pure-decode closed form

Every rollout model implements

```text
decode_coeffs(n_d, ctxsum) -> (F, alpha, beta)
```

which expresses one decode step at a fixed batch of `n_d` requests with total context `ctxsum`
as

```text
tau(k) = max(F, alpha + beta * k)
```

where `k` counts steps within a pure-decode segment. `srl/cost/rollout/advance.py` sums this
exactly. The cumulative cost splits at the crossing step `k0 = ceil((F - alpha) / beta)`:

```text
Delta(k) = k0 * F + (k - k0) * (alpha + beta * k0) + beta * (k - k0) * (k - k0 - 1) / 2
```

`crossing_step`, `elapsed` and `steps_within` all implement this. `steps_within` inverts the sum
for a time budget. Every branch corrects its integer division by stepping forward while the
result fits and back if it overshoots, because `budget // tau` can land one step short of an exact
quotient. Functions are exact under `Fraction` inputs.

The coefficients per model:

| model | `F` | `alpha` | `beta` |
|---|---|---|---|
| `roofline` | `F` | `W + G*n_d + A_d*ctxsum` | `A_d*n_d` |
| `distserve` | `F` | `W + G*n_d + A_d*ctxsum` | `A_d*n_d` |
| `psrl` | `0` | `decode_other_b + decode_other_k*n_d + decode_attn_k*ctxsum` | `decode_attn_k*n_d` |
| `composed` | `0` | step cost at the segment start | secant slope over one stride |

PSRL returns `F = 0` because it has no `max`-clamped floor at all: `decode_other_b` is already a
plain additive intercept, not a regime switch.

`saturated(n_tokens, sum_l2, ctxsum, n_reqs)` reports whether the step's non-floor branch is
active. For the roofline and DistServe it compares the raw linear expression against `F`. PSRL
has no `max` anywhere in its formula, so every step already prices its full predicted cost; it
returns `True` unconditionally rather than distinguishing a regime that does not exist in this
model.

`ComposedRollout` does not use `advance.py`, because a kernel sum is not `max(F, alpha + beta*k)`.
Its `decode_coeffs` returns a floor of zero and a secant slope, which keeps the interface usable.
A segment is integrated numerically on a lattice by default
({doc}`/pipeline/cost-models/composed-rollout`), with one optional fast path: when the per-request
KV depth reaches `saturation_step_threshold`, the segment is instead integrated in closed form
over those coefficients. The threshold defaults to `1 << 62`, which disables the fast path, so a
run that never sets it always uses the lattice.

## Choosing a model

- `roofline` is one five-parameter fit that covers all three phases at once. It is the default
  rollout model and the one with no artifact requirement.
- `psrl` fits the phases separately, which gives more parameters and a better-conditioned
  per-phase regression when the data are large and the phase balance is uneven. It needs at least
  five observations per pure phase.
- `distserve` is numerically the roofline on a single-model fit. Use it when the artifact's
  architecture-constant form is what a downstream tool expects.
- `composed` needs no fit at all and generalises across models, GPUs and degrees without a
  server sweep, provided the kernel tables exist for that GPU and that TP degree.

To use a fitted artifact, point `rollout_cost.artifact_path` at it. The simulator loads the entry
matching the requested `parallelism` and calls `predict()` or the closed-form advance. No
regression code runs at simulation time.
