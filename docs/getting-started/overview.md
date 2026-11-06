# Overview

SimRL replays one asynchronous RL training run on a CPU, to answer what a given configuration
would do. Changing a policy preset, a batch size or a parallelism costs a few seconds rather
than a cluster, as long as every training step stays inside what the training cost model was
fitted on. That model refuses a query outside its fitted range or mesh instead of extrapolating
({doc}`/pipeline/simulation/domain-gates`). Fitted rollout models do not check their range at
prediction, so a batch large enough to put more requests in flight than the profiling sweep
covered will extrapolate decode latency instead.

:::{image} /_static/img/simrl-layers.png
:alt: How SimRL is built
:width: 100%
:align: center
:::

Profile
: A few cheap measurements, taken once, so we can predict large runs we never execute. It
  never models anything.

Model
: For any state, how long the next step takes and whether it fits. It never measures the
  latency or the memory it predicts.

Simulate
: One clock and one queue replay the rollout and training loop. It needs no GPU, apart from
  an optional KV capacity probe.

Analyze
: Turn what the run wrote down into an answer about where its time went, and forecast from a
  live simulator's state how long the work in flight still takes. It never rewrites what a run
  recorded, but two router strategies call the forecast mid-run, so it can change where work
  goes.

## Packages

| Layer | Package |
|---|---|
| Profile | `srl/profiler/` |
| Model | `srl/cost/` |
| Simulate | `srl/simulator/`, `srl/component/`, `srl/policy/`, `srl/workload/` |
| Analyze | `srl/telemetry/`, `srl/diagnosis/`, `srl/forecast/`, `srl/visualizer/` |

{doc}`/development/architecture` owns the package tree and the import rules between these
packages.

{doc}`/getting-started/workflow` walks through what these four layers do during one run.
{doc}`/pipeline/index` is the pipeline that produces and consumes what each layer needs.
