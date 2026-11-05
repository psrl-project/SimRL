# Overview

SimRL replays one asynchronous RL training run on a CPU, to answer what a given configuration
would do. Changing a parallelism, a policy preset, or a batch size costs a few seconds, not a
cluster.

:::{image} /_static/img/simrl-layers.png
:alt: How SimRL is built
:width: 100%
:align: center
:::

Profile
: A few cheap measurements, taken once, so we can predict large runs we never execute. It
  never models anything.

Model
: For any state, how long the next step takes and whether it fits. It never measures
  anything itself.

Simulate
: One clock and one queue replay the rollout and training loop. It never touches a GPU.

Analyze
: Turn what the run wrote down into an answer about where its time went. It never changes
  the run.

## Packages

| Layer | Package |
|---|---|
| Profile | `srl/profiler/` |
| Model | `srl/cost/` |
| Simulate | `srl/simulator/`, `srl/component/`, `srl/policy/`, `srl/workload/` |
| Analyze | `srl/diagnosis/`, `srl/forecast/`, `srl/visualizer/` |

{doc}`/getting-started/workflow` walks through what these four layers do during one run.
{doc}`/pipeline/index` is the pipeline that produces and consumes what each layer needs.
