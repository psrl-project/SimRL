# How a run goes

One clock and one event queue sit at the center of every run. Profilers and cost models feed
it from one side, a workload and a policy preset from the other, and what it writes is read
back by analysis.

:::{image} /_static/img/simrl-system-map.png
:alt: The SimRL system map, with the simulator's clock and queue at the center
:width: 100%
:align: center
:::

## What happens, in order

A run moves through the same five steps.

1. **Workload arrives.** The workload layer hands the router groups of prompt and response
   lengths to run.
2. **The router dispatches.** It places a response onto an engine that has room for it.
3. **An engine generates.** The chosen engine advances its KV cache and request queue, one
   committed event at a time.
4. **Training consumes and publishes.** A full batch starts a training step, and when the step
   ends it publishes updated weights back to the engines.
5. **Telemetry is written.** Every committed state change the run makes is recorded to disk as
   it happens.

Analyze reads that telemetry back once it is written.

## Three outputs, three questions

- **Telemetry** answers what happened. It is the event stream a run writes as it goes.
- **Plots** answer what it looked like. They render that telemetry into figures.
- **Diagnosis** answers where the time went. It reads a finished run's telemetry and explains
  a wait or a staleness breakdown.

See {doc}`/pipeline/simulation/outputs` for what each telemetry stream records, and
{doc}`/pipeline/analyze/index` for what diagnosis and forecast each compute.
