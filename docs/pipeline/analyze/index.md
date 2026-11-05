# Analyze

Turn what a run wrote down into an answer about where its time went.

A run leaves behind telemetry, and this section covers the four things SimRL does with it.
Each answers a different question, and none of them changes the run it describes.

## Four kinds of output

- **Telemetry** is the raw event stream: one record per committed state change, written once
  and never edited. {doc}`/pipeline/simulation/outputs` owns what each stream records and why.
- **Plots** are a readable projection of telemetry, nothing more. Delete `plots/` and
  `srl-plot` regenerates it from `logs/` without re-simulating.
- **Diagnosis** ({doc}`/pipeline/analyze/diagnosis`) reads only a finished run's telemetry and
  answers where one training step's wait went, or where a whole run's generated tokens ended
  up by staleness.
- **Forecast** ({doc}`/pipeline/analyze/forecast`) reads a live simulator's current state, not
  a finished run's telemetry, and answers how much longer the work in flight takes if nothing
  else changes. It is also what the `inventory_deadline` and `slack_lane` router strategies use,
  live, to compare candidate placements, see {doc}`/pipeline/simulation/routing`.

Diagnosis looks backward at one finished run. Forecast looks forward from whatever state it is
given. Both reduce the same kind of state, requests, instances and buffers, to a small table or
a scalar, and neither feeds back into the system it describes.

## One plain fact

`srl-plot`, `srl-compare` and `srl-staleness-plot` are console scripts with their own
`--help`. Diagnosis and forecast are library functions, imported from `srl.diagnosis` and
`srl.forecast`. Neither has a command of its own, and nothing in this section adds one.

## Entry points

| Kind | Entry point | Input | Output |
|---|---|---|---|
| Telemetry | `SimTelemetry` (`srl/telemetry/writer.py`) | committed simulator state | JSONL streams under `<output_dir>/logs/` |
| Plots | `srl-plot` (`SimPlotter` in `srl/visualizer/plots.py`) | the JSONL streams | PNG figures under `<output_dir>/plots/` |
| Diagnosis | `srl.diagnosis` (`srl/diagnosis/__init__.py`) | the JSONL streams of one finished run | timelines, step waits, staleness and idle-window breakdowns |
| Forecast | `srl.forecast` (`srl/forecast/__init__.py`) | a live simulator's scheduling state | predicted completion times and training-pipeline ETAs |

`srl-compare` is not its own row. It reduces the same telemetry streams a second time, from two
runs at once, and {doc}`/pipeline/simulation/outputs` already owns it in full.

## What this does not guarantee

Nothing on this page ranks the four outputs or tells you which one explains a result. A
diagnosis is only as informative as the streams a run chose to write. A forecast is
self-consistent only within the model it replays, not checked against a real system here, see
{doc}`/pipeline/analyze/forecast`.

See {doc}`/pipeline/analyze/diagnosis` and {doc}`/pipeline/analyze/forecast` for what each one
actually computes.

```{toctree}
:maxdepth: 1

diagnosis
forecast
```
