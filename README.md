<p align="center">
  <img src="assets/SimRL_logo_merge.png" alt="SimRL" width="560">
</p>

<p align="center">
  <a href="https://simrl.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/docs-latest-brightgreen.svg?style=flat" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green.svg" alt="License"></a>
  <a href="https://github.com/psrl-project/SimRL"><img src="https://img.shields.io/github/stars/psrl-project/SimRL?style=social" alt="GitHub stars"></a>
</p>

# SimRL

SimRL is a discrete-event simulator for asynchronous, disaggregated RL post-training of large language
models. Profile a system, fit cost models from those measurements, then simulate configurations you
never ran (a different parallelism layout, a different staleness policy, a different routing strategy)
in seconds on CPU.

## 🧭 What you can do with SimRL

![What you can do with SimRL](assets/simrl-capabilities-plain.png)

- 🔄 **Simulate how a framework behaves.** More than ten typed presets each reimplement one real
  system's admission, runtime and filtering logic, so a run tells you how that system handles your
  workload. *For example: how PSRL and verl each behave on the same workload, under their own
  configurations.*
- 🏗️ **Design a deployment.** Compare GPU splits between rollout and training, instance counts, and
  TP/PP/DP/EP layouts under the same workload. *For example: on 32 GPUs, is 20/12 with TP2 rollout
  better than 16/16 with TP4, and where is the training step no longer the bottleneck?*
- 🔮 **Predict at runtime.** Derive placement and finish times from a snapshot of the live system, so a
  scheduler can resize or re-parallelise instead of guessing. *For example: rollout load spikes and
  training falls idle, so how many engines can move to training without stalling the next batch?*
- 🤖 **Auto research.** Strategies are a registry. A proposal agent designs a policy, a validation agent
  simulates it against a baseline, and an analysis agent writes the lesson back. *For example: on
  this workload, is `kv_cache_aware` routing better than `throughput_balance`, and under what
  length dispersion does the answer flip?*

## 🔬 How SimRL is built

![How SimRL is built](assets/simrl-layers.png)

Four layers, each with one job, and a documented seam between each pair:

| Layer | Component | What it does |
|---|---|---|
| Profile | `srl/profiler/` | Drives vLLM, Megatron-Bridge, FSDP2 or individual kernels and normalises observations into versioned JSONL. Adapters record. They never model. |
| Model | `srl/cost/` | Fits coefficients plus a validity domain from that JSONL: rollout cost (roofline, composed, distserve, psrl), training cost (fixed, analytical, linear, hydraulis, FSDP latency/memory), and a kernel database behind both. Models interpolate. They never measure the latency or memory they predict. |
| Simulate | `srl/simulator/`, `srl/component/`, `srl/policy/`, `srl/workload/` | Drives the rollout/training loop under one of twelve typed system presets, asking the cost models for latency and peak memory as it goes. |
| Analyze | `srl/telemetry/`, `srl/diagnosis/`, `srl/forecast/`, `srl/visualizer/` | Turns what a run wrote down into plots and a diagnosis, and predicts a live run's near future. Forecast reads the simulator's state, not its logs. Analysis never rewrites what a run recorded, though two router strategies call the forecast mid-run, so the forecast can change where work goes. |

Each artifact is a JSON file, but it is only ever read once: `srl/cli/main.py` parses it into a Python cost-model
object when a simulation starts, and every training/rollout step after that calls straight into that object's
methods, with no further file I/O during the run.

The simulator engine has two interchangeable backends. The C++ engine runs by default. Set
`SIMRL_BACKEND=native` for the Python reference engine. See
[`docs/pipeline/simulation/backends.md`](docs/pipeline/simulation/backends.md).

## 🔁 How a run works

![The SimRL system map](assets/simrl-system-map.png)

One clock, one priority queue, three kinds of participant. Each rollout instance finds its next event
by really executing it, tentatively, while the training system and the agent proxy report a time they
already hold. The earliest event is committed. When it may give the router work to place, every
instance's run-ahead is taken back and the fleet is aligned to that instant. Otherwise the other
entries stay queued. Durations come from cost models and the workload, and a run needs no GPU except
when a KV-capacity probe has to happen.

The mechanism, with a worked example, is in
[docs/pipeline/simulation/how-it-works/index.md](docs/pipeline/simulation/how-it-works/index.md). A
five-step tour of a run is in [docs/getting-started/workflow.md](docs/getting-started/workflow.md).

## 📦 Install

```bash
conda create -n simrl python=3.12 -y && conda activate simrl
bash third_party/install.sh
pip install -e ".[dev]"
```

`third_party/install.sh` reads pins from `third_party/pins.json`, installs the matching PyTorch CUDA wheel,
clones vLLM and Megatron-Bridge under `third_party/`, and builds flash-attn from source. The cloned source
trees are not committed. Simulation and cost fitting need no GPU of their own, except when a
KV-capacity probe has to run. Profiling does.

## 🚀 Run a simulation

```bash
bash examples/simulate/verl_aligned.sh
```

This reproduces a real verl `separate_async` run on Qwen3-8B and H20: 32 prompt groups per batch,
outputs capped at 10240 tokens, 5 training steps and 2 TP1 rollout instances. The script reads the
workload trace the real run produced and the profiled cost artifacts for that mesh. See the script for
the exact knobs and how to point it at a different run.

![Rollout-side requests of the real verl run and of its SimRL simulation](assets/simrl-verl-alignment.png)

The real run is on top and the SimRL simulation below. The solid curve counts the requests both
rollout instances hold, the shaded field is the busier instance's KV occupancy, and the gold bands mark
the training steps, with the log-prob recompute hatched. The simulated span is 3803 s against the real
3861 s (-1.5%), and while an instance is busy the simulation averages 97.3 in-flight requests against
95.8 (+1.5%) and a KV occupancy of 0.854 against 0.868 (-1.6%).

Telemetry, the run report and plots land in the run directory under `outputs/`. To simulate a different
system preset, pick any of the presets below and point `rollout_cost`/`training_cost` at artifacts you
produced with `srl-profile` and `srl-regress`.

## 🧩 System presets

Each preset is a typed `StalenessPolicy` that reimplements one upstream system's admission, runtime
and filtering logic. Select one with `policy=<name>`:

- [`psrl`](https://github.com/psrl-project/psrl)
- [`areal`](https://github.com/areal-project/AReaL)
- [`roll`](https://github.com/alibaba/ROLL)
- [`slime`](https://github.com/THUDM/slime)
- [`verl`, `verl_v1`](https://github.com/verl-project/verl)
- [`skyrl`](https://github.com/NovaSky-AI/SkyRL)
- [`openrlhf`](https://github.com/OpenRLHF/OpenRLHF)
- [`dressage`](https://github.com/Accio-Lab/Dressage)
- [`nemo_rl`](https://github.com/NVIDIA-NeMo/RL)
- [`trl`](https://github.com/huggingface/trl)
- [`prime_rl`](https://github.com/PrimeIntellect-ai/prime-rl)

Exact knobs, defaults, and which one bounds staleness for each preset are in
[`srl/policy/README.md`](srl/policy/README.md).

## 🛠️ Command-line tools

| Command | Use |
|---|---|
| `srl` | Run a simulation (Hydra configuration). |
| `srl-profile` | Profile a real system: `kv-probe`, `vllm`, `kernels`, `megatron`, `fsdp`. |
| `srl-regress` | Fit rollout or training cost models from profiling JSONL. |
| `srl-workload` | Collect and validate joint grouped workload traces. |
| `srl-plot` | Re-render plots for an existing run without re-simulating. |
| `srl-psrl-plot` | Convert and plot a real PSRL run for comparison. |
| `srl-verl-plot` | Convert and plot a real verl `separate_async` run for comparison. |
| `srl-staleness-plot` | Render a staleness-throughput sweep from already-run points. |
| `srl-compare` | Quantify where a simulation disagrees with a real run. |

## ✅ Verify

```bash
pytest                     # tests needing MODEL_PATH are skipped without it
ruff check .
make -C docs strict        # warnings promoted to errors
```

The bare `pytest` runs the invariant core set. Use `pytest -m ""` for the full suite.

## 📄 License

SimRL is released under the [Apache License 2.0](LICENSE).

## 🤝 Contributing

Bug reports, fixes and new presets are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).
