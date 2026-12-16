# Search calibrated execution graphs

Use `srl.cost.catalog` to compare several calibrated deployments on a CPU. The
offline builder needs existing SimRL program artifacts. The online search accepts
workload shapes and scheduling parameters. It needs neither model weights nor
target-step traces. Keep calibration, structural witnesses and scored examples
disjoint.

## Where each decision lives

| Package under `srl/cost/` | Responsibility |
| --- | --- |
| `graph/` | Represent operators, visible dependencies and joint price samples. Validate producers and evaluate clocks. |
| `rollout/program/` | Import vLLM state and FX interfaces, resolve dispatch and bind request layouts. Its `lower/` package checks replay, prefill and mixed variants. |
| `training/megatron/program/` | Bind packed microbatches and price forward, recompute, backward and optimizer units. Its `pipeline/` package owns stage order, peer matching and link pricing. |
| `catalog/` | Publish and verify snapshots, select deployments and compare covered candidates. |

A new sequence length can change a price while preserving every visible dependency.
A new microbatch count can change the order and number of schedule unit invocations.
Neither change alone requires lowering a new local graph. When an implementation
changes a consumer, a synchronization point or a shared resource, the program
needs a compatible topology. The catalog reports missing coverage if none is
available. An isolated operator measurement can fill a missing price only after
the implementation and its dependencies have been established.

## Publish a snapshot

Prepare the inference artifacts using {doc}`parametric-inference` and the
Megatron artifacts using {doc}`/training-program`. Name each deployment in a
JSON file. Paths are relative to this file. An inference entry holds one program.
A training entry can hold several calibrated widths or accumulation counts for one
deployment. For example, `sources.json` could contain the following entries.

```json
{
  "a": ["mesh-a/m4.program.json.gz", "mesh-a/m1.program.json.gz"],
  "b": ["mesh-b/m4.program.json.gz"],
  "decode": "rollout/program.json"
}
```

```bash
python -m srl.cost.catalog publish library sources.json
python -m srl.cost.catalog preload library --names a b
```

The builder writes JSON objects under content hashes. The deployment manifest
references its schedule units, operator dependencies, physical bindings and timing data.
Equal unit graphs can be shared across counts. Prices remain scoped to their recorded
deployment. Updating only prices creates another version while retaining
unchanged objects. The root index is replaced atomically after the programs
have been read back and prepared. Keep previous objects to reopen earlier
versions. Pass the printed `version` hash with `--version` to `preload` or
`search` to pin a particular snapshot.

Preloading checks the stored operators and prepares the observed panels.
Review any reported calibration gaps. Unseen shapes still need their own
coverage check. The CLI process exits after printing its report. Keep a
`GraphCatalog` instance alive in a search loop to amortize the load time.

## Compare training plans

Suppose `a` uses TP2/DP2/PP2 and `b` uses TP2/DP1/PP4. Both consume the same
eight GPUs. For eight sequences at width two, the rectangular plans have two
and four microbatches per replica respectively. The calibration must cover
the required exchanges and tensor sizes. Write a query such as the following to `query.json`.

```json
{
  "names": ["a", "b"],
  "workload": {
    "sequence_lengths": [90, 131, 78, 106, 72, 91, 153, 110],
    "micro_batch_size": 2
  },
  "gpu_limit": 8
}
```

```bash
python -m srl.cost.catalog search library query.json
```

In Python, compare more layouts against the same pinned snapshot.

```python
from srl.cost.catalog import GraphCatalog
from srl.cost.training.base import TrainingWorkload

catalog = GraphCatalog("library")
catalog.preload(["a", "b"])
for count in (80, 96, 128, 160):
    lengths = tuple(60 + (i * 37) % 170 for i in range(count))
    workload = TrainingWorkload(lengths, micro_batch_size=4)
    report = catalog.search(["a", "b"], workload, gpu_limit=8, widths={"b": 2})
    print(report["ranked"], report["candidates"])
```

An optional `widths` override is local to a candidate. Packed workloads and
explicit per-rank layouts already supply their geometry. The supported Megatron
scheduler is non-interleaved 1F1B with CP=1 and blocking adjacent transfers.
The number of microbatches changes the plan and its peer matches. Changing
the PP partition requires a compatible deployment. The optimizer runs once.
Pipeline parallelism is confined to the training program.

## Compare inference plans

Submit ordered steps using one row per scheduled request. The row contains the
computed prefix, prompt length and query length in tokens. The first example
step finishes two prompts. The second step decodes one position per request.

```json
{
  "names": ["decode"],
  "workload": [
    {"layout": [[0, 64, 64], [0, 80, 80]]},
    {"layout": [[64, 64, 1], [80, 80, 1]]}
  ],
  "engine_state": "fresh"
}
```

Choose the same initial engine state for all candidates. Search defaults to
`warm`. Each deployment resolves its own dispatch and submission history.
For DP greater than one, supply `replicas` with one layout per replica including
empty layouts. Use the same DP count in a single comparison. A change in DP
needs a separate admission and routing plan. Inference estimates cover the GPU
window from forward through logits.

## Interpret coverage

Each search pins a version and reports a workload digest. The candidates must
match in model, precision and measurement window. Times are in seconds.

| Status | Interpretation |
| --- | --- |
| `complete` | The candidate has a total and participates in the ranking. |
| `missing` | Inspect `requests` for unsupported layouts, guards, implementations or prices. |
| `infeasible` | The mesh exceeds the requested GPU count. |

The result orders only the complete subset. Device memory is marked
`unchecked`. Validate memory constraints separately. A partial ranking cannot
establish the best strategy among all candidates. Collect missing evidence
offline, publish a new version and rerun the comparison. Use
`catalog.for_simulation(name)` for independent simulator instances. Submission
and first-visit histories stay local to each instance.
