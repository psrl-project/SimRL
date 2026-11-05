# Restructure the workload package and move misplaced profiler modules

Date: 2026-11-05

## Problem

`srl/workload/` holds 11 modules and 3474 lines with four unrelated responsibilities in
one flat namespace:

| Role | Modules | Consumer |
|---|---|---|
| Simulator input | `distributions.py`, `trace.py`, `grouped.py`, `fit.py`, `agentic.py`, `agentic_fit.py` | `srl/cli/main.py:build_workload` |
| Real collection | `inference.py`, `sharding.py` | `srl-workload` CLI |
| Log conversion | `agentic_trace.py` | psrl `rollout.jsonl` plus `session_turns/` |
| Validation probe | `prefix_probe.py`, `prefix_probe_run.py` | `examples/profile/vllm/prefix_cache_probe.sh` |

Three names describe something other than what they contain. `inference.py` launches a real
vLLM server and collects a joint trace, it does not run simulator inference.
`agentic_trace.py` parses psrl logs, it is not the agentic trace format, which lives in
`agentic.py`. `prefix_probe_run.py` drives a real vLLM through four scenarios to validate the
simulator's KV pool. It produces no workload artifact, is absent from the `srl` CLI, and is
not exercised by CI. Only its counter parser has a unit test.

The agentic modules were added beside the single-turn ones rather than on top of shared
infrastructure, so four pieces are duplicated:

1. `GroupedWorkload` (`grouped.py:17-135`) and `AgenticWorkload` (`agentic.py:58-145`) have
   the same validation, the same `_requests` flattening, the same wraparound on a group
   boundary, and the same `n_groups`/`n_requests`/`group_size`/`mean_prompt_len`/`request`
   surface. Only the per-request payload differs: an `int` output length versus an
   `AgenticTrajectory`.
2. `write_group_trace`/`read_group_trace` and `write_agentic_trace`/`read_agentic_trace`
   share one JSONL envelope: a `_meta` first line, records filtered by a payload key, and an
   `n_groups` cap.
3. `trace.compute_length_stats` and `agentic_trace._stats` produce the same
   mean/median/p95/min/max/histogram block.
4. Agentic serialization helpers exist twice, `_turn_to_dict`/`_trajectory_to_dict` in
   `agentic.py` and `_trajectory_from_dict`/`_group_from_dict` in `agentic_fit.py`.

The fit core is already shared but through private names. `agentic_fit.py:85-93` imports
`AxisMode`, `_capped_fraction`, `_ContinuousFit`, `_fit_continuous_family`, `_round_len`, and
`_sample_continuous_family` from `fit.py`. The dependency is real, the underscore says it is
not.

`srl/profiler/` has a smaller version of the same problem. `search_space.py` is
Megatron-Bridge candidate generation, its own docstring says so, and only the Megatron adapter
and `srl-profile` use it. `fsdp_search_space.py` is the FSDP sibling. Both sit beside the
genuinely shared `schema.py`, `io.py`, and `hf.py`. Meanwhile the prefix-cache probe, which
is vLLM measurement, lives in `srl/workload/`.

Two import-layering facts constrain the moves:

- `srl/profiler/__init__.py` is currently light. `srl/cost/training/activation.py` and other
  cost modules import `srl.profiler.schema`, which executes that `__init__`. Adding any
  `adapters` import to it would pull `fsdp/config.py` and `import torch` into every training
  cost path.
- `srl/cli/main.py` imports `probe_kv_capacity` at module scope. Moving
  `cost/rollout/kv_probe.py` under `profiler/adapters/` would likewise pull torch into the
  simulator CLI, so that move is out of scope.

## Design

### Workload layout

```text
srl/workload/
├── __init__.py          # public source-facing API
├── sequence.py          # GroupedSequence[G, P]
├── trace_io.py          # shared JSONL trace envelope
├── stats.py             # shared summary statistics
├── distributions.py     # unchanged
├── grouped.py           # RequestGroup + GroupedWorkload
├── trace.py             # joint trace I/O, group stats, RequestGroup serialization
├── fit_core.py          # ContinuousFit and the numeric fit/sample helpers
├── fit.py               # WorkloadFit only
├── agentic/
│   ├── __init__.py      # re-exports the agentic source API
│   ├── source.py        # ToolTurn, AgenticTrajectory, AgenticGroup, AgenticWorkload
│   ├── trace.py         # agentic trace I/O and serialization
│   ├── collect.py       # parse_batch_rollout, compute_agentic_stats, psrl rollout to groups
│   └── fit.py           # AgenticWorkloadFit
└── collect/
    ├── __init__.py
    ├── vllm.py          # was inference.py
    └── sharding.py      # unchanged contents
```

Single-turn modules stay at the top level. Single-turn is the default workload shape and the
one every external script imports, while agentic is the variant. Moving the single-turn files
into their own subpackage would maximize import churn for no navigational gain.

### GroupedSequence: composition, not inheritance

`sequence.py` owns the one behaviour both workload classes share. Each workload holds one
instance and forwards the six members of its existing public surface.

```python
class GroupedSequence(Generic[G, P]):
    """An ordered, cycling sequence of groups, each a prompt plus N payloads."""

    def __init__(
        self,
        groups: Sequence[G],
        *,
        payload_attr: str,
        unit_noun: str,
        owner_name: str,
    ) -> None: ...

    groups: list[G]
    n_groups: int
    n_requests: int
    group_size: int
    mean_prompt_len: float
    def request(self, index: int) -> tuple[int, int, P]: ...
```

- `payload_attr` is an attribute name, `"output_lens"` or `"trajectories"`, not a callable.
  The container stays picklable and free of closures.
- `unit_noun` (`"responses"` or `"trajectories"`) and `owner_name` (`"grouped"` or
  `"agentic"`) keep the existing error text, including the substrings the tests match,
  `at least one group` and `same number of <unit>`.
- `GroupedWorkload` and `AgenticWorkload` each own `self._sequence` and forward `groups`,
  `n_groups`, `n_requests`, `group_size`, `mean_prompt_len`, and `request`. Their constructors,
  classmethods, and return types do not change, so `srl/simulator/simulator.py` and the
  `isinstance(workload, AgenticWorkload)` branch in `srl/cli/main.py` are untouched.

Composition was chosen over a generic base class so neither workload inherits shared state
or a shared constructor. The cost is six one-line forwards per class.

### Shared trace I/O and statistics

`trace_io.py` shares only the envelope, not the header contents:

- `write_jsonl_trace(path, header, records)` creates parents, merges `{"_meta": True}` into
  the header, and writes one JSON object per record.
- `iter_trace_records(path)` yields parsed records, skipping blank lines and the header.

`workload/trace.py` keeps its statistics header and its required positive
`max_output_tokens`, because that is what makes its truncation count meaningful.
`agentic/trace.py` has neither and does not grow them.

`stats.py` provides one `summary_stats(values, *, n_bins, empty_ok, integral_bounds)`.
`trace.compute_length_stats` calls it with `empty_ok=False, integral_bounds=True`, preserving
the integer `min`/`max` in the joint trace header. `agentic/trace.py::_stats` calls it with
`empty_ok=True, integral_bounds=False`. The JSON field names and layout do not change.

Serialization helpers become public and single-sourced:

- `workload/trace.py`: `group_to_dict`, `group_from_dict`.
- `workload/agentic/trace.py`: `turn_to_dict`, `trajectory_to_dict`, `group_to_dict`,
  `trajectory_from_dict`, `group_from_dict`.

`fit.py` and `agentic/fit.py` use the same helpers for their `real_groups` artifacts, so the
artifact schema stays byte-identical while the duplicate code disappears.

### Fit core

`fit_core.py` holds `ContinuousFit`, `AxisMode`, `fit_continuous_family`,
`sample_continuous_family`, `capped_fraction`, and `round_length`. The implementations move
unchanged from `fit.py`, only the names lose their leading underscore.
`fit.py` and `agentic/fit.py` import from `fit_core`, and `agentic/fit.py` imports no private
name from `fit`.

The artifact envelope (`kind`, `artifact_version`, `to_dict`, `save`, `from_dict`, `load`)
stays in each class. It is 15 lines each and sharing it would add an abstraction larger than
the duplication.

### Agentic package

`srl/workload/agentic/__init__.py` re-exports `ToolTurn`, `AgenticTrajectory`, `AgenticGroup`,
`AgenticWorkload`, `read_agentic_trace`, and `write_agentic_trace`. The import path
`srl.workload.agentic` therefore keeps working for `srl/cli/main.py`,
`srl/simulator/config.py`, `srl/component/agent/trajectory.py`,
`srl/telemetry/psrl_log.py`, and the existing agentic tests.

`AgenticWorkloadFit` and `parse_batch_rollout` are not re-exported from the package
`__init__`, because they pull numpy into an otherwise light source import. They live at
`srl.workload.agentic.fit` and `srl.workload.agentic.collect`.

`compute_agentic_stats` stays in `agentic/collect.py`, where the psrl parser already lives. It
needs `summary_stats` and therefore numpy, while `srl/workload/agentic/__init__.py` must
re-export `read_agentic_trace`/`write_agentic_trace` without making `srl.workload.agentic`
heavier than it is today. Keeping the stats function in `collect.py` leaves `trace.py` free
of numpy.

### Collection and the shared vLLM server

`inference.py` becomes `collect/vllm.py`. `sharding.py` becomes `collect/sharding.py`.
`VLLMServer` moves out of the collector into `srl/_vllm_server.py`, matching the existing
private shared-infrastructure precedent of `srl/_logging.py`. Both
`workload/collect/vllm.py` and `profiler/adapters/vllm/prefix_cache/probe.py` import it from
there. The class is renamed from `_VLLMServer` to `VLLMServer` because it now has two
consumers in different packages.

### Profiler

The `adapters/` grouping stays. It encodes a real distinction, one subpackage per measured
framework plus `base/` for the training adapters' shared execution machinery, against
`kernel/` for raw kernel microbenchmarks and the root for shared data models. Flattening it
would put `base/` beside `schema.py`, where it reads as the profiler's base rather than the
adapters' base.

Two modules move, each under the adapter it belongs to:

- `srl/profiler/fsdp_search_space.py` becomes `adapters/fsdp/search_space.py`, exporting
  `FsdpCandidate` and `enumerate_fsdp_candidates` from `adapters/fsdp/__init__.py`.
- `srl/profiler/search_space.py` becomes `adapters/megatron/search_space.py`, exporting
  `ModelConstraints`, `TrainingCandidate`, and `enumerate_training_candidates` from
  `adapters/megatron/__init__.py`.

`srl/profiler/__init__.py` drops those three training-search exports. Keeping them would
make it import `adapters`, which imports `fsdp/config.py`, which imports torch. The top-level
profiler API keeps only `schema`, `io`, and `hf` names. `srl/cli/profile.py` imports the
training-search names from `..profiler.adapters.megatron` and the FSDP names from
`..profiler.adapters.fsdp.search_space`.

The prefix-cache probe moves under the vLLM adapter:

```text
srl/profiler/adapters/vllm/
├── __init__.py          # unchanged bench-sweep exports
├── config.py prepare.py execute.py parse.py collect.py
└── prefix_cache/
    ├── __init__.py
    ├── counters.py      # was srl/workload/prefix_probe.py
    └── probe.py         # was srl/workload/prefix_probe_run.py
```

`prefix_cache/probe.py` gets `Main` style `main()` and argparse unchanged, so the shell script
only changes its module path. `examples/profile/vllm/prefix_cache_probe.yaml` and its
registered expectations are untouched.

`cost/rollout/kv_probe.py` does not move this round. `srl/cli/main.py` imports it, and the
`adapters` package eagerly imports torch. Moving it would require making `adapters/__init__`
lazy, which is a separate change.

### Public API and what stays stable

`srl/workload/__init__.py` exports the source-facing API:

- `GroupedWorkload`, `RequestGroup`, `read_group_trace`, `write_group_trace`
- `AgenticWorkload`, `AgenticGroup`, `AgenticTrajectory`, `ToolTurn`,
  `read_agentic_trace`, `write_agentic_trace`
- `bimodal`, `fixed`, `lognormal`, `normal`, `powerlaw`, `uniform`

Fit and collection stay deep imports.

Unchanged by design:

- JSON artifact formats, including `kind`, `artifact_version`, and every `_meta` field.
- Hydra workload groups `dapo_trace`, `agentic_trace`, `fitted_trace`, and
  `agentic_fitted_trace`.
- Every `srl-workload` subcommand and flag.
- The import path `srl.workload.agentic` and the names it exports.
- Simulator behaviour. This is a structural change only.

Changed deep paths, all updated in the same change with no compatibility shim:

| Old | New |
|---|---|
| `srl.workload.agentic_trace` | `srl.workload.agentic.collect` |
| `srl.workload.agentic_fit` | `srl.workload.agentic.fit` |
| `srl.workload.inference` | `srl.workload.collect.vllm` |
| `srl.workload.sharding` | `srl.workload.collect.sharding` |
| `srl.workload.prefix_probe` | `srl.profiler.adapters.vllm.prefix_cache.counters` |
| `srl.workload.prefix_probe_run` | `srl.profiler.adapters.vllm.prefix_cache.probe` |
| `srl.profiler.search_space` | `srl.profiler.adapters.megatron.search_space` |
| `srl.profiler.fsdp_search_space` | `srl.profiler.adapters.fsdp.search_space` |

## Migration order

1. Add `sequence.py`, `stats.py`, `trace_io.py`, and `fit_core.py`, and rewrite
   `GroupedWorkload`, `AgenticWorkload`, both trace modules, and both fit modules to use
   them. Behaviour and JSON output must be identical.
2. Create the `agentic/` package and `collect/` package, move the modules, and update
   `srl/cli/`, `srl/telemetry/`, `srl/simulator/`, and the tests.
3. Extract `VLLMServer` into `srl/_vllm_server.py`.
4. Move the prefix-cache probe under `profiler/adapters/vllm/prefix_cache/` and update the
   shell script and `tests/test_prefix_probe.py`.
5. Move the two search-space modules, update `profiler/__init__.py`,
   `adapters/fsdp/__init__.py`, `adapters/megatron/__init__.py`, `srl/cli/profile.py`, and the
   affected tests.
6. Update `.claude/codebase-map.md`, `docs/development/architecture.md`,
   `docs/pipeline/workload/index.md`, `docs/pipeline/workload/trace-collection.md`, and
   `docs/development/testing.md`.
7. Run the full verification below.

Each step ends with a green test run, so a failure is attributable to the step that caused
it.

## Verification

- `pytest` over the full suite. No GPU and no checkpoint are needed for the affected tests.
- `ruff check .`.
- Import smoke tests:
  - `python -c "import srl.workload, srl.workload.agentic"`
  - `python -c "import srl.profiler.adapters.vllm.prefix_cache"`
  - `python -c "import sys, srl.profiler; assert 'torch' not in sys.modules"`
  - `python -c "import sys, srl.cli.main; assert 'torch' not in sys.modules"`
- `python -m srl.profiler.adapters.vllm.prefix_cache.probe --help` prints its arguments
  without starting a server.
- Artifact stability: the existing fit round-trip tests must pass, and a before/after
  `to_dict()` comparison on a synthetic seed built in the test must be byte-identical after
  `json.dumps(..., sort_keys=True)`.
- `srl` Hydra composition still resolves every workload group, checked with
  `srl --cfg job workload=agentic_trace` and `workload=fitted_trace`.

## Non-goals

- No move of `cost/rollout/kv_probe.py`.
- No flattening of `srl/profiler/adapters/`.
- No lazy-import rewrite of `srl/profiler/adapters/__init__.py`.
- No change to workload semantics, sampling, artifacts, or the simulator.
- No new collection path for agentic traces. Agentic traces still come from psrl logs.
