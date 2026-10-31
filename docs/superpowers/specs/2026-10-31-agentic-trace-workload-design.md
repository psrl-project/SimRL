# Real agentic trace generation and fitting for the workload module

## Context

The non-agentic workload path has two sources, both wired end to end: parametric
(`srl/workload/distributions.py` + `GroupedWorkload.from_lengths`) and real-data
(`srl/workload/trace.py`'s `RequestGroup`/`write_group_trace`/`read_group_trace` +
`GroupedWorkload.from_trace`), both reachable from `srl/cli/main.py`'s `build_workload`
via `workload.source: distributions|trace` and a matching Hydra config group file
(e.g. `srl/config/defaults/workload/dapo_trace.yaml`).

The agentic path (`srl/workload/agentic.py`'s `AgenticWorkload`/`AgenticGroup`/
`AgenticTrajectory`/`ToolTurn`) only has the real-data *storage* half:
`write_agentic_trace`/`read_agentic_trace`/`AgenticWorkload.from_trace` all exist and are
tested (`tests/test_workload_agentic.py`), but nothing produces a trace from real data, and
`build_workload` has no agentic branch at all — `SimConfig.agentic_workload` (`srl/simulator/
config.py:262`) has been a dataclass field with zero callers outside hand-written scripts
since it was added.

Real SWE-gym agent data already exists in large volume: a psrl GRPO training run
(`/apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl/examples/mini_swe/
fsdp_qwen_4b_swe_gym.sh`) has written 17,352 real trajectory transcripts (`fsdp_psrl_log/
GRPO-Qwen3.5-4B-swe_gym-fsdp2-staleness_1/trajectories/v*/*.txt`). Each file is a plain-text
transcript: a `=== Prompt ===` block, then one `=== Turn N (assistant) ===` block per turn
(the model's THOUGHT + bash command, followed by a `--- observation ---` block holding the
tool's real output), ending in a `=== Summary ===` with trajectory-level aggregates only:

```
=== Summary ===
turns: 22, patch: yes, stop: finished, elapsed: 150.9s
[Token Counts] prompt: 3065 | assistant: 6849 | env: 8384 | total: 18298
[Time Breakdown] generation: 90.4s | env: 31.0s | grading: 27.9s | prep: 1.6s
```

(verified directly against `trajectories/v0/0.txt`). There is no per-turn numeric field
anywhere in this format — per-turn *token counts* must be computed by tokenizing each turn's
raw text span with the run's own tokenizer, and per-turn *latency* does not exist at all, only
the `env: 31.0s` trajectory-wide total. Distributing that total across turns in proportion to
each turn's observation size was considered and rejected: the goal is a real per-turn
measurement, not an estimate dressed up as one.

The real per-turn latency is recoverable without estimation: **the wall-clock gap between the
end of one LLM call and the start of the next, within one episode, is that turn's real
tool-call duration** (the agent is doing nothing else in that interval but running the tool and
formatting the observation). This requires psrl-side instrumentation that does not exist today
— `psrl/utils/rollout/loop_timer.py`'s `LoopTimer` already has the right
`generation()`/`env()` context-manager shape but only accumulates running sums, and the
SWE-gym-specific loop (`psrl/workers/agent_loop/loops/mini_swe_agent_loop_v1.py`'s
`MiniSWEAgentLoopV1.run()`) doesn't drive turns itself at all — it hands the whole episode to
`run_agent()` in `examples/mini_swe/runner.py` (psrl's `examples/` tree, not its `psrl/` core
package) as a black box, which returns only the aggregate `timing` dict seen above.

Generating *more* real data is a solved problem psrl already owns:
`psrl.batch_rollout.main_batch_rollout` is psrl's lightweight, training-free offline-rollout
entry point — it drives the same agent loops training uses and writes trajectories to disk with
no FSDP, no Ray training cluster, no reward or evaluation step. Reusing it (rather than
reimplementing an agent loop inside SimRL) means SimRL never needs Docker or a real model
server in its own tooling.

`psrl` is a strict editable install (`pip install --no-deps --no-build-isolation -e <psrl>
--config-settings editable_mode=strict`) shared with other concurrent sessions and real
training jobs — source edits are live immediately for anything else using that install. Direct
modification was confirmed as acceptable for this specific change because it is purely additive
observability (recording a new per-turn value that isn't read by anything today), not a change
to agent, training, or sandbox behavior.

## Design

### Overview

```
psrl (separate repo, shared editable install)
  examples/mini_swe/runner.py: run_agent()
    [A] add real per-turn tool_latency, alongside existing aggregate timing
          |
          v
  psrl.batch_rollout.main_batch_rollout  (unmodified; [B] just points it at SWE-gym)
          |
          v  rollout.jsonl + trajectories/*.txt  (per-turn tool_latency now present)
          |
==========|===================================================================
          v
SimRL (this repo)
  [C] srl/workload/agentic_trace.py
        parses psrl's output -> AgenticGroup/AgenticTrajectory/ToolTurn
        (real per-turn tokens via tokenization, real per-turn tool_latency via [A])
          |
          v  write_agentic_trace(...)  [already exists, srl/workload/agentic.py, unchanged]
          |
          v  *.jsonl agentic trace artifact
          |
  [D] srl/cli/main.py: build_workload() + srl/config/defaults/workload/agentic_trace.yaml
        workload.source: agentic  ->  AgenticWorkload.from_trace(path)  ->  SimConfig.agentic_workload
```

Components A and B are a one-time (then re-runnable) data-generation step in psrl. Component C
is the parser that is the actual bridge artifact between the two repos — its output is a normal
SimRL trace file, so once a trace exists, D's CLI wiring and anything downstream never again
touch psrl, exactly like the non-agentic `trace` source never touches whatever produced it.

**Sequencing note:** A, B, and C are not strictly serial. `ToolTurn` has three fields —
`tool_tokens`, `tool_latency`, `next_gen_len` — and only `tool_latency` requires A+B. The other
two are computable *today* from the existing 17,352-trajectory corpus (by tokenizing each
turn's text span), so C's text-parsing and tokenization logic can be built and tested against
real data immediately, independent of A. Only the code path that reads the new per-turn
latency field is blocked on A landing and B producing at least one freshly-instrumented run.

### Component A — real per-turn `tool_latency` in psrl

**File:** `examples/mini_swe/runner.py`, inside `run_agent()` — the function that drives one
full episode in mini-swe-agent and returns `result["timing"]`. The brief for this component
must open with reading this function in full; it has not yet been read in this design process,
by design (see "Deferred to implementation" below).

**Change:** wherever the function currently accumulates `generation_s`/`env_s` as running
totals across the episode's turns, append a per-turn record *in addition to* the existing
totals — do not replace them, since `.txt` summaries and `rollout.jsonl`'s
`extra_fields.loop_timing` both read the aggregate fields today and must keep doing so
unchanged. For turn *i*, the new `tool_latency_s` is the wall-clock gap between the end of LLM
call *i*'s response and the start of LLM call *i+1*'s request, within the same episode.

The exact plumbing (one new list threaded alongside the existing scalar accumulators; where
that list surfaces in the output — a new `extra_fields.per_turn_timing` list in
`rollout.jsonl`, a new line appended under each `.txt` `=== Turn N ===` block, or both) is
decided at implementation time against the function's actual current shape, not specified here.

**Must not change:** mini-swe-agent's own control flow, the Docker sandbox interaction, or any
existing output field's value. Verify with a before/after diff of a real (small) run's output:
every existing field byte-identical, only the new field added.

### Component B — generate fresh real SWE-gym trace data

A small invocation (script or direct Hydra override list) that runs
`psrl.batch_rollout.main_batch_rollout` against the SWE-gym benchmark — the same
data/env/agent configuration `fsdp_qwen_4b_swe_gym.sh` uses, minus everything that script
carries only for training (FSDP2, multi-node Ray training workers, NIXL weight sync, optimizer
config). Exact location of this invocation (SimRL's `examples/` tree, since it's SimRL's data
need, vs. a one-off command run directly against psrl) is an implementation-time choice; it
produces no new reusable code regardless of where it lives.

**Depends on A.** Not meaningful to run before A lands — the whole point is to capture
`tool_latency` for real. A small run (tens of episodes) is enough to validate Component C;
scaling up to match or exceed the existing 17,352-trajectory corpus is a later, independent
decision, not required for this design to be complete.

### Component C — the SimRL-side parser

**New module:** `srl/workload/agentic_trace.py`, mirroring `srl/workload/trace.py`'s role for
the non-agentic case (that module's `compute_length_stats`/`RequestGroup`/
`compute_group_stats`/`write_group_trace`/`read_group_trace`).

**Responsibility:** parse psrl's batch-rollout output (`.txt` transcripts and/or
`rollout.jsonl`) into `AgenticGroup`/`AgenticTrajectory`/`ToolTurn` (`srl/workload/agentic.py`,
unchanged), then call the already-existing `write_agentic_trace` to produce a normal agentic
trace artifact. Concretely:

- **Prompt length:** tokenize the `=== Prompt ===` block.
- **`first_gen_len` / each turn's `next_gen_len`:** tokenize each `=== Turn N (assistant) ===`
  block's generated text (THOUGHT + command, excluding the `--- observation ---` suffix) with
  the run's own tokenizer (the SWE-gym run used Qwen3.5-4B; load via
  `transformers.AutoTokenizer.from_pretrained` against the same checkpoint path the run used,
  not a hardcoded tokenizer choice, since a future run could use a different model).
- **`tool_tokens`:** tokenize each turn's `--- observation ---` block the same way.
- **`tool_latency`:** read directly from Component A's new per-turn field. Until a
  freshly-instrumented run exists, parsing the pre-A corpus is still possible for everything
  above, with `tool_latency` either omitted (if the schema allows it) or explicitly zero with a
  loud flag distinguishing "measured zero" from "not available" — this distinction matters
  enough that it should be a real decision at implementation time, not silently defaulted.
- **Grouping:** psrl's SWE-gym rollout is one trajectory per task instance, not GRPO groups of
  shared-prompt rollouts the way the training recipe's `n` samples per prompt are — map
  `AgenticGroup.group_id` from whatever psrl's own task/uid grouping is (`rollout.jsonl`'s
  `uid` field, confirmed present in `/apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl/
  outputs/br_real/rollout.jsonl`), and `AgenticWorkload`'s constructor requirement that every
  group hold an equal `trajectories` count determines whether distinct uids must each become
  their own single-trajectory group, or whether multiple sampled rollouts per task (if
  `batch_rollout` was run with `n>1`) group naturally. Resolve by inspecting the actual
  `rollout.jsonl` this produces before writing the grouping logic.

**Stats reporting:** `write_agentic_trace`'s `metadata: dict[str, Any]` parameter already
flows arbitrary provenance into the trace's `_meta` header (exactly how `write_group_trace`
embeds `compute_group_stats`'s output today) — so Component C can add its own
`compute_agentic_stats(groups) -> dict[str, Any]` (trajectory count, turn-count distribution,
token and `tool_latency` summary stats, mirroring `compute_length_stats`'s shape) and pass its
result through the existing `metadata` argument. This needs no change to `agentic.py` at all.

**Testing:** mirror `tests/test_workload_agentic.py`'s style (plain classes grouping related
cases, a `_groups()`-style fixture helper, no per-test docstrings). Test against:
- A small real fixture captured from an actual parse of the existing corpus (token-counting
  path) and, once available, a freshly-instrumented Component B run (latency path) — not
  synthesized data.
- Edge cases: a trajectory with zero turns, `stop: finished` vs. other `terminate_reason`
  values seen in the corpus, a turn with an empty observation.
- Round-trip: parse real data, `write_agentic_trace`, `read_agentic_trace`, assert equality.

### Component D — CLI / Hydra wiring

**`srl/cli/main.py`'s `build_workload`** (currently lines 190-203, switching only on
`"distributions"`/`"trace"`): add an `"agentic"` branch —

```python
if source == "agentic":
    trace = cfg.trace
    path = trace.get("path", "")
    if not path:
        raise ValueError("workload.trace.path is required when workload.source is agentic.")
    return AgenticWorkload.from_trace(path, n_groups=trace.get("n_groups", 0))
```

This changes `build_workload`'s return type to `GroupedWorkload | AgenticWorkload`. Its one
caller (`srl/cli/main.py:520` `workload = build_workload(cfg.workload)`, feeding
`SimConfig(..., workload=workload, ...)` at line 576) must branch on
`isinstance(workload, AgenticWorkload)` and pass the result through `agentic_workload=`
instead, leaving `workload=` at its own default (`SimConfig.workload`'s `default_factory`,
`srl/simulator/config.py:259-260`, builds a harmless single-request placeholder — the field's
own docstring already states `agentic_workload` is "used instead of `workload` when set",
confirming this is the intended shape, not a new convention). This also matches
`SimConfig.__post_init__`'s existing expectation (`srl/simulator/config.py:304-312`) that
exactly one of the two is the active source. Line 523's
`job.group_size if job.group_size is not None else workload.group_size` needs no change:
`AgenticWorkload` already exposes the same `.group_size` property name `GroupedWorkload` does.

**New Hydra config group file:** `srl/config/defaults/workload/agentic_trace.yaml`, following
`dapo_trace.yaml`'s exact existing pattern (a `source: agentic` key plus a `trace: {path,
n_groups}` block) — selected the same way, via `workload=agentic_trace` on the command line or
in a recipe's defaults list. No schema registration beyond adding this file: Hydra config
groups are discovered by directory listing, the same reason `dapo_trace.yaml` needed no
additional wiring beyond the file itself and `build_workload`'s branch.

**Testing:** mirror the two existing precedent tests directly
(`tests/test_config.py:367` `test_trace_source_reads_groups` and `:392`
`test_dapo_trace_group_selects_the_trace_source`) — one unit test constructing an `OmegaConf`
dict with `source: agentic` directly against `build_workload`, one Hydra-compose test selecting
`workload=agentic_trace` end to end.

## Explicitly deferred (not this round)

- A parametric/synthetic agentic source (`distributions.py`-style, no real-data dependency).
  `compute_agentic_stats` is a plausible future building block for one, but none is built now.
- Any psrl-supported agentic benchmark besides SWE-gym.
- Regenerating or replacing the existing 17,352-trajectory corpus. Component C should degrade
  gracefully on that older, pre-Component-A data (no per-turn latency available), but producing
  more of it at scale is a separate, later decision.

## Deferred to implementation time (intentional, not gaps)

- The exact line(s) in `run_agent()` to change (Component A) — the function has not been read
  yet in this design process; its brief starts by reading it in full.
- Whether the new per-turn timing surfaces in `rollout.jsonl`, the `.txt` writer, or both.
- Where Component B's invocation script lives.
- The exact grouping key for SWE-gym rollouts into `AgenticGroup`s (Component C), pending a look
  at a real `rollout.jsonl` from an actual SWE-gym `batch_rollout` run.
- Whether a pre-Component-A trajectory's missing `tool_latency` is omitted or flagged, not
  silently zeroed (Component C).

## Verification

- **A:** before/after output diff of an existing small real run — every existing field
  byte-identical, new field populated and non-trivial (not all zero).
- **B:** confirm a real small-scale run produces output with A's new field present and
  non-trivial.
- **C:** unit tests per above; round-trip equality through `write_agentic_trace`/
  `read_agentic_trace`.
- **D:** `tests/test_config.py`-style unit test plus a Hydra-compose test (mirroring the two
  named precedents), and one end-to-end `srl simulate workload=agentic_trace ...` run driving a
  `Simulator` to completion.
