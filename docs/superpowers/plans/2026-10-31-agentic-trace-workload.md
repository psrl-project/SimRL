# Real Agentic Trace Generation and Workload Fitting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give SimRL's workload module a real-data path for agentic (tool-call) traces, sourced from a real psrl SWE-gym batch-rollout collection with precise, measured (not estimated) per-turn tool latency.

**Architecture:** Two psrl-side tasks add real per-turn timing to the TITO session proxy every agent loop already calls through, then generate a fresh small SWE-gym collection with it enabled. Two SimRL-side tasks parse that collection into the existing `AgenticWorkload` dataclasses and wire an `agentic` workload source through the CLI, mirroring the existing `distributions`/`trace` split.

**Tech Stack:** Python, FastAPI/httpx (psrl's TITO session router), Hydra/OmegaConf (both repos' CLI config), pytest, Ray (psrl's batch_rollout driver).

Full design background and the rejected alternatives: `docs/superpowers/specs/2026-10-31-agentic-trace-workload-design.md`.

## Global Constraints

- Two separate repositories. Tasks 1-2 modify `/apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl` (not this git repo: psrl is a strict editable install, so edits are live immediately for every other concurrent process using it). Tasks 3-4 modify this repo, SimRL, at `/apdcephfs_zwfy/share_303760348/lhy/SimRL`.
- psrl changes are additive observability only: no existing output field, HTTP contract, or control-flow behavior may change. Verify every psrl change against a real run's before/after output, not just unit tests.
- psrl changes in this plan are left as uncommitted working-tree diffs, per this project's established convention for the shared editable install (other concurrent sessions and real training jobs use the same checkout). Do not `git commit` inside psrl.
- SimRL commits in this plan end with `Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>`, per this session's active attribution convention; apply it at actual commit time even though the commit message examples below omit it for brevity.
- SimRL changes follow `.claude/coding-style.md` (no `--` em-dash substitutes among other rules) and `.claude/codebase-map.md`.
- For SimRL work: `source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh`. For psrl work: use this session's existing conda env (the one the strict editable install already lives in); do not create a new one.
- `srl/workload/agentic.py` (`AgenticGroup`/`AgenticTrajectory`/`ToolTurn`/`write_agentic_trace`/`read_agentic_trace`/`AgenticWorkload`) is reused unmodified throughout. No task in this plan edits that file.
- Scope is SWE-gym only. No other psrl-supported agentic benchmark, no parametric/synthetic agentic source, no regeneration of the existing 17,352-trajectory legacy corpus, and no parser for that legacy `.txt` corpus: it predates Task 1's instrumentation and has no per-turn `tool_latency` at all, which does not serve this feature's goal of precise measurement. If a future need for that corpus's token/turn-count statistics arises, that is a separate follow-up, not part of this plan.

---

### Task 1: psrl — real per-turn tool latency, recorded and joinable to `rollout.jsonl`

**Files:**
- Modify: `psrl/workers/gen/session_router.py` (the `SessionState` dataclass and `SessionRouter.session_chat_completions`)
- Modify: `psrl/utils/rollout/turn_output_writer.py` (`TurnOutputWriter.write_turn`)
- Modify: `psrl/workers/agent_loop/loops/mini_swe_agent_loop_v1.py` (`MiniSWEAgentLoopV1.run`)
- Test: `tests/tito/test_session_router.py` (new test function)

**Context:**

Every agent loop's chat-completion calls for one episode pass through `SessionRouter.session_chat_completions`, a FastAPI handler proxying to the real model server. It already tracks, per session, a `SessionState` with `inflight`/`trajectory_turns`. A companion `TurnOutputWriter` (enabled via `psrl.agentic_rl.turn_output.enable=True`, already a real working config knob used by the precedent script `examples/sciaccel_rl/batch_rollout_qwen35_4b.sh`) writes one JSON record per turn to `<turn_output.dir>/{session_id}.jsonl`. Today that record holds only the raw request/response bodies, no timing.

The wall-clock gap between the end of one turn's response and the start of the next turn's request, for the same session and trajectory, *is* the real tool-call latency: nothing happens in that window except the agent executing its tool/sandbox call. This task measures and records that gap, then closes one more gap: `rollout.jsonl` (built by `psrl/batch_rollout/record.py`, unmodified by this task since it already passes `TokenOutput.extra_fields` through verbatim) has no field linking a trajectory's `uid` back to the TITO `session_id` whose turn file holds this new data. `MiniSWEAgentLoopV1.run` already holds `session_id` in scope, so it stamps it onto the output before returning.

**Interfaces:**
- Produces: `TurnOutputWriter.write_turn(..., tool_latency_s: float | None = None)`. When not `None`, the written JSON record gains a `"tool_latency_s"` float key.
- Produces: every `MiniSWEAgentLoopV1`-produced `TokenOutput.extra_fields["tito_session_id"]`, a string, present whenever the episode created a session.
- Produces (for Task 3): `rollout.jsonl` records whose `extra_fields.tito_session_id` names a file at `<turn_output.dir>/{tito_session_id}.jsonl`, one JSON line per turn, each carrying `request`/`response` (parsed JSON when it decodes, per `TurnOutputWriter`'s existing `_decode_body`) and, from the second turn on, `tool_latency_s`.

- [ ] **Step 1: Write the failing test**

Add `import asyncio` to the top of `tests/tito/test_session_router.py` (it currently starts with `import json`), then append this test at the end of the file:

```python
@pytest.mark.asyncio
async def test_records_tool_latency_as_the_gap_between_turns(router, client, tmp_path):
    from psrl.utils.rollout.turn_output_writer import TurnOutputWriter

    router.turn_output_writer = TurnOutputWriter(output_dir=str(tmp_path), enable=True)

    await client.post("/sessions", headers={"x-request-id": "r1"})
    await client.post(
        "/sessions/test-sid-123/v1/chat/completions",
        json={"model": "m", "messages": []},
    )
    await asyncio.sleep(0.05)
    await client.post(
        "/sessions/test-sid-123/v1/chat/completions",
        json={"model": "m", "messages": []},
    )

    lines = (tmp_path / "test-sid-123.jsonl").read_text().splitlines()
    first, second = json.loads(lines[0]), json.loads(lines[1])
    assert first.get("tool_latency_s") is None
    assert second["tool_latency_s"] == pytest.approx(0.05, abs=0.03)
```

`test-sid-123` is the mock SMG's hardcoded session id (`mock_create` in this file always returns it), matching every other test in the file.

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd /apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl && python -m pytest tests/tito/test_session_router.py::test_records_tool_latency_as_the_gap_between_turns -v`
Expected: FAIL. `write_turn` does not accept a `tool_latency_s` argument yet, and no `.jsonl` file exists for this session yet either way (today's `session_chat_completions` never attaches a `turn_output_writer` by default, and `write_turn` has no latency field to assert on).

- [ ] **Step 3: Add `tool_latency_s` to `TurnOutputWriter.write_turn`**

In `psrl/utils/rollout/turn_output_writer.py`, change the signature and body:

```python
    def write_turn(
        self,
        session_id: str,
        turn: int,
        request_body: bytes,
        response_body: bytes | None = None,
        trajectory_id: int | None = None,
        status: int | None = None,
        tool_latency_s: float | None = None,
    ) -> None:
        """
        Append one turn record for `session_id`.

        Bodies are stored as parsed JSON when they decode cleanly, else as raw
        text, so a malformed or error response is still recorded rather than
        dropped. Never raises: an output failure must not fail the rollout.

        Args:
            session_id (str): TITO session ID that selects the output file.
            turn (int): Zero-based turn index within the session.
            request_body (bytes): Raw chat-completion request body.
            response_body (bytes | None): Raw upstream response body, if any.
            trajectory_id (int | None): Trajectory ID when the caller tracks one.
            status (int | None): Upstream HTTP status code.
            tool_latency_s (float | None): Wall-clock seconds since this
                trajectory's previous response, i.e. the real tool-call
                duration. `None` on a trajectory's first turn.
        """
        if not self.enable:
            return

        record: dict = {"turn": turn, "session_id": session_id}
        if trajectory_id is not None:
            record["trajectory_id"] = trajectory_id
        if status is not None:
            record["status"] = status
        if tool_latency_s is not None:
            record["tool_latency_s"] = tool_latency_s
        record["request"] = _decode_body(request_body)
        if self.include_response and response_body is not None:
            record["response"] = _decode_body(response_body)
```

(Only the signature and the new `if tool_latency_s is not None:` line are new; the rest of the method is unchanged.)

- [ ] **Step 4: Compute and pass the gap in `SessionRouter.session_chat_completions`**

In `psrl/workers/gen/session_router.py`, add `import time` to the top-level imports.

Add one field to `SessionState` (next to the existing `trajectory_turns`):

```python
    # Per-trajectory turn tracking: trajectory_id → current_turn
    trajectory_turns: dict[int, int] = field(default_factory=dict)
    # Per-trajectory wall-clock time this trajectory's last response was
    # returned, so the next request's arrival measures the real tool latency.
    last_response_at: dict[int, float] = field(default_factory=dict)
```

In `session_chat_completions`, extend the first locked block (the one reading routing state and bumping `inflight`) to also read the previous timestamp, and compute the gap right after it:

```python
        async with state.lock:
            if state.closing:
                return JSONResponse(status_code=409, content={"error": "session is closing"})
            session_headers = state.headers.copy()
            base_worker_id = state.base_worker_id
            target_dp_rank = state.target_dp_rank
            version_tag = state.version_tag
            pin_once_instance = state.pin_once_instance
            state.pin_once_instance = None
            state.inflight += 1
            state.drained.clear()
            _last_response_at = state.last_response_at.get(trajectory_id or 0)

        tool_latency_s = (time.time() - _last_response_at) if _last_response_at is not None else None
```

(`async with state.lock:` block ends at `state.drained.clear()` today; only the `_last_response_at = ...` line is added inside it, and the `tool_latency_s = ...` line is added right after, both before `headers = self.add_session_headers(...)`.)

Pass it into `write_turn`:

```python
            if self.turn_output_writer is not None:
                self.turn_output_writer.write_turn(
                    session_id=sid,
                    turn=turn_index,
                    request_body=body,
                    response_body=result.body if result is not None else None,
                    trajectory_id=trajectory_id,
                    status=result.status if result is not None else None,
                    tool_latency_s=tool_latency_s,
                )
```

And record this call's own response time inside the existing post-call locked block, right after the `inflight` decrement, so the *next* call's gap measures from here:

```python
            async with state.lock:
                state.inflight = max(0, state.inflight - 1)
                if state.inflight == 0:
                    state.drained.set()
                if result is not None:
                    state.last_response_at[trajectory_id or 0] = time.time()
                if result is not None and result.status < 400:
```

(Only the `if result is not None: state.last_response_at[...] = time.time()` block is new, inserted above the existing `if result is not None and result.status < 400:` line; everything below that line is unchanged. A failed response still counts as "returned" for timing purposes; only a total failure, `result is None`, leaves no new timestamp.)

- [ ] **Step 5: Run the test to verify it passes**

Run: `cd /apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl && python -m pytest tests/tito/test_session_router.py -v`
Expected: PASS, every test in the file (the new one plus all pre-existing ones, confirming no regression).

- [ ] **Step 6: Stamp the TITO session id onto the output**

In `psrl/workers/agent_loop/loops/mini_swe_agent_loop_v1.py`'s `MiniSWEAgentLoopV1.run`, change:

```python
            finalized = await agent_data.finalize_output()
            return (finalized, terminate_reason) if finalized is not None else (None, TerminateReason.ABORTED)
```

to:

```python
            finalized = await agent_data.finalize_output()
            if finalized is not None:
                outputs = finalized if isinstance(finalized, list) else [finalized]
                for out in outputs:
                    out.extra_fields["tito_session_id"] = session_id
            return (finalized, terminate_reason) if finalized is not None else (None, TerminateReason.ABORTED)
```

No existing test file covers `MiniSWEAgentLoopV1` (confirmed: no `tests/**/test_mini_swe_agent_loop*.py` exists), and the method's real dependencies (a Docker sandbox, mini-swe-agent, Ray) make a from-scratch mocked unit test disproportionate to a four-line change whose only new behavior is a dict assignment. This step is verified by Task 2's real run instead (its Step 3 checks `rollout.jsonl`'s `extra_fields.tito_session_id` directly).

- [ ] **Step 7: Leave the diff uncommitted**

```bash
cd /apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl
git status
git diff --stat
```

Confirm the three modified files and the one new/modified test file show up, and stop there: per this plan's Global Constraints, psrl changes stay as an uncommitted working-tree diff.

---

### Task 2: psrl — generate a real SWE-gym collection with the new per-turn data

**Files:**
- Create: `examples/mini_swe/batch_rollout_swe_gym.sh` (psrl repo)

**Context:**

`psrl.batch_rollout.main_batch_rollout` already drives the same agent loops training uses, with no training, reward, or eval. `examples/sciaccel_rl/batch_rollout_qwen35_4b.sh` is a complete, real, working precedent for invoking it against a served model. `examples/mini_swe/fsdp_qwen_4b_swe_gym.sh` has the SWE-gym-specific agent/data/model selection (served model path, the `mini_swe_agent` loop, `swebench_agent_config.yaml`, `swe_gym_subset_100/train.parquet`). This task combines them: the sciaccel script's batch_rollout invocation shape, with the SWE-gym script's data/agent/model selection, minus every training-only argument (FSDP, Ray multi-node training workers, NIXL, optimizer, actor/critic/algorithm config) that neither script needs for pure collection.

Depends on Task 1: collecting before Task 1 lands would produce turn files with no `tool_latency_s`.

**Interfaces:**
- Consumes: Task 1's `tool_latency_s` field and `tito_session_id` join key (both automatic once `psrl.agentic_rl.turn_output.enable=True` is set, which this script sets explicitly).
- Produces (for Task 3): `${OUTPUT_DIR}/rollout.jsonl` and `${OUTPUT_DIR}/session_turns/*.jsonl`.

- [ ] **Step 1: Write the script**

Create `examples/mini_swe/batch_rollout_swe_gym.sh`:

```bash
#!/usr/bin/env bash
# Collect SWE-gym rollouts from a served model, with no training, so the
# resulting rollout.jsonl + session_turns/*.jsonl carry real per-turn
# tool_latency_s (see psrl/workers/gen/session_router.py).
#
# Reuses the GRPO recipe's data, agent loop, and Harbor wiring unchanged.
# Every training argument is dropped: no optimizer, no reward, no FSDP.

set -xeuo pipefail

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export RAY_prestart_worker_first_driver=false
export RAY_memory_monitor_refresh_ms=0

export TMPDIR=${SWE_GYM_TMPDIR:-/tmp}
mkdir -p "${TMPDIR}"

PSRL_PATH=${PSRL_PATH:-$(python3 -c "import os, psrl; print(os.path.dirname(os.path.dirname(psrl.__file__)))")}

# --- Model and data ---

MODEL_NAME=${MODEL_NAME:-swe-gym-collect}
HF_MODEL_PATH=${HF_MODEL_PATH:-${PSRL_WORKSPACE:-}/models/Qwen3.5-4B}
train_files=${TRAIN_FILES:-${PSRL_PATH}/examples/mini_swe/data/swe_gym_subset_100/train.parquet}

SERVING_API_BASE=${SERVING_API_BASE:-}
SERVING_ENDPOINTS_FILE=${SERVING_ENDPOINTS_FILE:-}
API_KEY_ENV=${API_KEY_ENV:-}
if [[ -z "${SERVING_API_BASE}" && -z "${SERVING_ENDPOINTS_FILE}" ]]; then
    echo "ERROR: set SERVING_API_BASE (an OpenAI /v1 URL) or SERVING_ENDPOINTS_FILE." >&2
    exit 1
fi
if [[ ! -d "${HF_MODEL_PATH}" ]]; then
    echo "ERROR: model directory not found: ${HF_MODEL_PATH}" >&2
    exit 1
fi
if [[ ! -f "${train_files}" ]]; then
    echo "ERROR: parquet not found: ${train_files}" >&2
    exit 1
fi

# --- Run ---

run_name=${RUN_NAME:-swe_gym_collect}
OUTPUT_DIR=${OUTPUT_DIR:-${PSRL_PATH}/examples/mini_swe/rollouts/${run_name}}
mkdir -p "${OUTPUT_DIR}"

agent_loop_config_path=${PSRL_PATH}/examples/mini_swe/config/swebench_agent_config.yaml

max_prompt_length=2048
max_response_length=${MAX_RESPONSE_LENGTH:-30000}
max_model_len=$(( max_prompt_length + max_response_length ))
max_turns=${MAX_TURNS:-50}

# Trajectories per task. >1 samples the same task repeatedly, giving every
# AgenticGroup more than one AgenticTrajectory.
rollout_n=${ROLLOUT_N:-1}

AGENT_NODE_IPS=${AGENT_NODE_IPS:-}
if [ -n "${AGENT_NODE_IPS}" ]; then
    NUM_WORKERS=${NUM_WORKERS:-$(awk -F, '{print NF}' <<< "${AGENT_NODE_IPS}")}
else
    NUM_WORKERS=${NUM_WORKERS:-1}
fi
MAX_IN_FLIGHT=${MAX_IN_FLIGHT:-4}

PYTHONUNBUFFERED=1 python3 -m psrl.batch_rollout.main_batch_rollout \
    serving=openai_api \
    ${SERVING_API_BASE:+batch_rollout.serving.api_base_url=${SERVING_API_BASE}} \
    ${SERVING_ENDPOINTS_FILE:+batch_rollout.serving.endpoints_file=${SERVING_ENDPOINTS_FILE}} \
    ${API_KEY_ENV:+batch_rollout.serving.api_key_env=${API_KEY_ENV}} \
    batch_rollout.serving.model_name=${MODEL_NAME} \
    batch_rollout.output_dir=${OUTPUT_DIR} \
    batch_rollout.num_workers=${NUM_WORKERS} \
    batch_rollout.max_in_flight_per_worker=${MAX_IN_FLIGHT} \
    batch_rollout.resume=${RESUME:-True} \
    \
    psrl.logging_path=${OUTPUT_DIR}/logs \
    psrl.rollout_n=${rollout_n} \
    `# Required so Task 1's measurement actually runs and lands on disk.` \
    psrl.agentic_rl.turn_output.enable=True \
    psrl.agentic_rl.turn_output.dir=${OUTPUT_DIR}/session_turns \
    \
    gen_actor_rollout_ref.model.path=${HF_MODEL_PATH} \
    gen_actor_rollout_ref.rollout.max_model_len=${max_model_len} \
    gen_actor_rollout_ref.rollout.prompt_length=${max_prompt_length} \
    gen_actor_rollout_ref.rollout.response_length=${max_response_length} \
    gen_actor_rollout_ref.rollout.temperature=${TEMPERATURE:-1.0} \
    gen_actor_rollout_ref.rollout.top_p=${TOP_P:-1.0} \
    gen_actor_rollout_ref.rollout.top_k=-1 \
    gen_actor_rollout_ref.rollout.multi_turn.enable=True \
    gen_actor_rollout_ref.rollout.multi_turn.max_turns=${max_turns} \
    gen_actor_rollout_ref.rollout.agent.agent_loop_config_path=${agent_loop_config_path} \
    gen_actor_rollout_ref.rollout.agent.env.name=mini_swe_env \
    gen_actor_rollout_ref.rollout.agent.data.name=mini_swe_agent_data \
    gen_actor_rollout_ref.rollout.agent.num_workers=${NUM_WORKERS} \
    ${AGENT_NODE_IPS:+gen_actor_rollout_ref.rollout.agent.node_ips=[${AGENT_NODE_IPS}]} \
    \
    data.train_files=${train_files} \
    data.use_multi_dataset=False \
    data.train_batch_size=${BATCH_SIZE:-8} \
    data.train_max_samples=${MAX_SAMPLES:-20} \
    data.prompt_key=prompt \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=False \
    data.truncation=error \
    "$@" 2>&1 | tee -a "${OUTPUT_DIR}/${run_name}.log"
```

- [ ] **Step 2: Run it against a served model for a small sample**

This needs a model actually being served (e.g. `python -m psrl.eval.serve` pointed at the SWE-gym checkpoint, or any OpenAI-compatible endpoint); that server is an environment precondition this plan does not create. `data.train_max_samples=20` (the script's default) keeps the first run small:

```bash
cd /apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl
SERVING_API_BASE=http://127.0.0.1:8000/v1 bash examples/mini_swe/batch_rollout_swe_gym.sh
```

Expected: the script runs to completion (each SWE-gym episode can take minutes; stop it once a handful of episodes land if a full pass is not needed yet), producing `examples/mini_swe/rollouts/swe_gym_collect/rollout.jsonl` and a `session_turns/` directory with one `.jsonl` per episode's TITO session.

- [ ] **Step 3: Verify Task 1's data actually landed**

```bash
cd /apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl/examples/mini_swe/rollouts/swe_gym_collect
python3 -c "
import json
with open('rollout.jsonl') as fh:
    record = json.loads(fh.readline())
sid = record['extra_fields']['tito_session_id']
print('session id:', sid)
with open(f'session_turns/{sid}.jsonl') as fh:
    turns = [json.loads(line) for line in fh]
print('turns:', len(turns))
print('tool_latency_s values:', [t.get('tool_latency_s') for t in turns])
"
```
Expected: `tool_latency_s` is absent/`None` for the first turn and a small positive float (seconds, typically single digits to tens for a real sandbox round trip) for every later turn. If every later value is missing or exactly `0.0`, Task 1 did not land correctly; stop and recheck Task 1 before starting Task 3.

No commit step, per this plan's Global Constraints.

---

### Task 3: SimRL — parse psrl's SWE-gym collection into `AgenticWorkload`

**Files:**
- Create: `srl/workload/agentic_trace.py`
- Test: `tests/test_workload_agentic_trace.py`

**Context:**

This module is the bridge between Task 2's real collection and the already-existing `AgenticGroup`/`AgenticTrajectory`/`ToolTurn`/`write_agentic_trace` in `srl/workload/agentic.py` (unmodified by this task). It reads `session_turns/*.jsonl`, joined to `rollout.jsonl` by `extra_fields.tito_session_id`.

Every served response already carries an OpenAI-style `usage` block (`prompt_tokens`/`completion_tokens`/`total_tokens`: confirmed against both a real `rollout.jsonl` sample and `tests/batch_rollout/stub_server.py`'s mirrored response shape), so every `ToolTurn` field is exact arithmetic over consecutive turns, with no tokenizer involved:
- `next_gen_len` of turn *i* = that turn's `response.usage.completion_tokens`.
- `tool_tokens` before turn *i+1* = the context's prompt growth between the two turns = `turn[i+1].response.usage.prompt_tokens - (turn[i].response.usage.prompt_tokens + turn[i].response.usage.completion_tokens)`.
- `tool_latency` of turn *i* (as the *next* `ToolTurn`'s latency) = `turn[i+1].tool_latency_s`, Task 1's new field.
- `AgenticGroup.group_id` = `rollout.jsonl`'s `parent_id`; every `uid` sharing one `parent_id` becomes one `AgenticTrajectory` in that group (confirmed against `psrl/batch_rollout/record.py`: `parent_id = tu.get(batch, "parent_id")[0] if "parent_id" in batch else uid`, so Task 2's default `rollout_n=1` collection produces singleton groups of size 1, which `AgenticWorkload` accepts).

A `rollout.jsonl` record with no `extra_fields.tito_session_id` is a failure record (`psrl/batch_rollout/record.py`'s `build_failure_record` never sets `extra_fields` at all) or came from a non-mini-swe-agent loop; either way it has no turn data, and is skipped rather than raising.

**Interfaces:**
- Consumes: `srl.workload.agentic.AgenticGroup`, `AgenticTrajectory`, `ToolTurn`, `write_agentic_trace`, `read_agentic_trace` (unmodified, as already documented in `srl/workload/agentic.py`).
- Produces: `parse_batch_rollout(rollout_jsonl_path: str | Path, session_turns_dir: str | Path) -> list[AgenticGroup]`, `compute_agentic_stats(groups: list[AgenticGroup], n_bins: int = 20) -> dict[str, Any]`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_workload_agentic_trace.py`:

```python
"""Tests for parsing psrl's batch-rollout output into agentic trace data."""

from __future__ import annotations

import json

import pytest

from srl.workload.agentic_trace import compute_agentic_stats, parse_batch_rollout


def _usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _turn_record(turn: int, prompt_tokens: int, completion_tokens: int, tool_latency_s: float | None) -> dict:
    record = {
        "turn": turn,
        "session_id": "sess-0",
        "request": {"model": "m", "messages": []},
        "response": {
            "choices": [{"message": {"role": "assistant", "content": f"turn {turn}"}}],
            "usage": _usage(prompt_tokens, completion_tokens),
        },
    }
    if tool_latency_s is not None:
        record["tool_latency_s"] = tool_latency_s
    return record


def _write_session_turns(path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")


def _write_rollout(path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")


def test_two_turn_trajectory_recovers_exact_tool_tokens_and_latency(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 100, "extra_fields": {"tito_session_id": "sess-0"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    _write_session_turns(
        session_turns_dir / "sess-0.jsonl",
        [
            _turn_record(0, prompt_tokens=100, completion_tokens=20, tool_latency_s=None),
            # The tool injected 15 tokens: 135 - (100 + 20) = 15.
            _turn_record(1, prompt_tokens=135, completion_tokens=10, tool_latency_s=2.5),
        ],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    assert len(groups) == 1
    group = groups[0]
    assert group.group_id == 0
    assert group.prompt_len == 100
    assert len(group.trajectories) == 1
    trajectory = group.trajectories[0]
    assert trajectory.first_gen_len == 20
    assert len(trajectory.turns) == 1
    turn = trajectory.turns[0]
    assert turn.tool_tokens == 15
    assert turn.tool_latency == 2.5
    assert turn.next_gen_len == 10


def test_a_trajectory_with_no_further_turns_has_no_tool_turns(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-1"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    _write_session_turns(
        session_turns_dir / "sess-1.jsonl",
        [_turn_record(0, prompt_tokens=50, completion_tokens=8, tool_latency_s=None)],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    trajectory = groups[0].trajectories[0]
    assert trajectory.first_gen_len == 8
    assert trajectory.turns == ()


def test_multiple_uids_sharing_a_parent_id_become_one_group(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [
            {"uid": uid, "parent_id": 0, "prompt_len": 50, "extra_fields": {"tito_session_id": f"sess-{uid}"}}
            for uid in (0, 1)
        ],
    )
    session_turns_dir = tmp_path / "session_turns"
    for uid in (0, 1):
        _write_session_turns(
            session_turns_dir / f"sess-{uid}.jsonl",
            [_turn_record(0, prompt_tokens=50, completion_tokens=8 + uid, tool_latency_s=None)],
        )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    assert len(groups) == 1
    assert len(groups[0].trajectories) == 2
    assert {t.first_gen_len for t in groups[0].trajectories} == {8, 9}


def test_a_failure_record_with_no_session_id_is_skipped(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [
            {"uid": 0, "parent_id": 0, "terminate_reason": "rollout_error", "successful": False},
            {"uid": 1, "parent_id": 1, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-1"}},
        ],
    )
    session_turns_dir = tmp_path / "session_turns"
    _write_session_turns(
        session_turns_dir / "sess-1.jsonl",
        [_turn_record(0, prompt_tokens=50, completion_tokens=8, tool_latency_s=None)],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    assert len(groups) == 1
    assert groups[0].group_id == 1


def test_compute_agentic_stats_summarizes_turn_counts_and_latency():
    from srl.workload.agentic import AgenticGroup, AgenticTrajectory, ToolTurn

    groups = [
        AgenticGroup(
            group_id=0,
            prompt_len=100,
            trajectories=(
                AgenticTrajectory(
                    first_gen_len=20,
                    turns=(ToolTurn(tool_tokens=15, tool_latency=2.5, next_gen_len=10),),
                ),
            ),
        ),
    ]
    stats = compute_agentic_stats(groups)
    assert stats["n_groups"] == 1
    assert stats["n_trajectories"] == 1
    assert stats["turns_per_trajectory"]["mean"] == 1.0
    assert stats["tool_latency"]["mean"] == pytest.approx(2.5)


def test_compute_agentic_stats_handles_no_multi_turn_trajectories():
    from srl.workload.agentic import AgenticGroup, AgenticTrajectory

    groups = [AgenticGroup(group_id=0, prompt_len=100, trajectories=(AgenticTrajectory(first_gen_len=20),))]
    stats = compute_agentic_stats(groups)
    assert stats["tool_latency"] == {}
    assert stats["tool_tokens"] == {}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd /apdcephfs_zwfy/share_303760348/lhy/SimRL && source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh && python -m pytest tests/test_workload_agentic_trace.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'srl.workload.agentic_trace'`.

- [ ] **Step 3: Implement the module**

Create `srl/workload/agentic_trace.py`:

```python
"""Parse psrl's batch-rollout output into agentic trace data.

Mirrors `srl/workload/trace.py`'s role for the non-agentic case: this module
is the bridge between a real collection and the already-existing
`AgenticGroup`/`AgenticTrajectory`/`ToolTurn` dataclasses and trace I/O in
`srl/workload/agentic.py`, which this module never modifies.

The source is `session_turns/*.jsonl` (one file per TITO session, written by
psrl's `TurnOutputWriter` when `psrl.agentic_rl.turn_output.enable` is set),
joined to `rollout.jsonl` by `extra_fields.tito_session_id`. Every served
response carries an OpenAI-style `usage` block, so every `ToolTurn` field is
exact arithmetic over consecutive turns, with no tokenizer involved:

    next_gen_len(turn i)    = turn[i].response.usage.completion_tokens
    tool_tokens(before i+1) = turn[i+1].response.usage.prompt_tokens
                               - (turn[i].response.usage.prompt_tokens
                                  + turn[i].response.usage.completion_tokens)
    tool_latency(before i+1) = turn[i+1].tool_latency_s
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from srl.workload.agentic import AgenticGroup, AgenticTrajectory, ToolTurn


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _trajectory_from_turns(turns: list[dict[str, Any]]) -> AgenticTrajectory:
    turns = sorted(turns, key=lambda t: t["turn"])
    first_usage = turns[0]["response"]["usage"]
    tool_turns = []
    for i in range(len(turns) - 1):
        usage_i = turns[i]["response"]["usage"]
        usage_next = turns[i + 1]["response"]["usage"]
        tool_tokens = usage_next["prompt_tokens"] - (usage_i["prompt_tokens"] + usage_i["completion_tokens"])
        tool_turns.append(
            ToolTurn(
                tool_tokens=tool_tokens,
                tool_latency=turns[i + 1]["tool_latency_s"],
                next_gen_len=usage_next["completion_tokens"],
            )
        )
    return AgenticTrajectory(first_gen_len=first_usage["completion_tokens"], turns=tuple(tool_turns))


def parse_batch_rollout(rollout_jsonl_path: str | Path, session_turns_dir: str | Path) -> list[AgenticGroup]:
    """
    Parse one batch-rollout collection into agentic trace groups.

    Args:
        rollout_jsonl_path (str | Path): `rollout.jsonl` written by
            `psrl.batch_rollout.main_batch_rollout`.
        session_turns_dir (str | Path): Directory of `{session_id}.jsonl`
            turn files written by psrl's `TurnOutputWriter`.

    Returns:
        list[AgenticGroup]: One group per distinct `parent_id`, each holding
        one `AgenticTrajectory` per `uid` that shares it, ordered by `uid`.
        Records with no `extra_fields.tito_session_id` (failures, or a
        non-mini-swe-agent loop) are skipped.
    """
    session_turns_dir = Path(session_turns_dir)
    by_parent: dict[int, list[tuple[int, AgenticTrajectory]]] = {}
    prompt_len_by_parent: dict[int, int] = {}

    for record in _read_jsonl(rollout_jsonl_path):
        session_id = record.get("extra_fields", {}).get("tito_session_id")
        if session_id is None:
            continue
        turns = _read_jsonl(session_turns_dir / f"{session_id}.jsonl")
        trajectory = _trajectory_from_turns(turns)

        parent_id = record["parent_id"]
        by_parent.setdefault(parent_id, []).append((record["uid"], trajectory))
        prompt_len_by_parent[parent_id] = record["prompt_len"]

    groups = []
    for parent_id in sorted(by_parent):
        trajectories = [traj for _, traj in sorted(by_parent[parent_id], key=lambda pair: pair[0])]
        groups.append(
            AgenticGroup(
                group_id=parent_id,
                prompt_len=prompt_len_by_parent[parent_id],
                trajectories=tuple(trajectories),
            )
        )
    return groups


def _stats(values: list[float], n_bins: int = 20) -> dict[str, Any]:
    """Summary statistics and a histogram, empty-safe for an empty series."""
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    counts, bin_edges = np.histogram(array, bins=n_bins)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "min": float(array.min()),
        "max": float(array.max()),
        "histogram": {
            "bin_edges": [float(edge) for edge in bin_edges],
            "counts": [int(count) for count in counts],
        },
    }


def compute_agentic_stats(groups: list[AgenticGroup], n_bins: int = 20) -> dict[str, Any]:
    """
    Summarize turn counts and per-turn fields across an agentic group set.

    Args:
        groups (list[AgenticGroup]): Groups to summarize.
        n_bins (int): Histogram bins per dimension.

    Returns:
        dict[str, Any]: `n_groups`, `n_trajectories`, `turns_per_trajectory`,
        and `tool_tokens`/`tool_latency`/`next_gen_len` stat blocks. The
        latter three are `{}` when no trajectory in `groups` has any turns.
    """
    trajectories = [t for group in groups for t in group.trajectories]
    turn_counts = [float(len(t.turns)) for t in trajectories]
    tool_tokens = [float(turn.tool_tokens) for t in trajectories for turn in t.turns]
    tool_latency = [turn.tool_latency for t in trajectories for turn in t.turns]
    next_gen_len = [float(turn.next_gen_len) for t in trajectories for turn in t.turns]

    return {
        "n_groups": len(groups),
        "n_trajectories": len(trajectories),
        "turns_per_trajectory": _stats(turn_counts, n_bins=n_bins),
        "tool_tokens": _stats(tool_tokens, n_bins=n_bins),
        "tool_latency": _stats(tool_latency, n_bins=n_bins),
        "next_gen_len": _stats(next_gen_len, n_bins=n_bins),
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_workload_agentic_trace.py -v`
Expected: PASS, 6/6.

- [ ] **Step 5: Add the round-trip test through the existing trace writer**

Append to `tests/test_workload_agentic_trace.py`:

```python
def test_parsed_groups_round_trip_through_the_existing_trace_writer(tmp_path):
    from srl.workload.agentic import read_agentic_trace, write_agentic_trace

    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 100, "extra_fields": {"tito_session_id": "sess-0"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    _write_session_turns(
        session_turns_dir / "sess-0.jsonl",
        [
            _turn_record(0, prompt_tokens=100, completion_tokens=20, tool_latency_s=None),
            _turn_record(1, prompt_tokens=135, completion_tokens=10, tool_latency_s=2.5),
        ],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)
    stats = compute_agentic_stats(groups)
    trace_path = write_agentic_trace(groups, tmp_path / "agentic.jsonl", metadata={"stats": stats})
    back = read_agentic_trace(trace_path)

    assert back == groups
```

Run: `python -m pytest tests/test_workload_agentic_trace.py -v`
Expected: PASS, 7/7.

- [ ] **Step 6: Commit**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
git add srl/workload/agentic_trace.py tests/test_workload_agentic_trace.py
git commit -m "feat(workload): parse psrl batch-rollout output into agentic trace groups"
```

---

### Task 4: SimRL — CLI/Hydra wiring for `workload.source: agentic`

**Files:**
- Modify: `srl/cli/main.py` (`build_workload`, and the `SimConfig` construction call site)
- Create: `srl/config/defaults/workload/agentic_trace.yaml`
- Test: `tests/test_config.py` (new tests in `TestWorkloadSource`/`TestWorkloadConfigGroups`)

**Context:**

Mirrors the existing `distributions`/`trace` split exactly. `build_workload` currently only returns `GroupedWorkload`; this task adds a third branch returning `AgenticWorkload` (built from Task 3's output), and fixes the one caller (`srl/cli/main.py:520` and `:576`) so the result reaches `SimConfig.agentic_workload` instead of `SimConfig.workload` when it is one, matching `SimConfig.__post_init__`'s existing expectation (`srl/simulator/config.py:304-312`) that exactly one of the two is the active source.

Depends on Task 3 for the import; this task's own tests build a trace file directly via `write_agentic_trace`, not by re-running Tasks 1-2.

**Interfaces:**
- Consumes: `srl.workload.agentic.AgenticWorkload.from_trace` (existing, unmodified).
- Produces: `build_workload(cfg) -> GroupedWorkload | AgenticWorkload`; a new Hydra config group `workload=agentic_trace`.

- [ ] **Step 1: Write the failing unit tests**

Add to `tests/test_config.py`'s `TestWorkloadSource` class, after `test_unknown_source_is_rejected`:

```python
    def test_agentic_source_reads_groups(self, tmp_path):
        from srl.workload.agentic import (
            AgenticGroup,
            AgenticTrajectory,
            AgenticWorkload,
            ToolTurn,
            write_agentic_trace,
        )

        path = write_agentic_trace(
            [
                AgenticGroup(
                    group_id=0,
                    prompt_len=100,
                    trajectories=(
                        AgenticTrajectory(first_gen_len=11),
                        AgenticTrajectory(
                            first_gen_len=12,
                            turns=(ToolTurn(tool_tokens=3, tool_latency=1.5, next_gen_len=9),),
                        ),
                    ),
                ),
            ],
            tmp_path / "agentic.jsonl",
            metadata={},
        )
        cfg = OmegaConf.create({"source": "agentic", "trace": {"path": str(path), "n_groups": 0}})
        workload = build_workload(cfg)
        assert isinstance(workload, AgenticWorkload)
        assert workload.group_size == 2
        assert workload.n_requests == 2

    def test_agentic_source_requires_a_path(self):
        cfg = OmegaConf.create({"source": "agentic", "trace": {"path": "", "n_groups": 0}})
        with pytest.raises(ValueError, match="workload.trace.path is required"):
            build_workload(cfg)
```

Add to `TestWorkloadConfigGroups`, after `test_dapo_trace_group_selects_the_trace_source`:

```python
    def test_agentic_trace_group_selects_the_agentic_source(self):
        from hydra import compose, initialize_config_dir

        from srl.config import register_configs

        register_configs()
        config_dir = str(Path(srl.config.__file__).parent / "defaults")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name="simulate", overrides=["workload=agentic_trace"])
        assert cfg.workload.source == "agentic"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd /apdcephfs_zwfy/share_303760348/lhy/SimRL && python -m pytest tests/test_config.py -k agentic -v`
Expected: `test_agentic_source_reads_groups` and `test_agentic_source_requires_a_path` FAIL with `ValueError: Unknown workload source: 'agentic'`. `test_agentic_trace_group_selects_the_agentic_source` FAILS because `workload=agentic_trace` does not resolve to a config group yet.

- [ ] **Step 3: Add the `agentic` branch to `build_workload`**

In `srl/cli/main.py`, add to the existing `from ..workload...` import block:

```python
from ..workload.agentic import AgenticWorkload
```

Change `build_workload`:

```python
def build_workload(cfg: DictConfig) -> GroupedWorkload | AgenticWorkload:
    """Build the simulator's workload source from config."""
    source = cfg.get("source", "distributions")
    if source == "distributions":
        return GroupedWorkload.from_lengths(
            build_distribution(cfg.prompt),
            build_distribution(cfg.output),
        )
    if source == "trace":
        trace = cfg.trace
        path = trace.get("path", "")
        if not path:
            raise ValueError("workload.trace.path is required when workload.source is trace.")
        return GroupedWorkload.from_trace(path, n_groups=trace.get("n_groups", 0))
    if source == "agentic":
        trace = cfg.trace
        path = trace.get("path", "")
        if not path:
            raise ValueError("workload.trace.path is required when workload.source is trace.")
        return AgenticWorkload.from_trace(path, n_groups=trace.get("n_groups", 0))
    raise ValueError(f"Unknown workload source: {source!r}.")
```

The error message is deliberately identical to the `trace` branch's: the word `trace` there names the shared config block (`cfg.trace`), not the `source` value, so it reads correctly for `source=agentic` too, and matches `test_agentic_source_requires_a_path`'s `match="workload.trace.path is required"` and the pre-existing `test_trace_source_requires_a_path`'s exact precedent.

- [ ] **Step 4: Run the unit tests to verify they pass**

Run: `python -m pytest tests/test_config.py -k agentic -v`
Expected: `test_agentic_source_reads_groups` and `test_agentic_source_requires_a_path` PASS. `test_agentic_trace_group_selects_the_agentic_source` still FAILS (config group file not created yet).

- [ ] **Step 5: Add the Hydra config group file**

Create `srl/config/defaults/workload/agentic_trace.yaml`:

```yaml
# Multi-turn agentic workload read from a collected agentic trace.
# Collect one by running psrl's SWE-gym batch_rollout, then parsing it with
# srl.workload.agentic_trace.parse_batch_rollout.
source: agentic

trace:
  # Path to an agentic trace artifact (written by write_agentic_trace).
  path: ""

  # Cap on groups read from the trace. 0 = all groups.
  n_groups: 0
```

- [ ] **Step 6: Run the full config test file to verify no regression**

Run: `python -m pytest tests/test_config.py -v`
Expected: PASS, including the new `test_agentic_trace_group_selects_the_agentic_source` and every pre-existing test in the file.

- [ ] **Step 7: Fix the one caller so an `AgenticWorkload` reaches `SimConfig.agentic_workload`**

In `srl/cli/main.py`, change:

```python
    workload = build_workload(cfg.workload)
    # None adopts the workload's own arity. An explicit value is checked against
    # it by SimConfig, so a run against the wrong trace fails loudly.
    group_size = job.group_size if job.group_size is not None else workload.group_size
```

to:

```python
    workload = build_workload(cfg.workload)
    # An AgenticWorkload is passed through agentic_workload instead, leaving
    # `workload` at SimConfig's own default; SimConfig.__post_init__ already
    # expects exactly one of the two to be the active source.
    workload_kwargs = (
        {"agentic_workload": workload} if isinstance(workload, AgenticWorkload) else {"workload": workload}
    )
    # None adopts the workload's own arity. An explicit value is checked against
    # it by SimConfig, so a run against the wrong trace fails loudly.
    group_size = job.group_size if job.group_size is not None else workload.group_size
```

Then, inside the `SimConfig(...)` call (around line 576), change the single line `workload=workload,` to `**workload_kwargs,`.

- [ ] **Step 8: Verify with an end-to-end simulate run**

Task 2 needs a live served model, so this smoke check uses a small hand-written trace instead:

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
python3 -c "
from srl.workload.agentic import AgenticGroup, AgenticTrajectory, ToolTurn, write_agentic_trace
groups = [
    AgenticGroup(group_id=i, prompt_len=100, trajectories=(
        AgenticTrajectory(first_gen_len=20, turns=(ToolTurn(tool_tokens=10, tool_latency=1.0, next_gen_len=15),)),
        AgenticTrajectory(first_gen_len=18),
    ))
    for i in range(4)
]
write_agentic_trace(groups, '/tmp/agentic_smoke_trace.jsonl', metadata={})
"
python -m srl.cli.main workload=agentic_trace workload.trace.path=/tmp/agentic_smoke_trace.jsonl \
    job.n_versions=1 job.batch_size=2 job.group_size=2 output_dir=/tmp/agentic_cli_smoke
```
Expected: exit 0, and `/tmp/agentic_cli_smoke/logs/` contains telemetry, the same as any other `srl simulate` run; no `ValueError`/`TypeError` from the workload/config wiring.

- [ ] **Step 9: Commit**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
git add srl/cli/main.py srl/config/defaults/workload/agentic_trace.yaml tests/test_config.py
git commit -m "feat(cli): wire workload.source=agentic through to AgenticWorkload"
```

---

## Verification Summary

- **Task 1**: `tests/tito/test_session_router.py` (new + all pre-existing, no regression); real-run before/after diff deferred to Task 2's Step 3.
- **Task 2**: a real small SWE-gym collection with non-trivial `tool_latency_s` values from the second turn on.
- **Task 3**: `tests/test_workload_agentic_trace.py`, 7/7, including the failure-record skip and the round-trip through the existing `write_agentic_trace`/`read_agentic_trace`.
- **Task 4**: `tests/test_config.py`, full file, no regression; one end-to-end `srl simulate workload=agentic_trace` smoke run.
