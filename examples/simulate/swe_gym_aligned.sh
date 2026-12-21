#!/usr/bin/env bash
# Simulate the PSRL SWE-gym agentic run that SimRL is aligned against.
#
# Every number below is transcribed from the run being matched:
#   psrl/examples/mini_swe/fsdp_qwen_4b_swe_gym.sh
# The workload comes from that run's own `route_trace.log`, because the simulator
# must see the same trajectories the real engines did; the config comes from the
# launch script. The two files describe one system, so a knob moved there has to
# move here too.
#
# WHAT THIS RUN IS: Qwen3.5-4B, FSDP2 with Ulysses sequence parallelism (sp=4,
# fsdp_size=8 on one 8-GPU node), staleness=1, 16 prompts x 16 responses per
# step, up to 50 agentic turns per trajectory, 2048 prompt / 30000 response
# token budget. The log directory holds only FIVE complete training steps: a
# sixth begins and the run was killed inside it, so N_VERSIONS=5.
#
# AGREEMENT (2026-11-08, after eleven simulator corrections: KV capacity,
# container pool, training token accounting, GDN kernel backend, packing,
# recompute, the quadratic term's unit, the profiling harness's loss path plus
# the planner's packed layout, the instance clock skipping unexecuted work, the
# rollout cost model's mixed-step pricing, and the agentic trace extraction's
# two turn-reconstruction bugs). Five versions, 16 groups of 16.
#
# METHODOLOGY NOTE, read before trusting any number below: every occupancy
# figure must state (a) the exact time window and (b) whether it is
# time-weighted over the WHOLE window (including idle) or a conditional mean
# over only the samples where num_running_reqs > 0. A 2026-11-07 comparison
# mixed these without saying so and reported a false "-62.6%" occupancy
# collapse; see the project memory for that correction. The real window below
# is `MainRayTrainer.log`'s outer SWITCH-to-trainer-mode/SWITCH-to-rollout-mode
# bracket: 2026-10-21 10:24:45.496 UTC to 13:46:54.975 UTC (12,129.5 s),
# computed from `stats_r{0..3}_dp0.jsonl` restricted to that window.
#   span        10769 s vs 19171 s   (-43.8%; real window above is 12,129.5 s
#                                      train-only, excluding validation: -11.2%)
#   train/step   1831.9 s vs 1883.9 s (-2.8%)
#   recompute/st  166.6 s vs  202.6 s (-17.8%)
#   mixed step     64.4 ms (measured against a real production row within 8%)
#   busy fraction (time-weighted)     40.4% vs 43.8%        (-7.7%)
#   mean running, time-weighted incl. idle   2.39 vs 5.00   (-52.2%)
#   mean running, busy-samples-only          6.15 vs 11.50  (-46.6%)
#   mean KV,      time-weighted incl. idle   0.0101 vs 0.0224 (-55.1%)
#   mean KV,      busy-samples-only          0.0250 vs 0.0511 (-51.2%)
#   peak KV        0.084 vs 0.091    (-8.0%)
# The training step and the mixed-step rollout price remain well aligned (see
# the project memory for the direct real-data validation of the latter). The
# occupancy numbers above are WORSE than the previous entry's -29%/-38% --
# this is the expected, diagnosed consequence of fixing a real bug in the
# agentic trace extraction (`srl/telemetry/psrl_log.py`), not a regression.
# Two concrete extraction bugs were found and fixed, both verified against
# `route_trace.log` ground truth to a near-exact match (the reconstructed
# per-trajectory token total now lands within 0.6% of real at the median and
# EXACTLY on real's observed hard ceiling of 32,048 tokens at p90 and max,
# versus 41,524/62,418 before): (1) a negative context-delta boundary (the
# engine silently truncating a prompt near its length limit) was floored to 0
# without giving the dropped tokens back to the running reconstruction, which
# drifted upward over a trajectory's ~35 turns and tripped the simulator's own
# budget clip early; (2) SMG's reasoning-replay forking
# (`thinking_template=longest_traj`) logs more than one route/pop pair under
# the same request_id when it runs concurrent branches before keeping the most
# informative one, and the old pairing logic spliced an orphaned fork's pop
# into the kept chain as a spurious extra turn instead of discarding it.
# Fixing both means this script's trace is now measurably more accurate for
# what trains -- but accurate reconstruction also means a LIGHTER workload per
# trajectory (median 23 real turns, not the 34-35 the old, bug-inflated count
# implied), so the same training throughput now needs less simulated engine
# occupancy to sustain it, widening the occupancy gap rather than closing it.
#
# CORRECTION (2026-11-10): the 29.9% "discarded fork output" reported here for
# a day was NOT a fork. It was an extraction bug. SWE-gym tool calls in this run
# often return in under a second, so the next turn's `route` lands in the same
# second as the previous turn's `pop`; `build_trajectory` sorts ties
# route-before-pop, so that next route looked like a racing branch and both it
# and its pop were skipped. The skipped generation then showed up as a larger
# `tool_tokens` jump and its wall-clock as a longer `tool_latency`. Evidence
# from route_trace.log: zero rids ever have two routes sharing one
# `prompt_tokens` (a fork's signature), and 97.2% of the "discarded branches"
# are immediately followed by a prompt equal to their own total plus a median of
# 186 tool tokens. Pairing each route with the pop of identical `prompt_tokens`
# recovers 34.0 turns per trajectory; the shipped trace has 23.2, so a third of
# this run's real engine work is missing from the simulated workload. Repairing
# the pairing is the honest fix for the occupancy gap below and is deliberately
# deferred; modelling ghost requests would have replayed that work at the wrong
# times on top of a double count. The 7B run is unaffected (its tool latencies
# are longer, and its trace's 27.2 turns per trajectory match its own log).
#
# KERNEL-COMPOSED ROLLOUT (2026-11-08). `ROLLOUT_MODEL=composed` replaces the
# end-to-end psrl fit with a sum of measured kernel tables, so no rollout refit
# is needed per model or GPU. It now works for this hybrid architecture:
#   KERNEL_ROOT=outputs/profile/qwen35_4b/kernel_tp2/kernel GPU=h20 \
#     ROLLOUT_MODEL=composed bash examples/simulate/swe_gym_aligned.sh
# Tables come from `examples/profile/kernel/profile_qwen35_4b.sh` (TP=2, the
# deployment's generation degree). Against the fitted-psrl run on this same
# trace it reproduces every aggregate within a few percent: span 10,726 vs
# 10,769 s, busy 37.5% vs 40.4%, mean running (time-weighted) 2.08 vs 2.39,
# peak KV 0.087 vs 0.093, train and recompute identical (the training model is
# untouched).
# What the composed sum predicts is the engine's GPU time, and it does so to
# within 4%: model 19.9 / 64.4 / 254.2 ms against a real TP2 vLLM engine's
# measured kernel totals of 20.75 / 66.93 / 264.98 ms at 512 / 2048 / 8192
# tokens (no prefix, known prompt length). Per term at 512/2048/8192 the model
# gives GEMM 15.2/55.5/215.0 vs 14.9/55.2/213.8, GDN 2.9/3.7/10.5 vs
# 2.75/3.29/9.84 (device-timed in both phases, see below), attention
# 0.6/1.4/16.7 vs 0.4/1.3/16.1.
# The engine's own iteration is longer than its GPU time by about 6 ms per
# step (CPU scheduling plus the collective's wait for the slower rank), so
# model-vs-iteration is 0.75/0.88/0.94 at 512/2048/8192 -- a non-GPU term this
# model has never represented, and the largest relative gap for the small
# resumed prefills an agentic turn produces. Elementwise and conv are also not
# summed, deliberately: the engine fuses them, so charging the per-op table
# would double count.
# The GDN layers, which blocked hybrid kernel pricing, are priced from device
# time in both phases: inside a live forward GDN costs 2.74/3.27/9.81 ms,
# matching the model. Timing that op in isolation instead records its ~500 us
# host-side marshaling, which the engine overlaps with the step's GPU work.
#
# TENSOR-PARALLEL COLLECTIVES ARE PRICED PER PHASE. A decode step runs its
# all-reduces inside a FULL CUDA graph and pays only device work, so the
# profiler now writes a second table (`vllm_graph`) beside the eager one and
# `ComposedRollout` reads it for `phase == "decode"`. Measured on this model at
# TP=2, one 5 KB all-reduce costs 19-30 us eager against 6-9 us captured. With
# that in place the composed decode step tracks a real engine to within 0.2-7%
# across depths 1.8k-19k at batch 8.
#
# WHY THE END-TO-END FIT DISAGREES AT TP>1. The vLLM profile sweeps behind
# `outputs/cost/*/rollout_psrl.json` were collected with `--no-async-scheduling`,
# which is ~42% slower per decode step than vLLM's default (same engine, same
# batch and depth: 4.82 ms against 3.38 ms). psrl's launch script does not set
# that flag, so the deployment runs async. The fit therefore learned a slower
# engine than the one being simulated, and on clean async measurements it
# over-predicts decode by 38.5% while the composed sum lands at 0.991 of real.
# `serve.async_scheduling` now defaults to true in the profiler, and every baseline
# has since been re-collected under it (4B/8B TP2 and the 7B TP1 control), with the
# psrl artifacts refit from the new data. The sync-mode baselines and artifacts are
# kept under `outputs/profile/_sync_backup/` for the record.
#
# AFTER THE ASYNC REFIT the two modeling approaches agree on this run:
#   span        10,665 s (composed) vs 10,685 s (refit psrl)   -0.2%
#   busy                             34.5% vs 35.3%
#   mean running (time-weighted)     1.73  vs 1.79
#   peak KV                          0.078 vs 0.095
# and per step against the async baselines, composed/real median ratios are 0.97-1.08
# (4B TP2) and 0.93-1.10 (8B TP2). The 7B TP1 control still over-predicts decode by
# 12-23%: at TP=1 the per-step interval the async engine reports is shorter than the
# sum of its kernels, so a kernel composition cannot reproduce it without modelling
# the overlap. That is a TP=1 property, not a TP>1 one.
# Both runs remain far from the real window (busy 43.8%, mean running 5.00); the
# difference is the workload-level SMG fork discard documented above.
#
# On 260,407 real production iterations (the psrl probe's own scheduler log,
# 4 TP2 instances, real SWE-gym traffic) the composed model is at least as
# accurate as the end-to-end psrl fit, and clearly better on the phases that
# matter for agentic turns. Same workload reconstruction on both sides, decode
# context depth assumed 8000 tokens/request:
#   decode   composed MRE  9.4% (median ratio 0.93)  vs fit 10.9% (1.08)
#   mixed    composed MRE 23.9% (0.75)              vs fit 50.0% (1.18)
#   prefill  composed MRE 38.6% (0.60)              vs fit 35.6% (0.97)
# At an assumed depth of 16000 composed decode stays at 12.4% while the fit
# degrades to 28.1%, so the kernel sum is the more robust of the two. The
# prefill column is pessimistic for both: the probe records computed chunk
# tokens but not the KV prefix each resumed turn actually attends over, so the
# attention term is understated on both sides.
#
# Six corrections produced this. The first was a capacity bug: the KV probe
# measured 8,166 blocks of the engine's own 528-token page (a hybrid model pads
# its mamba pages to the attention page), and the simulator applied that count
# to its configured 16-token page, a 33x under-sized cache. The old run's KV
# saturation and 0.0 idle were that bug, not the workload; `resolve_kv_blocks`
# now carries the probed page size and the simulator adopts it. The second was
# the agent fleet's container pool: `max_parallel_tasks_per_worker` is 32 and
# the two agent nodes keep separate /tmp slot pools, so psrl runs at most 64
# trajectories at once. The route trace confirms the ceiling (train and
# validation episodes each peak at exactly 64, never above), and
# `rollout.max_active_trajectories=64` reproduces it. The router's
# `max_concurrent_seqs_per_instance` is not a substitute: it caps generating
# requests, so every finished turn frees the instance for the next queued
# request and the engines never idle.
#
# The third was the training token accounting. verl builds a `(dp=2, sp=4)`
# mesh from the 8 training ranks (`get_data_parallel_size() = world // sp` in
# `workers/engine/fsdp/transformer_impl.py`), packs each DP replica's full
# sequences at `max_token_len = ppo_max_token_len_per_gpu * sp = 128,192`
# (`workers/engine/utils.py`), and slices each sequence across the four SP
# ranks. A rank therefore processes `total_tokens / world_size` local tokens
# (~900k), which the run's own metrics confirm: `global_seqlen/balanced_*` is
# ~3.6M per replica. The simulator partitioned across dp=8 *and* divided by
# sp=4, charging total/32 (234k) -- four times too little -- and was also
# handed max_tokens_per_rank=32,048 instead of the product. Both are fixed:
# `FsdpLatencyModel._microbatches` partitions across `dp // sp`, and this
# script passes `TOKEN_BUDGET * TRAINING_SP`. Train/step went from 140 s to
# 542 s; recompute from 40 s to 154 s. The workload itself matches: the four
# trained versions hold 256 episodes and ~7.0-7.6M tokens each, which is what
# this simulator plans per step.
#
# The fourth was the GDN kernel backend. The real actor workers logged "The
# fast path is not available ... Falling back to torch implementation":
# `causal_conv1d`/`fla` were not importable in those processes, so the 24 GDN
# layers ran transformers' pure-torch conv/delta-rule. The profiler ran with
# both libraries present. On one H20 at 32,768 tokens (backbone only, full
# gradient checkpointing) the same fwd+bwd takes 11.4 s with fla and 67.4 s with
# the fallback -- 5.91x, 34.9 vs 22.3 GiB. `gdn_impl` is a discrete cell
# selector (`fla` | `eager`); the eager cell was profiled in three additive
# grids and the combined artifact holds both. Train/step went 542 -> 1,092 s.
#
# The fifth was the batch layout. The actor runs `use_remove_padding=True`: each
# rank packs its sequence slices into one row and the attention reads
# cu_seqlens, while every earlier FSDP profile record was padded (`packing:
# bshd`). Measured with the same model and eager GDN at 4 x 8192: padded 26.9 s,
# packed 64.9 s -- 2.41x on the backbone; the profiler's whole step is 1.72x
# because the head and FSDP plumbing dilute it. `packing` is a discrete cell
# selector (`thd` | `bshd`), default `thd` because that is what verl runs; the
# thd cell was profiled in 8 candidates. Train/step went 1,092 -> 2,260 s.
#
# The sixth was the recompute cost. `training_forward` prices the log-prob pass
# as 1/4 of the training step by FLOP ratio, but this backend's backward is far
# more expensive than that ratio assumes: the run measures the forward at 0.107
# of the actor step (202.6 s vs 1,883.9 s), so the old model returned 632 s.
# The FSDP launcher now times a no-grad forward-only loop in the same candidate
# process (four loops, first discarded, ~10% extra wall time), and the fit
# stores a `forward` component per cell. `training_forward_fitted` reads it:
# 3.4 s per 16k-token microbatch, 0.21 ms per local token, which matches the
# run's 6.7 s per 32k microbatch exactly. Recompute went 632 -> 210.6 s against
# the real 202.6 s (+3.9%). The FLOP-based model remains available.
#
# The seventh correction was the quadratic term's unit. `sum_squared_tokens` was
# summed over sequences, on the reasoning that attention does not cross a
# cu_seqlens boundary. The measurement says otherwise for a packed layout: the
# model body is handed ONE row per microbatch, and the eager GDN path reads that
# row as a single sequence. Four probes at matched packed-row length settle it:
# 2 x 8192 (row 16,384) 28.80 s vs 4 x 4096 (row 16,384) 28.27 s; 8 x 4096 (row
# 32,768) 72.14 s vs 4 x 8192 (row 32,768) 71.94 s. A per-sequence rule predicts
# a factor of two between the members of each pair. The feature is now
# sum-over-rows of (row length)^2, which is per-sequence under bshd and the
# packed total squared under thd. The thd cell went from MRE 8.1% (validation
# 10.3%, R-squared negative) to MRE 0.48% over 13 candidates spanning rows
# 8,192-65,536 and 2-8 sequences per row.
#
# The eighth correction was the profiling harness itself. Two paths did not
# match verl's trainer, and one planner rule did not match its packing:
#   * The harness gathered the sequence-parallel hidden states and ran the
#     248k-vocab head on the global sequence, so every rank projected sp times
#     the tokens the trainer projects. verl slices input_ids and labels to 1/sp
#     and gathers only the per-token log-probs. The harness now runs the head on
#     the rank's own tokens.
#   * The head is verl's fused PPO projection (`use_fused_kernels=True`): fp32
#     logits, a retained softmax, an entropy term, and a backward that recomputes
#     both. The harness reproduced it, so a forward and its backward pay what the
#     trainer pays (forward 5.95 -> 6.15 s per 32k row; step 69.4 -> 72.2 s).
#   * `MicrobatchPlanner` padded every microbatch to its longest member even
#     under `packing=thd`. The deployment runs `use_remove_padding=True`, so a
#     5 x 32k group costs its true sum, not the padded maximum. Fixing only this
#     moved train/step from +23.6% to +3.8%; the fused-head refit took the rest.
# The fit is now in-domain at 0.5% (validation 1.3%) over 13 candidates spanning
# packed rows 8,192-65,536 and 1-4 microbatches per step.
#
# The ninth correction was the instance clock. `advance_to` snapped `t_local`
# to the alignment target whenever the next step's estimate did not fit before
# it, so the interval passed without the step running. Tool returns align the
# fleet every fraction of a second, so an instance whose prefill step estimated
# longer than the gap never ran it: 8.9% of turns stalled for 800-2,000 s with a
# full waiting queue (14 waiting, 2 running, KV at 0.2%) while the instance's own
# clock advanced through them. The engines were stepping 37% of the time. The
# step now runs and the clock overshoots; both backends changed together and
# `examples/analysis/diff_backends.py` reports no divergence.
#
# What is left is the recompute pass, the unmodeled validation, and the span
# against the training loop. `recompute/step` is 16% low because the profiler's
# forward-only loop costs 5.8 s per 32k row against the trainer's 7.0 s
# log-prob pass; the difference is the engine's per-microbatch Python work
# (TensorDict slicing, index_select, output assembly), which no kernel profile
# charges. The 5,534 s of validation is still not simulated. The training loop
# is 16.7% shorter than the real one even though occupancy and per-token engine
# throughput now agree within 5%, which points at the workload's generated-token
# total rather than at the scheduler.
#
# THE LOG DIRECTORY IS POLLUTED. It was reused across runs on Oct 16, 17 and 21,
# so stale collector and worker logs sit beside the real run's. Three explicit
# selections are therefore required, and they are also the recipe for converting
# the real side for `srl-compare`:
#   * instances 0-3 only (the Oct 21 rollout engines; 4-7 were validation),
#   * TrainWorker_R[0-7] only (R8-R15 are Oct 17 leftovers),
#   * utc_offset_hours=8 explicitly (the inferred offset is 7.75 because the
#     last text line predates the last stats sample by ~21 minutes).
#
# WHAT IS NOT SIMULATED: the real run validates before training and every 5
# steps on four of the training node's GPUs. That wall-clock is absent from the
# simulation, so a span comparison includes a real cost the simulator never
# pays. Rollout and train-phase agreement are the numbers to trust first.
#
# The training step additionally carries the Ulysses GDN convolution-prefix
# exchange, which the profiling wrapper does not model; see
# `srl/profiler/adapters/fsdp/ulysses.py`.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

PSRL_LOG_DIR="${PSRL_LOG_DIR:-/apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl/examples/mini_swe/fsdp_psrl_log/GRPO-Qwen3.5-4B-swe_gym-fsdp2-staleness_1}"
# Exported, not merely set: `simulate.sh` reads MODEL_PATH from its own environment, and the
# composed rollout model needs the checkpoint to derive GEMM shapes and layer kinds.
export MODEL_PATH="${MODEL_PATH:-/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3.5-4B}"
TRACE="${TRACE:-${ROOT_DIR}/outputs/workload/swe_gym_aligned/agentic.jsonl}"
# psrl.rollout_n in the launch script.
export GROUP_SIZE="${GROUP_SIZE:-16}"

# The trace is the real run's own trajectories, parsed from route_trace.log.
# Groups outside the requested sibling count (validation's smaller rollout_n)
# are dropped by the extractor, so this cannot silently mix the two.
if [[ ! -f "${TRACE}" ]]; then
    if [[ ! -d "${PSRL_LOG_DIR}" ]]; then
        echo "Missing both the cached trace and the PSRL log directory." >&2
        echo "  trace:    ${TRACE}" >&2
        echo "  log dir:  ${PSRL_LOG_DIR}" >&2
        exit 1
    fi
    echo "Extracting the agentic workload trace from ${PSRL_LOG_DIR}..."
    python - "${PSRL_LOG_DIR}" "${TRACE}" "${GROUP_SIZE}" <<'PYTRACE'
import sys

from srl.telemetry.psrl_log import extract_agentic_workload_trace
from srl.workload.agentic import read_agentic_trace

path = extract_agentic_workload_trace(sys.argv[1], sys.argv[2], group_size=int(sys.argv[3]))
groups = read_agentic_trace(path)
if len(groups) < 20:
    raise SystemExit(
        f"Only {len(groups)} groups survived the group_size filter; the log dir or "
        "group_size is probably wrong."
    )
print(f"Wrote {path}: {len(groups)} groups of {sys.argv[3]}")
PYTRACE
fi

# --- transcribed from fsdp_qwen_4b_swe_gym.sh --------------------------------
# data.train_batch_size=16 prompts per step.
export BATCH_SIZE="${BATCH_SIZE:-16}"
# trainer.total_training_steps=200, but only five completed before the kill.
export N_VERSIONS="${N_VERSIONS:-5}"
# GEN_INSTANCES = (1 node * 8 GPUs) / (GEN_TP=2 * GEN_PP=1) = 4.
export N_INSTANCES="${N_INSTANCES:-4}"
export ROLLOUT_TP="${ROLLOUT_TP:-2}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
export MAX_OUTPUT_LENGTH="${MAX_OUTPUT_LENGTH:-30000}"
# rollout.max_num_batched_tokens = max_prompt_length + max_response_length.
export TOKEN_BUDGET="${TOKEN_BUDGET:-32048}"
# vLLM's own max_num_seqs, left at the engine default by the real script.
export MAX_CONCURRENCY="${MAX_CONCURRENCY:-1024}"
# psrl.rollout_coordination.routing_strategy.max_concurrent_seqs_per_instance.
# This is the router's cap, so it decides eligibility before a request is
# offered and a rejected request dwells in the router queue. The real run never
# reaches it: its episode count is bounded far below 40 per instance.
export ACTIVE_CAP="${ACTIVE_CAP:-40}"

# Docker containers the agent fleet runs at once: 32 per AgentLoopWorker
# (`sandbox_config.max_parallel_tasks_per_worker`) times two agent nodes
# (AGENT_LOOP_WORKERS, from AGENT_NODE_IPS). The slot lock lives in the node's
# own /tmp, so each node keeps an independent pool and the deployment ceiling
# is 64. The route trace confirms it: episodes peak at exactly 64 concurrent,
# for training groups and validation groups separately and together.
export MAX_ACTIVE_TRAJECTORIES="${MAX_ACTIVE_TRAJECTORIES:-64}"
# psrl.staleness=1.
export POLICY="${POLICY:-psrl}"
export POLICY_STALENESS="${POLICY_STALENESS:-1}"

# Training mesh: FSDP2 with fsdp_size=8 and Ulysses sequence parallel 4.
export TRAINING_BACKEND=fsdp
export TRAINING_DP="${TRAINING_DP:-8}"
export SHARD_SIZE="${SHARD_SIZE:-8}"
export REPLICATE_SIZE="${REPLICATE_SIZE:-1}"
export TRAINING_SP="${TRAINING_SP:-4}"
# use_dynamic_bsz=True with ppo_max_token_len_per_gpu=32048. verl packs with
# `max_token_len = ppo_max_token_len_per_gpu * sp_size`
# (`third_party/verl/verl/workers/engine/utils.py`), so the budget the cost model
# must be given is the product: a rank holds full sequences up to 128,192 tokens
# and Ulysses slices each one across the four SP ranks for the model body.
export BATCHING_MODE="${BATCHING_MODE:-token_budget}"
export MAX_TOKENS_PER_RANK="${MAX_TOKENS_PER_RANK:-$((TOKEN_BUDGET * TRAINING_SP))}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
export ACTIVATION_RECOMPUTE="${ACTIVATION_RECOMPUTE:-full}"
# The run's actor workers could not import causal_conv1d/fla and logged
# "The fast path is not available ... Falling back to torch implementation", so
# their GDN layers ran the pure-torch kernels. The artifact must hold that cell.
export TRAINING_GDN_IMPL="${TRAINING_GDN_IMPL:-eager}"
# The actor runs `use_remove_padding=True`: each rank packs its sequence slices
# into one row and the attention reads cu_seqlens. With the eager GDN backend the
# packed step is ~1.7x the padded one, so the artifact must hold the thd cell.
export TRAINING_PACKING="${TRAINING_PACKING:-thd}"
export TRAINING_ARTIFACT="${TRAINING_ARTIFACT:-${ROOT_DIR}/outputs/cost/qwen35_4b/training_fsdp.json}"

# The log-prob forward pass is priced from the artifact's measured forward-only
# component. The FLOP-derived fraction (training_forward) assumes the backward is
# twice the forward; this backend's is far more expensive, so the real forward is
# 0.107 of the actor step, not 0.25.
export RECOMPUTE_MODEL="${RECOMPUTE_MODEL:-training_forward_fitted}"

# Rollout cost from a vLLM profile at the deployment's TP degree.
export ROLLOUT_MODEL="${ROLLOUT_MODEL:-psrl}"
export ROLLOUT_ARTIFACT="${ROLLOUT_ARTIFACT:-${ROOT_DIR}/outputs/cost/qwen35_4b/rollout_psrl.json}"

# KV denominator measured by a real vLLM engine at the run's own TP and memory
# utilization (gen_actor_rollout_ref.rollout.gpu_memory_utilization=0.8).
export KV_MODEL_PATH="${KV_MODEL_PATH:-${MODEL_PATH}}"
export KV_GPU_MEMORY_UTILIZATION="${KV_GPU_MEMORY_UTILIZATION:-0.8}"
export MAMBA_CACHE_MODE="${MAMBA_CACHE_MODE:-auto}"

export WORKLOAD=agentic_trace
export OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/simulate/swe_gym_aligned}"

# Appended, not assigned: a caller studying one knob passes it in
# EXTRA_OVERRIDES, and overwriting here discards it silently.
# A training step here accumulates ~30 microbatches at the deployment's per-rank
# budget, past the profiled [1,4] grid. The fitted form is exactly linear in the
# microbatch count, and the artifact documents upward extrapolation of it as
# defensible (measured median error 7.7% at a 4x stretch on the 8B sweep). The
# sequences-per-microbatch feature is only a guard; real ragged batches pack more
# short sequences than the uniform profiling batch does, so it is permitted too.
export EXTRA_OVERRIDES="workload.trace.path=${TRACE} policy.staleness=${POLICY_STALENESS} telemetry.level=full rollout.max_concurrency=${MAX_CONCURRENCY} rollout.router.max_concurrent_seqs_per_instance=${ACTIVE_CAP} rollout.max_active_trajectories=${MAX_ACTIVE_TRAJECTORIES} training_cost.sequence_parallel=${TRAINING_SP} training_cost.gdn_impl=${TRAINING_GDN_IMPL} training_cost.packing=${TRAINING_PACKING} training_cost.optimizer_offload=true training_cost.extrapolate=[num_microbatches,sequences_per_microbatch] ${EXTRA_OVERRIDES:-}"

bash "${SCRIPT_DIR}/simulate.sh"
