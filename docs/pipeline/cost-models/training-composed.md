# Composed training cost (FSDP)

The fitted FSDP model ({doc}`/pipeline/cost-models/training-fsdp`) answers only for cells that were
profiled end to end, one measurement per mesh and switch combination. `training_cost=composed`
instead builds one training step as a graph of kernel nodes and prices it from the measured kernel
tables, so a configuration that was never profiled is answered as long as its kernel shapes are
covered. Peak memory comes from the analytic live-set terms rather than a fitted curve.

## Prerequisites

```bash
bash examples/profile/kernel/profile_qwen35_4b.sh all
```

That writes the `kernel/` tree, runs the interpolation gate and fits the floors. The model needs
the **trainable** families, not only the rollout ones: `gemm`, `attention_hf`, `elementwise_hf`,
`gdn_training_forward`/`gdn_training_backward` for a hybrid model, `collective` (NCCL), and
`optimizer`.

## Configuration

```yaml
defaults:
  - training_cost: composed

training_cost:
  name: composed
  kernel_table_root: outputs/profile/qwen35_4b/kernel_tp1/kernel
  gpu: H20
  model_path: $MODEL_PATH
  parallelism:
    tp: 1
    dp: 8
  schedule: fsdp
  replicate_size: 1
  packing: thd
  activation_recompute: full
  sequence_parallel: 4
  gdn_impl: eager
  optimizer_offload: true
  reshard_after_forward: true
  batching_mode: packed_no_pad
  parameter_dtype: bf16
  gradient_dtype: fp32
  optimizer_state_dtype: fp32
```

| field | meaning |
|---|---|
| `kernel_table_root` | `.../kernel_tp1/kernel`, the `{gpu}/{family}/{backend}/{version}/` tree |
| `gpu` | slug of the measured tables, `H20` here |
| `model_path` | HuggingFace checkpoint whose config describes the shapes; weights are not read |
| `replicate_size` | HSDP: parameters are sharded across `dp // replicate_size` ranks and replicated across groups |
| `packing` | `thd` (packed, the trainer's `use_remove_padding`) or `bshd` |
| `activation_recompute` | `full` replays every block's forward; the memory model covers `full` only |
| `sequence_parallel` | Ulysses degree; must divide the shard group |
| `gdn_impl` | `fla` (fused kernel) or `eager` (transformers' torch fallback). The memory half prices `fla`'s peak with a measured count of live intermediates (12) rather than one per layer |
| `optimizer_offload` | `CPUOffloadPolicy`, which runs the optimizer on the host |
| `reshard_after_forward` | free each block after its forward, so backward gathers it again |
| `batching_mode` | how real trajectory lengths become microbatches; `packed_no_pad` matches a packed trainer |
| `interpolate_gemm_token_axis` | price a weight-gradient GEMM whose token count was not swept, by interpolating between the nearest measured slices; off by default |
| `host_calibration_path` | JSON with this host's GDN dispatch stall and offloaded-optimizer coefficient. Empty uses the in-code defaults, which describe the host they were measured on |

## What it prices

Latency is the critical path of a stream graph: per block, a parameter all-gather on the
communication stream, its kernels on the compute stream, and a gradient reduce-scatter back; HSDP
adds the replica all-reduce; Ulysses adds an all-to-all pair around every attention pass. Overlap
is derived from the dependency graph, so a term hidden behind compute contributes zero and the
attribution terms sum to the prediction. The eager GDN path adds its measured host-dispatch idle,
which scales with recurrence chunks rather than tokens.

Memory is the sum of five live-set terms: the device-resident shard, the checkpointed hidden and
intermediate tensors (one each per block), one full output-head weight copy, the unsharded gradient
reduction buffers, and one 512-token fused-loss chunk.

## Accuracy

See {doc}`/reference/validation`. On the deployment-shaped cells the graph scores 3.2% MRE over the
twelve Qwen3.5-4B THD records, and the memory model 3.6% over the same twelve with every error
positive.

## Host calibration

The kernel and collective tables transfer between H20 nodes unchanged; the GDN dispatch stall
and the offloaded optimizer's host step do not. The same 4x4096 cell measured 26.9 s and
48.3 s on two hosts with identical collective occupancy and identical isolated kernels. A
`host_calibration_path` file carries one host's measured coefficients and the evidence that
produced them; it is the only part of the composed model that must be re-measured per machine.

## Adding a model

Two sweeps are model-specific: `gemm` (the projection shapes come from the architecture) and
`gdn_training` for a hybrid model (the measured layer contains hidden-sized input and output
projections that its slice key does not name). The other families key things that do not
change with the model: `attention_hf` keys the head geometry, and `collective`, `elementwise`,
`elementwise_hf` and `optimizer` key hardware, element counts or shard sizes. Their tables can
be copied between models whose slice keys match, which is how Qwen3.5-9B was added: one gemm
sweep and one GDN sweep, then floors. Its composed prediction scored 5.0% over two unseen
end-to-end cells, and its analytic memory 5.5% (see {doc}`/reference/validation`).

Qwen3.8-27B needs three sweeps, because its head geometry (24 query, 4 KV heads of 256) is not
the 4B's: `gemm`, `attention_hf`, and `gdn_training`. Measure them on a card with nothing else
running. The first 27B sweep shared the card with another tenant and its GDN backward rows came
out 2.2x the isolated layer (forward 1.6x); a clean re-measure reproduced the standalone probe
to 0.2% and replaced the tables, whose superseded copy is under `kernel_tp1_contaminated/`.
**An inflated table can still score well by accident**: against the contaminated tables the two
27B cells read -3.9% and +25%, against the clean ones -28% and -14%. Check a suspicious row
against a standalone layer before trusting either number.

The 27B also runs in an execution mode the 4B calibration never exercised. Its master copy is
27.8B parameters at fp32 (111 GB), which cannot be materialized on a 95 GB card, so the launcher
builds it on the meta device, shards it, and materializes the shards on the host; with
`CPUOffloadPolicy` every parameter then stays on the host and each step stages the blocks to the
card. That staging is not in the model, and the two cells above underpredict by 14-28%. The
optimizer is not the gap: isolated CPU Adam at the 27B shard size measures 1.7e-9 s/parameter
against the model's 3.4e-9 coefficient. Using shard 8 without offloading instead keeps the
shards on the card (static pool 48.77 GiB) and lands within 8.8%, so the staging is the whole
residual of the offloaded cells.

## Limits

- The memory model covers the packed THD layout, the fused loss and full recompute, and refuses
  the others. It predicts allocated bytes and not reserved bytes. The `fla` peak's live
  intermediate count is a snapshot calibration.
- A kernel shape outside the tables raises `KernelCoverageError` naming the family and slice. It
  does not fall back to a fitted model; select `training_cost=fsdp` explicitly if that is wanted.
- **GEMM token counts must be measured.** A weight-gradient GEMM's shape depends on the
  microbatch's token count, and the table keys that count as a slice column, so a ragged batch
  whose count was never swept raises a coverage error. The profiled grids cover the deployment's
  shapes (powers of two plus the packed microbatch sizes), not arbitrary lengths. Setting
  `interpolate_gemm_token_axis: true` prices a missing slice by interpolating linearly in the
  token axis between the nearest measured slices; it was measured at 6.0% MRE on the Qwen3.5-4B
  table (p90 19%, worst 83%). It is off by default: a size-axis interpolation is a model, and
  the sweep can cover the deployment's shapes instead.
- The GDN idle coefficients are calibrated for Qwen3.5-4B with this transformers version, and the
  padded layout's batch scaling is only partly captured.
- Qwen3.8-27B is priced but not validated to the 5% gate. In the calibrated mode (shard 8, no
  offload, static pool 48.77 GiB) one end-to-end cell scores -8.8% latency and +22.6% memory. In
  the fully-offloaded mode two cells score -28.3%/-13.7% and +179%/+154%: the analytic terms and
  the host calibration describe a model whose shard stays on the card, while a fully-offloaded
  27B keeps it on the host and stages it every step. The memory model also adds transient terms
  (head copies, reduction buffers) that do not coexist with the checkpoint peak; an allocator
  snapshot that covers a whole step is needed before those terms are changed.
