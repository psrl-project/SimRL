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
| `gdn_impl` | `fla` (fused kernel) or `eager` (transformers' torch fallback). The analytic memory half covers `eager` only; `fla` retains a different activation set and is refused |
| `optimizer_offload` | `CPUOffloadPolicy`, which runs the optimizer on the host |
| `reshard_after_forward` | free each block after its forward, so backward gathers it again |
| `batching_mode` | how real trajectory lengths become microbatches; `packed_no_pad` matches a packed trainer |
| `interpolate_gemm_token_axis` | price a weight-gradient GEMM whose token count was not swept, by interpolating between the nearest measured slices; off by default |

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

## Adding a model

Two sweeps are model-specific: `gemm` (the projection shapes come from the architecture) and
`gdn_training` for a hybrid model (the measured layer contains hidden-sized input and output
projections that its slice key does not name). The other families key things that do not
change with the model: `attention_hf` keys the head geometry, and `collective`, `elementwise`,
`elementwise_hf` and `optimizer` key hardware, element counts or shard sizes. Their tables can
be copied between models whose slice keys match, which is how Qwen3.5-9B was added: one gemm
sweep and one GDN sweep, then floors. Its composed prediction scored 5.0% over two unseen
end-to-end cells, and its analytic memory 5.5% (see {doc}`/reference/validation`).

## Limits

- The memory model covers the packed THD layout, the fused loss, full recompute and the eager GDN
  fallback only, and refuses the others; it predicts allocated bytes and not reserved bytes.
  Latency for the `fla` path is table-driven and scored 6.4% over two THD cells, but it cannot be
  selected until its memory terms are probed.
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
