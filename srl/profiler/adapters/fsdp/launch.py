"""Torchrun entry point that profiles one FSDP2 training candidate.

verl is not a dependency: it is absent from this environment and depending on it
would pull Ray and its whole worker tree into a simulator repository while pinning
the measurement to a verl version. The FSDP semantics that matter for cost modelling
are the mesh, the wrapping granularity, the mixed-precision policy, and the offload
policy, and all four are torch APIs applied directly here.

Imports the FSDP training APIs at call time, so this module must never be imported
from the adapter package namespace.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from torch.distributed.device_mesh import DeviceMesh

from .execute import OOM_EXIT_CODE

_DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def _torch_dtype(name: str):
    import torch

    resolved = _DTYPES.get(name.lower())
    if resolved is None:
        raise ValueError(f"Unsupported dtype {name!r}.")
    return getattr(torch, resolved)


def read_spec(path: Path) -> dict[str, Any]:
    """Read one launch spec, refusing a schema this module does not understand."""
    with path.open(encoding="utf-8") as handle:
        spec = json.load(handle)
    if spec.get("schema_version") != 1:
        raise ValueError(f"Unsupported launch spec schema in {path}.")
    return spec


def build_mesh(spec: dict[str, Any]) -> DeviceMesh:
    """
    Build the device mesh one candidate describes.

    A one-dimensional mesh is pure FSDP. A two-dimensional mesh is HSDP: parameters
    are sharded within a row and replicated across rows, which is why the dimension
    names are the ones `fully_shard` recognizes.
    """
    from torch.distributed.device_mesh import init_device_mesh

    replicate = int(spec["mesh"]["replicate_size"])
    shard = int(spec["mesh"]["shard_size"])
    if replicate == 1:
        return init_device_mesh("cuda", (shard,), mesh_dim_names=("dp_shard",))
    return init_device_mesh(
        "cuda", (replicate, shard), mesh_dim_names=("dp_replicate", "dp_shard")
    )


def observed_mesh(mesh: DeviceMesh) -> dict[str, int]:
    """
    Read the mesh that was actually built, rather than echoing the request.

    `record_topology` exists so the collector can reject a record attributed to the
    wrong topology. Feeding it the spec it came from would make that check
    tautological, so the sizes are read back off the `DeviceMesh` itself. A
    one-dimensional mesh has no replicate dimension, which is a replicate size of one.
    """
    names = mesh.mesh_dim_names or ()
    return {
        "replicate_size": mesh["dp_replicate"].size() if "dp_replicate" in names else 1,
        "shard_size": mesh["dp_shard"].size(),
    }


def decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """
    Return the decoder block list for either model shape.

    A text-only checkpoint keeps the blocks under `model.model.layers`; a
    multimodal checkpoint (Qwen3.5-VL style) nests its language backbone at
    `model.model.language_model.layers`. Wrapping the wrong module would shard
    parameters the forward never touches and leave the real blocks unsharded.
    """
    inner = getattr(model, "model", None)
    if inner is None:
        raise ValueError(f"{type(model).__name__} exposes no `model` attribute to walk.")
    layers = getattr(inner, "layers", None)
    if layers is None:
        text = getattr(inner, "language_model", None)
        layers = getattr(text, "layers", None)
    if layers is None:
        raise ValueError(
            f"Cannot locate the decoder block list under {type(model).__name__}; "
            "the FSDP wrapping would have no blocks to shard."
        )
    return layers


def build_model(spec: dict[str, Any], *, device: str | None = None) -> torch.nn.Module:
    """
    Construct the model from its HuggingFace config, with no weights loaded.

    Weights are irrelevant to a timing and memory measurement, and loading eight
    billion parameters per candidate would dominate the sweep. The architecture is
    what determines both, so the config alone is faithful.

    `device="meta"` constructs the same modules without allocating storage. A model whose
    master dtype cannot fit on one card has to be built this way, because FSDP can only
    shard storage that has not been allocated yet; the caller materializes the shards
    after `fully_shard`.

    A multimodal checkpoint names a ConditionalGeneration architecture whose outer
    config carries no `vocab_size` or `hidden_size`; the language backbone lives in
    its `text_config`. The real trainer builds that same conditional-generation
    class and optimizes the vision tower's parameters alongside the text ones, so
    the profiling launcher must build it too rather than the text-only class.

    Args:
        spec (dict[str, Any]): The launch spec.
        device (str | None): Default device for the constructed parameters, or `None`
            for torch's normal default.

    Returns:
        torch.nn.Module: The trainable model.
    """
    import torch

    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(spec["model_path"])
    override = spec.get("num_layers_override")
    text_config = getattr(config, "text_config", None)
    target_config = text_config if text_config is not None else config
    if override is not None:
        target_config.num_hidden_layers = int(override)
    # Caching is a decode-time concern and would only add allocator noise here.
    target_config.use_cache = False
    # A meta build still runs the constructor's `post_init`, which skips initialization
    # when the default device is meta; `materialize_model` re-runs it once storage exists.
    device_context = torch.device(device) if device is not None else nullcontext()
    # The module dtype is the master-weight dtype: the storage the optimizer operates on
    # and from which the static inventory is sized. AdamW inherits its moment dtype from
    # the parameter dtype it is handed: verified experimentally: a bf16 module produces
    # bf16 moments, an fp32 module produces fp32 moments. `MixedPrecisionPolicy.param_dtype`
    # (`compute_dtype`) governs only the all-gathered parameters used during forward/backward.
    # Those are transient and freed per block when `reshard_after_forward=True`, so they are
    # not part of the static pool at all. The analytic inventory (`16p/world_size`) was fitted
    # on a module built in fp32 (4p params + 4p grads + 8p Adam moments, all sharded), so
    # building in any other dtype would make the measured pool disagree with that formula.
    with device_context:
        if text_config is not None:
            architecture = (config.architectures or [None])[0]
            model_class = getattr(transformers, architecture or "", None)
            if model_class is None:
                raise ValueError(
                    f"The multimodal config names architecture {architecture!r}, which this "
                    "transformers build does not export at the top level."
                )
            model = model_class._from_config(
                config,
                dtype=_torch_dtype(spec["optimizer_state_dtype"]),
                attn_implementation=spec["attn_implementation"],
            )
        else:
            model = AutoModelForCausalLM.from_config(
                config,
                dtype=_torch_dtype(spec["optimizer_state_dtype"]),
                attn_implementation=spec["attn_implementation"],
            )
    if spec["gradient_checkpointing"]:
        # Non-reentrant checkpointing is what composes with FSDP2's per-layer hooks.
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    # Train mode is pinned, not assumed. HuggingFace gates recompute on `self.training`,
    # so a model left in eval turns gradient checkpointing into a silent no-op while the
    # candidate still claims it: measured here as 2351.8 MB against 5573.1 MB peak, a
    # 2.4x memory error that looks entirely plausible in the fitted model.
    model.train()
    return model


def needs_meta_build(parameter_count: int, element_size: int, free_bytes: int) -> bool:
    """Return whether the full master-dtype model cannot be materialized on the card."""
    return parameter_count * element_size > free_bytes


def build_model_for_sharding(
    spec: dict[str, Any], sp_group: Any, sequence_parallel: int
) -> tuple[torch.nn.Module, int]:
    """
    Build the model in the state FSDP can shard, with the GDN and loss patches applied.

    A master-dtype copy that fits on the card is built there and moved over, which is how
    every existing record was measured. One that does not fit is built on the meta device:
    FSDP can shard storage that was never allocated, and `materialize_model` allocates the
    local shards afterwards. Qwen3.5-27B is 27.8B parameters at fp32, 111 GB against a
    95 GB device, so the eager build died inside `.cuda()` before FSDP saw it, at the same
    point for every sequence length.

    Args:
        spec (dict[str, Any]): The launch spec.
        sp_group (Any): This rank's Ulysses group, or `None` without sequence parallel.
        sequence_parallel (int): The Ulysses degree.

    Returns:
        tuple[torch.nn.Module, int]: The model, on the device or still on meta, and its
            parameter count.

    Raises:
        ValueError: If a model that does not fit is requested without offloading, which
            could not materialize its shards on the card either.
    """
    import torch

    from .ulysses import enable_local_loss

    probe = build_model(spec, device="meta")
    parameter_count = sum(parameter.numel() for parameter in probe.parameters())
    element_size = torch.empty(
        (), dtype=_torch_dtype(spec["optimizer_state_dtype"])
    ).element_size()
    free_bytes, _ = torch.cuda.mem_get_info()
    fits = not needs_meta_build(parameter_count, element_size, free_bytes)
    if fits:
        del probe
        model = build_model(spec).cuda()
    else:
        # Without offloading the shards have to live on the card. The meta path still works
        # as long as one shard fits, because it materializes after `fully_shard`.
        shard_size = max(int(spec["mesh"].get("shard_size", 1)), 1)
        sharded_bytes = parameter_count * element_size / shard_size
        if not spec["optimizer_offload"] and sharded_bytes > free_bytes:
            raise ValueError(
                f"{parameter_count} parameters at {spec['optimizer_state_dtype']} do not fit "
                f"on this device ({free_bytes} bytes free) whole, and even a shard of "
                f"{sharded_bytes} bytes does not; enable optimizer_offload or use a larger mesh."
            )
        model = probe
    apply_gdn_impl(model, str(spec.get("gdn_impl", "fla")))
    # The trainer's head path is the fused local projection whether or not the run
    # shards the sequence, so the harness uses it unconditionally: a cell must not
    # silently depend on which loss the harness happened to install.
    enable_local_loss(model, sp_group, sequence_parallel)
    return model, parameter_count


def model_is_meta(model: torch.nn.Module) -> bool:
    """Return whether the model's parameters still have no storage."""
    return next(model.parameters()).device.type == "meta"


def materialize_model(
    model: torch.nn.Module, spec: dict[str, Any], *, compute_device: str = "cuda"
) -> None:
    """
    Allocate storage for an FSDP-sharded meta build and initialize its values.

    FSDP2 shards DTensors that have no storage; the shards are materialized by
    `to_empty`, which allocates only the local shard rather than the full parameter.
    With `CPUOffloadPolicy` the shards must land on the host, because FSDP validates
    that placement at the first forward and all-gathers them from there.

    Buffers are not managed by FSDP's offload policy and take no part in the
    all-gather, so they always go on the compute device: a meta build otherwise leaves
    the rotary frequencies on the host while the parameters compute on the card, which
    is a device mismatch in the first `bmm`. Their values are recomputed rather than
    copied, because a meta build never computed them.

    Values do not affect kernel timing, but they must be finite: an uninitialized
    allocator region can hold NaN, and a NaN path is not a kernel-cost measurement.

    Args:
        model (torch.nn.Module): A model already passed through `fully_shard`.
        spec (dict[str, Any]): The launch spec, read for the offload policy.
        compute_device (str): Device the step runs on, where the buffers belong.
    """
    import torch

    device = "cpu" if spec["optimizer_offload"] else compute_device
    model.to_empty(device=device)
    # `initialize_weights`, not `init_weights`: the latter would also re-tie embeddings
    # after sharding, which the meta build already did when the parameters had no storage.
    model.initialize_weights()
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            if buffer is not None and buffer.device.type != torch.device(compute_device).type:
                module._buffers[name] = buffer.to(device=compute_device)
    _recompute_rotary_frequencies(model)


def _recompute_rotary_frequencies(model: torch.nn.Module) -> None:
    """Fill the rotary `inv_freq` buffers a meta build left without values.

    The HF rotary contract is a `config`, a `rope_type`, and `inv_freq`/`original_inv_freq`
    buffers; module classes that expose it either carry `compute_default_rope_parameters`
    or are found in `ROPE_INIT_FUNCTIONS`. Anything else is left alone.
    """
    import torch
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    for module in model.modules():
        config = getattr(module, "config", None)
        buffer = getattr(module, "inv_freq", None)
        rope_type = getattr(module, "rope_type", None)
        if config is None or buffer is None or rope_type is None:
            continue
        init_fn = getattr(module, "compute_default_rope_parameters", None)
        if init_fn is None or rope_type != "default":
            init_fn = ROPE_INIT_FUNCTIONS[rope_type]
        frequencies, scaling = init_fn(config, device=buffer.device)
        with torch.no_grad():
            buffer.copy_(frequencies)
            original = getattr(module, "original_inv_freq", None)
            if original is not None:
                original.copy_(frequencies)
            if hasattr(module, "attention_scaling"):
                module.attention_scaling = scaling


def apply_gdn_impl(model: torch.nn.Module, implementation: str) -> None:
    """
    Pin the Qwen3.5 GDN kernels to the backend this cell claims to measure.

    Qwen3.5's linear-attention layers resolve their causal-conv and delta-rule callables at
    construction: `fla`/`causal_conv1d` when those libraries import, transformers'
    pure-torch fallbacks otherwise. The two differ by 5.9x on the backbone at 32k tokens,
    so a cell that does not pin the backend prices whichever happened to be installed.
    `eager` forces the fallback; `fla` refuses to run when the libraries are missing, so a
    mislabelled cell cannot be produced silently. A model with no GDN layers has nothing to
    pin, and asking for `eager` there describes no measurement.
    """
    modules = [m for m in model.modules() if type(m).__name__ == "Qwen3_5GatedDeltaNet"]
    if not modules:
        if implementation != "fla":
            raise ValueError(
                f"gdn_impl={implementation!r} was requested for a model with no GDN "
                "layers; only 'fla' (the no-op label) is meaningful there."
            )
        return
    if implementation == "fla":
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            torch_chunk_gated_delta_rule,
        )

        if any(module.causal_conv1d_fn is None for module in modules) or any(
            module.chunk_gated_delta_rule is torch_chunk_gated_delta_rule
            for module in modules
        ):
            raise ValueError(
                "This cell claims gdn_impl='fla' but causal_conv1d/flash-linear-attention "
                "are not importable in the profiling process, so the model would silently "
                "use the torch fallback. Install them or profile with gdn_impl='eager'."
            )
        return
    if implementation != "eager":
        raise ValueError(f"Unknown gdn_impl {implementation!r}.")
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_causal_conv1d_update,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    for module in modules:
        module.causal_conv1d_fn = None
        module.causal_conv1d_update = torch_causal_conv1d_update
        module.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
        module.recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule


def apply_fsdp(model: torch.nn.Module, spec: dict[str, Any], mesh: DeviceMesh):
    """
    Shard each transformer block, then the root module.

    Wrapping per block rather than once at the root is what makes the all-gather
    granular enough to overlap with compute. A single root wrap would gather every
    parameter before the first layer runs.
    """
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

    # `param_dtype` is the dtype the all-gathered parameters are *computed* in, which is
    # `compute_dtype`. `reduce_dtype` is what the gradient reduce-scatter accumulates in.
    # Passing `parameter_dtype` as `param_dtype` would conflate storage with compute and
    # silently make bf16-stored/fp32-computed candidates unmeasurable.
    policy = MixedPrecisionPolicy(
        param_dtype=_torch_dtype(spec["compute_dtype"]),
        reduce_dtype=_torch_dtype(spec["gradient_dtype"]),
        cast_forward_inputs=True,
    )
    kwargs: dict[str, Any] = {"mesh": mesh, "mp_policy": policy}
    if spec["optimizer_offload"]:
        kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=True)
    for block in decoder_layers(model):
        fully_shard(block, reshard_after_forward=bool(spec["reshard_after_forward"]), **kwargs)
    # The root is always `False`, whatever the candidate asks for. Torch's own guidance
    # is that resharding the root is wasted work: its parameters are needed immediately
    # when backward begins, so the reshard is undone by an all-gather microseconds later.
    # Measured here as 66.21 ms against 64.15 ms with one extra all-gather kernel and no
    # memory saving. `reshard_after_forward` is a swept axis, so letting the root inherit
    # it would add a fixed cost to one side of the very comparison the sweep isolates.
    fully_shard(model, reshard_after_forward=False, **kwargs)
    return model


def synthetic_batch(
    spec: dict[str, Any],
    device: str,
    *,
    sequence_parallel: int = 1,
    sequence_parallel_rank: int = 0,
    group_index: int = 0,
    packing: str = "bshd",
) -> dict[str, torch.Tensor]:
    """
    Build one uniform padded microbatch.

    Profiling measures uniform shapes only, and a candidate's `num_microbatches` are all
    this same shape, which is what gradient accumulation feeds a step. Forming *ragged*
    microbatches from real trajectory lengths is the simulate-side planner's job.
    `position_ids` therefore runs straight through each row rather than restarting, which
    is what would signal a packed batch to the attention kernel.

    With sequence parallelism, `sequence_length` is the slice one rank's model body
    sees, and the ranks of one group together own `sequence_parallel` contiguous
    slices of a single global row. The generator is seeded per group so those slices
    are pieces of the same sequence rather than unrelated samples, and positions run
    through the global row so rotary embeddings line up.

    `packing="thd"` is the trainer's `use_remove_padding=True` layout: this rank's
    sequence slices are concatenated into one row, and positions restart at 0 per
    segment so HuggingFace's flash path infers `cu_seqlens` from them and runs the
    varlen kernel. The real trainer passes cu_seqlens explicitly and uses global
    positions; only the rotary values differ, not the kernel cost. This is a
    distinct cell because the packed path costs 2.4x the padded one on Qwen3.5 with
    the eager GDN backend.
    """
    import torch

    n_seqs = int(spec["n_seqs_per_rank"])
    local = int(spec["sequence_length"])
    total = local * sequence_parallel
    generator = torch.Generator(device="cpu").manual_seed(1234 + group_index)
    full_ids = torch.randint(0, int(spec["vocab_size"]), (n_seqs, total), generator=generator)
    start = sequence_parallel_rank * local
    if packing == "thd":
        rows = [full_ids[index, start : start + local] for index in range(n_seqs)]
        input_ids = torch.cat(rows).unsqueeze(0).to(device)
        position_ids = torch.cat(
            [torch.arange(0, local, device=device) for _ in range(n_seqs)]
        ).unsqueeze(0)
    else:
        input_ids = full_ids[:, start : start + local].to(device)
        position_ids = (
            torch.arange(start, start + local, device=device).unsqueeze(0).expand(n_seqs, local)
        )
    return {
        "input_ids": input_ids,
        "labels": input_ids.clone(),
        "position_ids": position_ids.contiguous(),
    }


def run_accumulated_step(model, batch, optimizer, num_microbatches: int) -> None:
    """
    Run one optimizer step over `num_microbatches` identically-shaped microbatches.

    This is gradient accumulation as real FSDP training performs it: forward and backward
    per microbatch, gradients summing into the same buffers, then a single
    `optimizer.step()`. The microbatch count is a swept axis because the latency design
    row is `[1, nmb*tokens, nmb]`, and at a fixed `nmb` the last column is collinear with
    the intercept, capping the design at rank two where the model needs three.

    The caller owns `zero_grad` and the timing bracket: the bracket must span the whole
    step, accumulation included, since `per_step_overhead` is defined as the cost paid
    once per step.

    Args:
        num_microbatches (int): How many microbatches accumulate into one step.
    """
    for _ in range(num_microbatches):
        model(**batch).loss.backward()
    optimizer.step()


def check_optimizer_state_dtype(optimizer, spec: dict[str, Any]) -> None:
    """
    Fail loudly when AdamW's moments disagree with the declared `optimizer_state_dtype`.

    The launcher does not yet honour the declared dtype: torch allocates the moments
    to match the parameters it was handed, but the analytic inventory sizes optimizer
    state *from that declaration*. A spec claiming fp32 while the moments are bf16 is a
    plausible-but-wrong measurement that nothing downstream can detect, so the mismatch
    is raised at profile time instead of becoming a wrong coefficient at fit time.

    Must be called after the first `optimizer.step()`: AdamW allocates `exp_avg` and
    `exp_avg_sq` lazily, so before it there is no state to inspect.
    """
    declared = _torch_dtype(spec["optimizer_state_dtype"])
    for state in optimizer.state.values():
        moment = state.get("exp_avg")
        if moment is None:
            continue
        if moment.dtype is not declared:
            raise ValueError(
                f"Optimizer state dtype mismatch: the launch spec declares "
                f"{spec['optimizer_state_dtype']!r} ({declared}) but the optimizer "
                f"allocated its moments as {moment.dtype}. The analytic inventory sizes "
                f"optimizer state from the declared dtype, so this would be measured "
                f"correctly and modelled wrongly."
            )
        return


def build_trace_payload(
    *,
    step_wall_s: float,
    totals: dict[str, Any],
    collectives_s: dict[str, float],
    spec: dict[str, Any],
) -> dict[str, Any]:
    """
    Combine one profiled step's kernel totals with the timed wall clock.

    `host_gap_s` is the wall time the device was not accounted busy for. `gpu_busy_s`
    sums kernel time across streams, so overlapped compute and collectives make it an
    upper bound on busy time and `host_gap_s` a lower bound on the idle gap. It can be
    negative when overlap exceeds the idle time.

    Args:
        step_wall_s (float): Median wall time of the timed steps.
        totals (dict[str, Any]): The output of `kernel_totals` for the profiled step.
        collectives_s (dict[str, float]): Collective kernel occupancy by kind.
        spec (dict[str, Any]): The launch spec, which names the candidate shape.
    """
    gpu_busy_s = float(totals["total_device_s"])
    return {
        "step_wall_s": step_wall_s,
        "gpu_busy_s": gpu_busy_s,
        "host_gap_s": step_wall_s - gpu_busy_s,
        "kernel_totals": totals,
        "collectives_s": dict(collectives_s),
        "sequence_length": int(spec["sequence_length"]),
        "n_seqs_per_rank": int(spec["n_seqs_per_rank"]),
        "num_microbatches": int(spec["num_microbatches"]),
        "packing": str(spec.get("packing", "bshd")),
        "sequence_parallel": int(spec.get("sequence_parallel", 1)),
    }


def _measure_collectives(
    model,
    batch,
    optimizer,
    measurement,
    num_microbatches: int,
    spec: dict[str, Any],
) -> None:
    """
    Run one step under the profiler and attribute its collective time.

    NCCL kernels carry the collective's name, verified on this host as
    `ncclDevKernel_AllGather_RING_LL(...)` and
    `ncclDevKernel_ReduceScatter_Sum_f32_RING_LL(...)`, so matching the name after
    stripping underscores and case separates the all-gather that fetches parameters
    from the reduce-scatter that reduces gradients.

    `self_device_time_total` is microseconds, and it measures kernel *occupancy*, not
    exposed wall time. With `reshard_after_forward=True` most of the all-gather runs
    concurrently with compute on another stream, so these totals are an upper bound on
    what the collectives cost the step: a kernel-summation model that adds them to
    compute time would over-predict. They bound the communication term, and they do not
    decompose the step.

    The profiled step accumulates the same `num_microbatches` the timed loop does, so the
    recorded occupancy describes a whole step rather than a fraction of one.

    When `SIMRL_TRACE_STEP` is set, rank 0 also writes the step's per-family kernel totals
    and host gap through `measurement.record_trace`. Off by default, so a sweep writes no
    extra file and pays for no extra summary.

    Runs after the timed loop, never inside it. See `main`.
    """
    import torch
    import torch.distributed as dist
    from torch.profiler import ProfilerActivity, profile

    from ..base.trace import cpu_totals, kernel_totals, sync_neighbours, sync_stack_totals

    # Stacks are opt-in: they answer where the host time goes but multiply the trace size.
    with_stack = os.environ.get("SIMRL_TRACE_STACKS") is not None
    # CPU activity is only needed by the trace summary. Recording it costs one host event
    # per operator, and at a long sequence that is hundreds of millions of events: the
    # profiled step turns CPU-bound and post-processing takes minutes per candidate.
    activities = [ProfilerActivity.CUDA]
    if os.environ.get("SIMRL_TRACE_STEP") is not None:
        activities.append(ProfilerActivity.CPU)
    with profile(
        activities=activities,
        record_shapes=False,
        with_stack=with_stack,
    ) as profiler:
        run_accumulated_step(model, batch, optimizer, num_microbatches)
        torch.cuda.synchronize()
    totals = {"all_gather": 0.0, "reduce_scatter": 0.0}
    for event in profiler.key_averages():
        name = event.key.lower().replace("_", "")
        for kind in totals:
            if kind.replace("_", "") in name:
                totals[kind] += float(event.self_device_time_total) / 1e6
    measurement.record_collective_time(
        all_gather_s=totals["all_gather"],
        reduce_scatter_s=totals["reduce_scatter"],
    )
    if os.environ.get("SIMRL_TRACE_STEP") is not None and dist.get_rank() == 0:
        payload = build_trace_payload(
            step_wall_s=measurement.timed_step_wall_s(),
            totals=kernel_totals(profiler),
            collectives_s=totals,
            spec=spec,
        )
        payload["cpu_totals"] = cpu_totals(profiler)
        payload["sync_neighbours"] = sync_neighbours(profiler)
        if with_stack:
            payload["sync_stacks"] = sync_stack_totals(profiler)
        measurement.record_trace(payload)


def main() -> None:
    """Profile one candidate and write its measurements next to the spec."""
    parser = argparse.ArgumentParser(
        prog="srl-fsdp-launch",
        description="Profile one FSDP2 training candidate under torchrun.",
    )
    parser.add_argument("--spec", required=True, help="Path to launch_spec.json.")
    args = parser.parse_args()

    spec = read_spec(Path(args.spec))
    run_dir = Path(spec["run_dir"])

    import torch
    import torch.distributed as dist

    from .measure import FsdpMeasurement, is_nccl_memory_exhaustion, write_oom_sidecar

    dist.init_process_group("nccl")
    # `LOCAL_RANK`, not the global rank modulo the device count. torchrun sets it per
    # node, and it already respects `CUDA_VISIBLE_DEVICES`. Deriving the device from the
    # global rank would collide as soon as a node hosts an unequal share of the ranks.
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    measurement = FsdpMeasurement(run_dir=run_dir, spec=spec)
    sequence_parallel = int(spec.get("sequence_parallel", 1))
    sp_group = None
    sp_rank = 0
    group_index = 0
    if sequence_parallel > 1:
        # Imported here, not at module scope: this module must stay importable without
        # torch so the adapter package can describe a sweep on a CPU-only machine.
        from .ulysses import build_sequence_parallel_group, enable_attention

        sp_group, sp_rank = build_sequence_parallel_group(sequence_parallel)
        enable_attention(
            sp_group,
            sequence_parallel,
            spec["attn_implementation"],
            packing=str(spec.get("packing", "bshd")),
        )
        group_index = dist.get_rank() // sequence_parallel
    try:
        model, parameter_count = build_model_for_sharding(spec, sp_group, sequence_parallel)
        mesh = build_mesh(spec)
        model = apply_fsdp(model, spec, mesh)
        if model_is_meta(model):
            materialize_model(model, spec)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        batch = synthetic_batch(
            spec,
            device="cuda",
            sequence_parallel=sequence_parallel,
            sequence_parallel_rank=sp_rank,
            group_index=group_index,
            packing=str(spec.get("packing", "bshd")),
        )
        built = observed_mesh(mesh)
        measurement.record_topology(
            replicate_size=built["replicate_size"],
            shard_size=built["shard_size"],
            parameter_count=parameter_count,
        )
        measurement.on_train_start()
        num_microbatches = int(spec["num_microbatches"])
        # Allocation history names which tensors own the peak, which no aggregate figure
        # can. Opt-in because the trace is large; rank 0 writes one step's history.
        snapshot_path = os.environ.get("SIMRL_MEMORY_SNAPSHOT")
        if snapshot_path and dist.get_rank() == 0:
            torch.cuda.memory._record_memory_history(
                max_entries=int(os.environ.get("SIMRL_MEMORY_SNAPSHOT_ENTRIES", "1000000"))
            )
        for step in range(int(spec["train_iters"])):
            measurement.step_begin()
            optimizer.zero_grad(set_to_none=True)
            # The bracket spans the whole step, accumulation included, because
            # `per_step_overhead` is defined as the cost paid once per step.
            run_accumulated_step(model, batch, optimizer, num_microbatches)
            measurement.step_end()
            if snapshot_path and step == 0 and dist.get_rank() == 0:
                torch.cuda.memory._dump_snapshot(snapshot_path)
                torch.cuda.memory._record_memory_history(enabled=None)
            if step == 0:
                # AdamW allocates `exp_avg` and `exp_avg_sq` lazily on the first step, so
                # neither the static-pool diagnostic nor the dtype check can be taken
                # before this point: `len(optimizer.state)` is zero until now, and the
                # recorded pool would be a quarter to an eighth of the sharded inventory
                # Task 5 compares it against. Taken outside the timed region.
                measurement.record_static_pool()
                check_optimizer_state_dtype(optimizer, spec)
        # Collectives are profiled after the timed loop, never inside it. torch.profiler
        # inflates its own step by roughly an order of magnitude and leaves a ~2x tail on
        # the next one or two steps, and MAD dispersion is blind to a single outlier, so
        # an in-loop profiled step passes the smoke gate while poisoning retained[0].
        # Measured 2.73x against a 1.35x control on 8 ranks. Out of the loop the profiled
        # step needs no warmup of its own and can contaminate no retained sample.
        # The zero_grad matters: without it the final timed step's gradients accumulate
        # into this one and change the reduce-scatter's input state.
        # Forward-only cost for the recompute model. The real log-prob pass is one
        # forward per microbatch under no_grad, so it is measured in this same
        # candidate process instead of a second sweep: one discarded warmup loop,
        # then three retained loops at the candidate's accumulation depth.
        with torch.no_grad():
            for index in range(4):
                measurement.forward_begin()
                for _ in range(num_microbatches):
                    model(**batch)
                measurement.forward_end()
        measurement.discard_first_forward()
        optimizer.zero_grad(set_to_none=True)
        _measure_collectives(model, batch, optimizer, measurement, num_microbatches, spec)
        measurement.on_train_end()
    except torch.OutOfMemoryError as error:
        # Caught by exact type. A driver-level CUDA failure or a NCCL error is a
        # different fault and must stay classified as a failure, because an
        # out-of-memory record can only raise the fitted memory floor.
        write_oom_sidecar(run_dir, spec, error, oom_source="torch_oom")
        raise SystemExit(OOM_EXIT_CODE) from error
    except dist.DistBackendError as error:
        # Exact-type catching is correct as a general rule because a false OOM record
        # raises the fitted memory floor, silently making the memory model conservative.
        # However, memory exhaustion can surface as a NCCL buffer-allocation failure:
        # training completes, then `dist.all_gather_object` inside `on_train_end` tries
        # to allocate a 10 MiB NCCL buffer and fails because the device is full. Measured
        # in the live sweep: 5 `failed` records at `shard_size=2, replicate_size=4`,
        # all dying with "Failed to CUDA calloc 10485760 bytes". Discarding those records
        # loses the high-memory lower bounds preferentially at narrow shard degrees,
        # which is exactly the end the memory model needs as a floor. Text-matching
        # narrows to genuine allocation failures rather than broadening to every
        # `DistBackendError` (which would admit timeouts, rendezvous failures, and real
        # network faults).
        if not is_nccl_memory_exhaustion(error):
            raise
        write_oom_sidecar(run_dir, spec, error, oom_source="nccl_alloc")
        raise SystemExit(OOM_EXIT_CODE) from error
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
