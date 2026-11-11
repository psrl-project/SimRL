"""Kernel-name classification and per-family device-time totals for profiled steps.

Shared by the training adapters so a Megatron step and an FSDP step are summarized
with one family table. Imports torch only inside `kernel_totals`, so the module stays
importable on a CPU-only machine.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

# Substring patterns mapping a CUDA kernel name onto the op family `ComposedTraining`
# charges it under. Ordered: the first match wins, so a more specific pattern must come
# first. Kernels matching nothing are listed under `unmatched` rather than absorbed into
# a catch-all, because that bucket is what names a cost the composition has no term for.
KERNEL_CATEGORIES: tuple[tuple[str, str], ...] = (
    # Attention, before GEMM: flash kernels are matmuls too but are charged separately.
    ("flash_fwd", "attention"),
    ("flash_bwd", "attention"),
    ("fmha", "attention"),
    ("attn", "attention"),
    # GEMM. cutlass and the cublas-internal names both appear.
    ("cutlass", "gemm"),
    ("gemm", "gemm"),
    ("cublas", "gemm"),
    # cuBLAS's Hopper-generation GEMM kernels are named `nvjet_tst_*`.
    ("nvjet", "gemm"),
    ("nn_", "gemm"),
    ("s16816", "gemm"),
    ("ampere_", "gemm"),
    ("sm90", "gemm"),
    # Collectives.
    ("nccl", "collective"),
    ("AllReduce", "collective"),
    ("ReduceScatter", "collective"),
    ("AllGather", "collective"),
    ("SendRecv", "collective"),
    # Optimizer.
    ("multi_tensor_adam", "optimizer"),
    ("multi_tensor_l2norm", "optimizer"),
    ("multi_tensor_scale", "optimizer"),
    ("adam", "optimizer"),
    # Elementwise: norms, rope, activation, and the fused residual add.
    ("rmsnorm", "elementwise"),
    ("layernorm", "elementwise"),
    ("layer_norm", "elementwise"),
    ("rms_norm", "elementwise"),
    ("rotary", "elementwise"),
    ("RoPE", "elementwise"),
    ("silu", "elementwise"),
    ("swiglu", "elementwise"),
    ("bias_dropout", "elementwise"),
    ("dropout", "elementwise"),
    ("GeluFunctor", "elementwise"),
    # Loss and the logit path.
    ("cross_entropy", "loss"),
    ("softmax", "loss"),
    ("log_softmax", "loss"),
)

_TOP_KERNELS = 40
# Longest tail of a stack frame kept in the summary; full paths vary by checkout.
_TOP_FRAME_CHARS = 160


def categorize_kernel(name: str) -> str | None:
    """Return the op family a CUDA kernel belongs to, or None when unrecognized."""
    lowered = name.lower()
    for pattern, family in KERNEL_CATEGORIES:
        if pattern.lower() in lowered:
            return family
    return None


def kernel_totals(trace: Any) -> dict[str, Any]:
    """
    Summarize one profiled step's CUDA kernel time by op family.

    The composition sums the ops it knows about, so a cost it has no term for is
    invisible from the cost side. Here the total is whatever the GPU actually ran, and
    `unmatched` is the part no modelled family claims.

    Device time is summed per kernel name rather than taken from the profiler's own
    grouping, because `key_averages()` aggregates by op and a fused module appears as
    one op spanning several kernels.

    Only `DeviceType.CUDA` events are counted. `self_device_time_total` is also non-zero
    on the CPU-side op that launched a kernel, so counting both would double every
    collective.

    The total is summed across streams, so kernels running concurrently on different
    streams each contribute. It is occupancy and can exceed the step's wall time.

    Args:
        trace (Any): A finished `torch.profiler.profile`, or anything exposing `events()`.

    Returns:
        dict[str, Any]: `by_family_s` in seconds, `total_device_s`, `distinct_kernels`,
            `unmatched` as a descending list of `[name, seconds, count]`, and
            `top_kernels` in the same shape for context.
    """
    import torch

    per_kernel: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    cuda_device = torch.autograd.DeviceType.CUDA
    for event in trace.events():
        if getattr(event, "device_type", None) != cuda_device:
            continue
        name = getattr(event, "name", "")
        duration = getattr(event, "self_device_time_total", 0) or 0
        if duration <= 0:
            continue
        entry = per_kernel[name]
        entry[0] += float(duration) / 1e6  # microseconds -> seconds
        entry[1] += 1

    by_family: dict[str, float] = defaultdict(float)
    unmatched: list[tuple[str, float, int]] = []
    for name, (seconds, count) in per_kernel.items():
        family = categorize_kernel(name)
        if family is None:
            unmatched.append((name, seconds, count))
            by_family["unmatched"] += seconds
        else:
            by_family[family] += seconds

    unmatched.sort(key=lambda item: -item[1])
    ranked = sorted(per_kernel.items(), key=lambda item: -item[1][0])
    return {
        "by_family_s": {name: by_family[name] for name in sorted(by_family)},
        "total_device_s": sum(by_family.values()),
        "distinct_kernels": len(per_kernel),
        "unmatched": [[name, seconds, count] for name, seconds, count in unmatched[:_TOP_KERNELS]],
        "top_kernels": [[name, entry[0], entry[1]] for name, entry in ranked[:_TOP_KERNELS]],
    }


def cpu_totals(trace: Any) -> dict[str, Any]:
    """
    Summarize the profiled step's CPU-side self time by operator.

    `kernel_totals` says what the device ran. This says where the host spent the wall
    time the device was idle, which a kernel-summation model cannot see at all. Summing
    self CPU time over the CPU events measures dispatch and allocator work rather than
    wall time: a host thread blocked on a collective is not attributed to any operator.

    Args:
        trace (Any): A finished `torch.profiler.profile` recorded with the CPU activity.

    Returns:
        dict[str, Any]: `total_cpu_s`, `distinct_ops`, and `top_ops` as descending
            `[name, self_cpu_s, count]` triples.
    """
    import torch

    per_op: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    cpu = torch.autograd.DeviceType.CPU
    for event in trace.events():
        if getattr(event, "device_type", None) != cpu:
            continue
        duration = getattr(event, "self_cpu_time_total", 0) or 0
        if duration <= 0:
            continue
        entry = per_op[getattr(event, "name", "")]
        entry[0] += float(duration) / 1e6  # microseconds -> seconds
        entry[1] += 1
    ranked = sorted(per_op.items(), key=lambda item: -item[1][0])
    return {
        "total_cpu_s": sum(entry[0] for entry in per_op.values()),
        "distinct_ops": len(per_op),
        "top_ops": [[name, entry[0], entry[1]] for name, entry in ranked[:_TOP_KERNELS]],
    }


def sync_stack_totals(trace: Any) -> dict[str, Any]:
    """
    Summarize host time spent in device synchronizations, grouped by call site.

    `cpu_totals` says a step spends seconds in `cudaStreamSynchronize`; this says from
    where, which is the difference between a framework that waits on a collective and a
    kernel loop that drains its queue. Requires a trace recorded with `with_stack=True`;
    the stacks are the only reason that option costs memory.

    Args:
        trace (Any): A finished `torch.profiler.profile` recorded with CPU activity and
            stacks.

    Returns:
        dict[str, Any]: `total_sync_s` and `top_sync_stacks`, each entry
            `[stack, self_cpu_s, count]` in descending time.
    """
    per_stack: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for item in trace.key_averages(group_by_stack_n=8):
        name = item.key
        if "cudaStreamSynchronize" not in name and "cudaDeviceSynchronize" not in name:
            continue
        frames = tuple(frame[-_TOP_FRAME_CHARS:] for frame in (getattr(item, "stack", None) or ()))
        label = " <- ".join(reversed(frames)) if frames else "<no stack>"
        entry = per_stack[label]
        entry[0] += float(item.self_cpu_time_total) / 1e6
        entry[1] += int(item.count)
    ranked = sorted(per_stack.items(), key=lambda item: -item[1][0])
    return {
        "total_sync_s": sum(entry[0] for _, entry in ranked),
        "top_sync_stacks": [[stack, entry[0], entry[1]] for stack, entry in ranked[:_TOP_KERNELS]],
    }


def sync_neighbours(trace: Any) -> dict[str, Any]:
    """
    Name the CPU ops immediately before and after each device synchronization.

    The profiler attaches no Python stack to a CUDA runtime call, so the call site is
    not directly visible. Its neighbours are: a synchronization preceded by
    `aten::item` or a blocking collective is a scalar read or a barrier, while one
    preceded by a kernel launch is a drained queue. The pair is a correlation, not a
    stack, so read it as evidence rather than as attribution.

    Args:
        trace (Any): A finished `torch.profiler.profile` recorded with CPU activity.

    Returns:
        dict[str, Any]: `total_sync_s` and `top_neighbours`, each entry
            `[before -> after, self_cpu_s, count]` in descending time.
    """
    import torch

    cpu = torch.autograd.DeviceType.CPU
    events = [event for event in trace.events() if getattr(event, "device_type", None) == cpu]
    events.sort(key=lambda event: event.time_range.start)
    pairs: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for index, event in enumerate(events):
        name = getattr(event, "name", "")
        if "cudaStreamSynchronize" not in name and "cudaDeviceSynchronize" not in name:
            continue
        before = getattr(events[index - 1], "name", "<none>") if index else "<none>"
        after = getattr(events[index + 1], "name", "<none>") if index + 1 < len(events) else "<none>"
        entry = pairs[f"{before} -> {after}"]
        entry[0] += float(getattr(event, "self_cpu_time_total", 0) or 0) / 1e6
        entry[1] += 1
    ranked = sorted(pairs.items(), key=lambda item: -item[1][0])
    return {
        "total_sync_s": sum(entry[0] for _, entry in ranked),
        "top_neighbours": [[pair, entry[0], entry[1]] for pair, entry in ranked[:_TOP_KERNELS]],
    }
