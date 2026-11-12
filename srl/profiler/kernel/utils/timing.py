"""Shared CUDA timing helpers for direct kernel profilers.

The one module under `utils/` that imports `torch` at module scope. It is reached only from
`runner/`, which is already on the GPU path. `grid/` and `sweep/` must not import it.

## Two timing modes, and why the choice is per-family rather than global

`time_cuda_call` brackets N back-to-back calls with CUDA events and divides. That measures
the device only while the device is the slower side. When a kernel's *host* path costs more
than its device work, the same code silently measures the Python interpreter instead, and
the resulting table records an overhead the engine may never pay.

`time_cuda_graph_replay` captures the call into a `torch.cuda.CUDAGraph` once and times
replays, so the host cost is paid at capture and excluded from every timed iteration.

Neither is universally right. The correct mode is the one matching how the stack that will
be simulated runs that kernel, which was read off a live engine rather than assumed. A
Qwen3.5-35B-A3B server resolves `cudagraph_mode=FULL_AND_PIECEWISE` (the v1 default) and
captures two sets of graphs at startup:

- `(decode, FULL)`: the entire forward pass, attention and GDN included, in one graph.
- `(mixed prefill-decode, PIECEWISE)`: graphs around the ops in `splitting_ops`, with
  those ops themselves left outside for flexibility.

So the dispatch cost a kernel pays depends on the PHASE, not only on the family, and not
every phase that runs eagerly pays it in full. Decode replays a captured graph and pays none
of it. A prefill or mixed batch runs the splitting ops eagerly, but that host work is issued
asynchronously: while the host marshals the next layer's arguments the device is still busy
with the previous layers, so the step pays the host cost only when it exceeds the device
work. Megatron's training step runs eager and has no such overlap, so a graph-timed row
would under-report a launch cost genuinely on its critical path.

GDN is graph-timed in both phases because FlashInfer dispatches it through the CUTLASS DSL,
which re-marshals every tensor argument in Python on each call (`generate_execution_args`
plus a `from_dlpack` -> `mark_layout_dynamic` -> `_c_pointers` chain per tensor). A
standalone benchmark of that call is host-bound at every shape the GDN grids cover, while
inside a real forward the same call is a small share of the step; replaying removes the host
side and leaves what the step actually pays.

**Attention is a known, deliberately unconverted case.** It shows the same host-bound pattern
at decode, and capture was verified to produce identical results, so converting it is
mechanically possible. It is not done because the evidence does not yet say which number is
right: decode replays a FULL graph and would want the replayed value, while prefill and mixed
batches run attention eagerly outside the piecewise graph and would want the event-timed
value. One table cannot serve both, and the composed model reads one table for all phases.
Converting attention wholesale would fix decode and break prefill by the same factor. The
honest fix is a phase-aware table, which is a schema change, not a timing-helper change.

A graph launch is not free, but the cost is below every shape in these grids and would only
matter for a sub-microsecond op.
"""

from __future__ import annotations

from typing import Callable

import torch

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def torch_dtype(name: str) -> torch.dtype:
    """
    Resolve a config dtype name to a `torch.dtype`.

    Args:
        name (str): One of `float32`, `fp32`, `float16`, `fp16`, `bfloat16`, `bf16`.

    Returns:
        torch.dtype: The matching torch dtype.
    """
    try:
        return _TORCH_DTYPES[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype {name!r}.") from exc


def time_cuda_call_median(
    call: Callable[[], None],
    *,
    warmup_iterations: int,
    active_iterations: int,
) -> float:
    """
    Time one callable with one event pair per call and return the median.

    `time_cuda_call` brackets a whole loop with two events and divides, so one slow call
    moves every iteration's reported latency. At a shape where a single call runs for
    seconds, a thermal or clock excursion inside the loop swings the row by more than ten
    percent; two sweeps of the same grid disagreed by that much on GDN at 32768 tokens.
    One event pair per call costs one recorded event per iteration and lets the median
    reject such an excursion.

    Args:
        call (Callable[[], None]): Zero-argument callable that launches GPU work.
        warmup_iterations (int): Untimed calls before recording.
        active_iterations (int): Timed calls the median is taken over.

    Returns:
        float: Median per-call latency in seconds.
    """
    import statistics

    for _ in range(warmup_iterations):
        call()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(active_iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(active_iterations)]
    for start, end in zip(starts, ends):
        start.record()
        call()
        end.record()
    torch.cuda.synchronize()
    samples = [start.elapsed_time(end) / 1000.0 for start, end in zip(starts, ends)]
    return float(statistics.median(samples))


def time_cuda_call(
    call: Callable[[], None],
    *,
    warmup_iterations: int,
    active_iterations: int,
) -> float:
    """
    Time one no-argument callable on the current CUDA device.

    Measures the device only while the device is the slower side. For a kernel whose host
    dispatch costs more than its device work this returns the host issue rate instead. Use
    `time_cuda_graph_replay` for those. See the module docstring for which families are
    which, and for the measurements behind that split.

    Args:
        call (Callable[[], None]): Zero-argument callable that launches GPU work.
        warmup_iterations (int): Untimed calls before recording, to settle kernel
            autotuning and allocator caches.
        active_iterations (int): Timed calls averaged into the returned latency.

    Returns:
        float: Mean per-call latency in seconds.
    """
    for _ in range(warmup_iterations):
        call()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(active_iterations):
        call()
    end.record()
    torch.cuda.synchronize()
    elapsed_ms = start.elapsed_time(end)
    return (elapsed_ms / 1000.0) / active_iterations


def time_cuda_call_cold(
    call: Callable[[], None],
    *,
    warmup_iterations: int,
    active_iterations: int,
    flush_bytes: int = 256 * 1024 * 1024,
) -> float:
    """
    Time one callable with the L2 cache evicted before every timed iteration.

    The ordinary event timer reuses the same tensors back to back, so a kernel whose operands
    fit in L2 reads them at L2 bandwidth. A real training step runs the same kernel once per
    layer while other tensors stream through, so its operands are cold. Flushing a large buffer
    before each timed call makes the measurement match that regime. The flush is enqueued before
    the start event, so its cost is not charged to the kernel.

    Args:
        call (Callable[[], None]): Zero-argument callable that launches GPU work.
        warmup_iterations (int): Untimed calls before recording.
        active_iterations (int): Timed calls averaged into the returned latency.
        flush_bytes (int): Size of the buffer zeroed before each call.

    Returns:
        float: Mean per-call latency in seconds.

    Raises:
        ValueError: If `flush_bytes` is not positive.
    """
    if flush_bytes <= 0:
        raise ValueError(f"flush_bytes must be positive, got {flush_bytes!r}.")
    flush = torch.empty(flush_bytes, dtype=torch.uint8, device="cuda")
    for _ in range(warmup_iterations):
        flush.zero_()
        call()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(active_iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(active_iterations)]
    for start, end in zip(starts, ends):
        flush.zero_()
        start.record()
        call()
        end.record()
    torch.cuda.synchronize()
    total_ms = sum(start.elapsed_time(end) for start, end in zip(starts, ends))
    del flush
    return (total_ms / 1000.0) / active_iterations


def time_cuda_graph_replay(
    call: Callable[[], None],
    *,
    warmup_iterations: int,
    active_iterations: int,
) -> float:
    """
    Time one callable as a captured CUDA graph, excluding its host dispatch cost.

    Capture must happen after warmup, not before: the first calls are where a kernel
    autotunes, allocates workspace, and populates the module cache, none of which can be
    recorded into a graph. `active_iterations` replays then measure device work plus the
    graph launch, which is what an engine replaying its own captured graph pays.

    The same tensors are reused across replays, so values drift for a kernel that updates
    state in place. That is deliberate and harmless: the shapes, strides and launch
    configuration are what set the latency, and the engine likewise replays one graph against
    one set of static buffers.

    Args:
        call (Callable[[], None]): Zero-argument callable that launches GPU work and
            performs no host synchronisation, device allocation, or CPU-dependent branching.
        warmup_iterations (int): Untimed calls before capture. At least one is required.
        active_iterations (int): Timed replays averaged into the returned latency.

    Returns:
        float: Mean per-replay latency in seconds.

    Raises:
        ValueError: If `warmup_iterations` is zero, since capturing an un-warmed kernel
            records its autotuning path or fails outright.
        RuntimeError: Propagated from capture when the callable is not capturable. Not
            caught: silently falling back to `time_cuda_call` would write a host-bound row
            into a table whose other rows are device-bound, and nothing downstream could
            tell the two apart.
    """
    if warmup_iterations <= 0:
        raise ValueError(
            "time_cuda_graph_replay needs at least one warmup iteration. Capturing a cold "
            "kernel records its autotuning path instead of its steady state."
        )
    for _ in range(warmup_iterations):
        call()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(active_iterations):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    elapsed_ms = start.elapsed_time(end)

    # A graph owns its capture memory pool for as long as it is alive, and the sweeps are
    # ordered largest-footprint first on the assumption that each point's memory is released.
    del graph
    return (elapsed_ms / 1000.0) / active_iterations


def time_cuda_call_device(
    call: Callable[[], None],
    *,
    warmup_iterations: int,
    active_iterations: int,
) -> float:
    """
    Time one callable by summing its kernels' device durations, not its wall span.

    An event pair around a composite call measures the wall from the first kernel's start to
    the last one's end, which includes every host dispatch gap between the launches inside it.
    That is the right price for a host path nobody charges separately, and the wrong one when
    the consumer also pays a measured dispatch-idle term: the gaps would be counted twice.
    CUPTI reports each kernel's own device duration, which the host never perturbs.

    Args:
        call (Callable[[], None]): Zero-argument callable that launches GPU work.
        warmup_iterations (int): Untimed calls before recording.
        active_iterations (int): Timed calls the total is averaged over.

    Returns:
        float: Mean device seconds per call.
    """
    from torch.profiler import ProfilerActivity, profile

    for _ in range(warmup_iterations):
        call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as profiler:
        for _ in range(active_iterations):
            call()
        torch.cuda.synchronize()
    total = 0.0
    for event in profiler.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            total += float(event.self_device_time_total) / 1e6
    return total / active_iterations
