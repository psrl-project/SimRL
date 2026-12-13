"""Benchmark native CPU AdamW optimizer shards and their copies without loading a model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from srl.cost.training.megatron.program.record import check_optimizer_host
from srl.cost.training.megatron.program.runtime import TrainingProgram


def _optimizer(placement, gradient_dtype):
    import torch
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    if (
        placement["overlap"]
        or len(placement["buckets"]) != 1
        or placement["cpu_optimizer"] != "AdamW"
        or placement["threads"] != torch.get_num_threads()
    ):
        raise ValueError("The isolated probe requires serial AdamW transfers and matching thread count.")
    params = []
    for size, dtype, master in placement["buckets"][0]:
        if master != "torch.float32":
            raise ValueError("The CPU optimizer probe expects float32 master weights.")
        param = torch.zeros(size, device="cuda", dtype=getattr(torch, dtype.removeprefix("torch.")))
        param.decoupled_grad = torch.full_like(param, 1e-5, dtype=gradient_dtype)
        params.append(param)
    return HybridDeviceOptimizer(
        params,
        offload_fraction=1.0,
        cpu_optimizer_cls=torch.optim.AdamW,
        gpu_optimizer_cls=torch.optim.AdamW,
        param_update_in_fp32=True,
        pin_cpu_grads=placement["pin_grad"],
        pin_cpu_params=placement["pin_params"],
        overlap_cpu_optimizer_d2h_h2d=False,
        lr=1e-5,
        weight_decay=0.1,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=True,
    )


def benchmark(program, rank, *, gradient_dtype, warmup, samples):
    """Replay real shard extents, keeping the timed CPU and copy operations disjoint."""
    import torch
    import torch.distributed as dist

    from .optimizer_probe import HybridOptimizerProbe, optimizer_host

    world = len(program.ranks)
    if not 0 <= rank < world or warmup < 1 or samples != program.trials:
        raise ValueError("Invalid probe rank or observation count.")
    if world > 1 and (not dist.is_initialized() or dist.get_world_size() != world or dist.get_rank() != rank):
        raise ValueError("Run all optimizer shards together in the calibrated rank order.")
    inventory = program.ranks[rank]
    if (inventory["device"], inventory["cuda"], inventory["torch_version"]) != (
        torch.cuda.get_device_name(),
        torch.version.cuda,
        torch.__version__,
    ):
        raise ValueError("Changed runtime or hardware.")
    placement = inventory["placement"]
    if not placement:
        raise ValueError("The supplied training program has no optimizer offload.")
    host = optimizer_host()
    check_optimizer_host(inventory, host)
    cohort = [uuid4().hex, program.identity, gradient_dtype, warmup, samples]
    if world > 1:
        settings = [None] * world
        dist.all_gather_object(settings, cohort)
        if any(other[1:] != cohort[1:] for other in settings):
            raise ValueError("Optimizer probe settings differ between ranks.")
        cohort = settings[0]
    jobs = [_optimizer(v, getattr(torch, gradient_dtype)) for v in placement]
    probe = HybridOptimizerProbe(SimpleNamespace(chained_optimizers=jobs))
    result = []
    for i in range(warmup + samples):
        if world > 1:
            dist.barrier()
        for job in jobs:
            job.step()
        torch.cuda.synchronize()
        durations = probe.sample()
        if i >= warmup:
            result.append(durations)
    return dict(
        identity=program.identity,
        rank=rank,
        world=world,
        cohort=cohort[0],
        placement=placement,
        gradient_dtype=gradient_dtype,
        host=host,
        samples=result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, help="Optional rank check. Launch all ranks with torchrun.")
    parser.add_argument("--gradient-dtype", choices=("float32", "float16", "bfloat16"), required=True)
    parser.add_argument("--samples", type=int, help="Optional check against the number of joint training trials.")
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    import torch
    import torch.distributed as dist

    program = TrainingProgram.load(args.program)
    if args.samples is not None and args.samples != program.trials:
        parser.error(f"The program requires {program.trials} simultaneous optimizer samples.")
    world = len(program.ranks)
    rank = int(os.environ.get("RANK", "0"))
    if int(os.environ.get("WORLD_SIZE", "1")) != world or args.rank not in (None, rank):
        parser.error("Launch exactly one worker per training rank.")
    output = args.output
    if world > 1:
        output.mkdir(parents=True, exist_ok=True)
        output = output / f"rank-{rank}.json"
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("gloo")
    try:
        result = benchmark(
            program, rank, gradient_dtype=args.gradient_dtype, warmup=args.warmup, samples=program.trials
        )
    finally:
        if world > 1:
            dist.destroy_process_group()
    with output.open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
