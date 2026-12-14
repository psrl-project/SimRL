"""Capture independently scheduled vLLM replicas on their common EP forward sequence."""

import hashlib
import os
import subprocess
import sys
import time

from srl.cost.graph.evidence import digest


def gather(value, group):
    import torch.distributed as dist

    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def collect_replicas(a, argv):
    from .workload_capture import batches, engine_options, prompts, sampling_params, write

    world = a.dp * a.tp
    if "RANK" not in os.environ:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                str(world),
                "-m",
                "srl.profiler.adapters.vllm.workload_capture",
                *argv,
            ],
            check=True,
        )
        return
    if int(os.environ["WORLD_SIZE"]) != world:
        raise ValueError("External launcher world size differs from DP × TP.")
    if a.sample_dispatch:
        raise ValueError("Joint DP capture samples native joint dispatch classes.")
    os.environ.update(
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_USE_AOT_COMPILE="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        SIMRL_WORKLOAD_ROUTES="1" if a.sample_routes else "0",
    )
    import torch
    import vllm
    from vllm.distributed import get_world_group

    from .compiler_api import compiler_backend

    compiler_backend()
    data = prompts(a.dataset, a.column, a.start, a.count)
    root = a.out.resolve()
    rank = int(os.environ["RANK"])
    replica = rank // a.tp
    model = vllm.LLM(
        model=str(a.checkpoint),
        **engine_options(a),
        tensor_parallel_size=a.tp,
        data_parallel_size=a.dp,
        distributed_executor_backend="external_launcher",
        enable_expert_parallel=True,
        seed=a.seed,
        worker_cls="srl.profiler.adapters.vllm.workload_worker.WorkloadWorker",
        **({"all2all_backend": a.all2all_backend} if a.all2all_backend else {}),
    )
    group = get_world_group().cpu_group
    if rank == 0:
        root.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier(group)
    (local,) = model.collective_rpc("simrl_workload_inventory", args=(str(root),))
    ranks = gather(dict(local, replica=replica), group)
    params = sampling_params(model, a, vllm)
    config = model.llm_engine.vllm_config
    domain = dict(
        config=hashlib.sha256((a.checkpoint / "config.json").read_bytes()).hexdigest(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        vllm=vllm.__version__,
        dtype=str(config.model_config.dtype),
        graph_mode=str(config.compilation_config.cudagraph_mode),
        compile_config=str(config.compilation_config.compute_hash()),
        tp=a.tp,
        dp=a.dp,
        ep=True,
        all2all_backend=config.parallel_config.all2all_backend,
        async_scheduling=config.scheduler_config.async_scheduling,
        prefix_cache=config.cache_config.enable_prefix_caching,
        ranks=ranks,
    )
    calls = []
    for call_index, (cycle, offset, cohort) in enumerate(batches(model, data, a)):
        inputs = cohort[replica :: a.dp]
        chat = isinstance(cohort[0], list)
        if not all(isinstance(x, list if chat else str) for x in cohort):
            raise ValueError("Mixed API inputs in one call.")
        folder = root / str(call_index)
        if rank == 0:
            folder.mkdir()
        torch.distributed.barrier(group)
        model.collective_rpc(
            "simrl_workload_start",
            args=(
                str(folder),
                a.sample_kernels,
                None,
                str(a.submission_probe.resolve()) if a.submission_probe else None,
            ),
        )
        torch.distributed.barrier(group)
        t0 = time.perf_counter()
        try:
            fn = model.chat if chat else model.generate
            if inputs:
                options = {"chat_template_kwargs": a.chat_template_kwargs} if chat and a.chat_template_kwargs else {}
                outputs = fn(inputs, sampling_params=params, use_tqdm=False, **options)
            else:
                outputs = []
                while model.llm_engine.has_unfinished_requests():
                    if model.llm_engine.step():
                        raise ValueError("An idle replica produced a request output.")
            elapsed = (time.perf_counter() - t0) * 1000
        finally:
            model.collective_rpc("simrl_workload_end")
        if len(outputs) != len(inputs) or any(
            not r.finished or not r.outputs or not all(o.finish_reason for o in r.outputs) for r in outputs
        ):
            raise ValueError("Incomplete distributed generation.")
        requests = [
            dict(
                replica=replica,
                row=a.start + offset + replica + i * a.dp,
                request_id=r.request_id,
                prompt_digest=digest(inputs[i]),
                prompt_tokens=len(r.prompt_token_ids),
                completions=[dict(tokens=len(o.token_ids), finish=o.finish_reason) for o in r.outputs],
            )
            for i, r in enumerate(outputs)
        ]
        reports = gather((requests, elapsed), group)
        if rank == 0:
            write(folder / "wall.json", dict(elapsed_ms=max(v[1] for v in reports)))
            requests = sorted((r for values, _ in reports[:: a.tp] for r in values), key=lambda r: r["row"])
            calls.append(dict(cycle=cycle, folder=folder.name, api="chat" if chat else "generate", requests=requests))
    if rank == 0:
        write(
            root / "workload.json",
            dict(
                schema="workload.capture.v1",
                domain=domain,
                sampled=a.sample_kernels,
                sampled_routes=a.sample_routes,
                submission_probe=bool(a.submission_probe),
                submission_pass=a.submission_pass,
                calls=calls,
                dataset=str(a.dataset),
                column=a.column,
                seed=a.seed,
                sampling=dict(
                    temperature=params.temperature, max_tokens=params.max_tokens, ignore_eos=params.ignore_eos
                ),
            ),
        )
