"""Observe normal vLLM chat/generate calls through completion."""

import argparse
import hashlib
import json
import os
import sys
import time
from itertools import islice
from pathlib import Path

from srl.cost.graph.evidence import digest
from srl.cost.rollout.program.layout import valid_arrivals


def write(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))


def prompts(path, column, start, count):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        batches = pq.ParquetFile(path).iter_batches(batch_size=256, columns=[column])
        source = (row for batch in batches for row in batch.column(0).to_pylist())
        result = list(islice(source, start, start + count))
    else:
        with path.open() as stream:
            result = [json.loads(line)[column] for line in islice(stream, start, start + count)]
    if len(result) != count:
        raise ValueError("Not enough input requests.")
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--column", default="prompt")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--dp", type=int, default=1, help="Independently scheduled expert-parallel replicas.")
    p.add_argument("--all2all-backend", help="vLLM expert dispatch/combine backend.")
    p.add_argument("--ep", action="store_true", help="Shard experts over the serving ranks.")
    p.add_argument("--sample-routes", action="store_true", help="Independently capture expert assignments.")
    p.add_argument("--tp", type=int, required=True)
    p.add_argument("--max-tokens", type=int, help="Normal generation limit; EOS remains enabled.")
    p.add_argument("--seed", default=42, type=int)
    p.add_argument(
        "--submission-probe", type=Path, help="Collect rank-local host launches using the CUPTI probe library."
    )
    p.add_argument("--sample-kernels", action="store_true")
    p.add_argument(
        "--admission-plan", type=Path, help="Independent calibration only. JSON list of arrival wave sizes per call."
    )
    p.add_argument("--sample-dispatch", nargs="+", help="Restrict kernel sampling to the given dispatch classes.")
    p.add_argument("--submission-pass", choices=("initial", "primed"))
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--chat-template-kwargs", type=json.loads, default={})
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--max-num-seqs", type=int)
    p.add_argument("--max-num-batched-tokens", type=int, help="vLLM scheduler token budget per step.")
    p.add_argument("--gpu-memory-utilization", type=float, help="KV cache budget as a fraction of VRAM.")
    p.add_argument("--load-format", help="vLLM weight loader; `dummy` skips the checkpoint read.")
    p.add_argument("--dtype", help="vLLM model dtype; `auto` takes the checkpoint's.")
    p.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-chunked-prefill", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--ignore-eos", action="store_true", help="Every request generates exactly --max-tokens.")
    p.add_argument("--out", required=True, type=Path)
    return p


def admission_plan(path, count, limit):
    waves = json.loads(path.read_text())
    if (
        not isinstance(waves, list)
        or not waves
        or any(not valid_arrivals(group) or sum(group) > limit for group in waves)
        or sum(map(sum, waves)) != count
    ):
        raise ValueError("Admission waves must partition all calibration requests into bounded client calls.")
    return waves


def engine_options(args):
    keys = (
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "gpu_memory_utilization",
        "load_format",
        "dtype",
        "enable_prefix_caching",
        "enable_chunked_prefill",
        "async_scheduling",
    )
    return {k: getattr(args, k) for k in keys if getattr(args, k) is not None}


def sampling_params(model, args, vllm):
    params = vllm.SamplingParams(temperature=0.0) if args.greedy else model.get_default_sampling_params()
    if args.max_tokens is not None:
        params.max_tokens = args.max_tokens
    if args.ignore_eos:
        params.ignore_eos = True
    return params


def batches(model, data, args):
    """Repeat real requests without making the next round a prefix cache hit."""
    for cycle in range(args.rounds):
        if cycle and model.reset_prefix_cache() is False:
            raise RuntimeError("Prefix cache reset failed between calibration rounds.")
        if getattr(args, "waves", None):
            offset = 0
            for waves in args.waves:
                size = sum(waves)
                yield cycle, offset, data[offset : offset + size]
                offset += size
            continue
        for offset in range(0, len(data), args.batch_size):
            yield cycle, offset, data[offset : offset + args.batch_size]


def collect(argv):
    p = parser()
    a = p.parse_args(argv)
    if a.rounds < 1 or ((a.rounds > 1 or a.submission_pass) and not a.submission_probe):
        p.error("Submission passes and repeated rounds require --submission-probe.")
    if not isinstance(a.chat_template_kwargs, dict):
        p.error("--chat-template-kwargs must be a JSON object.")
    if a.submission_probe and a.sample_kernels:
        p.error("Collect submission cadence in a separate calibration run.")
    if a.sample_routes and (a.sample_kernels or a.submission_probe):
        p.error("Use a dedicated pass for routing.")
    if a.sample_dispatch and not (a.sample_kernels or a.sample_routes):
        p.error("--sample-dispatch requires --sample-kernels or --sample-routes.")
    if a.start < 0 or min(a.count, a.batch_size, a.tp) <= 0:
        p.error("Invalid dataset range or batch size.")
    if a.dp < 1 or (a.dp > 1 and not a.ep):
        p.error("Distributed MoE capture requires positive DP and expert parallelism.")
    if a.admission_plan and a.dp > 1:
        p.error("Independent wave sampling requires one engine.")
    a.waves = admission_plan(a.admission_plan, a.count, a.batch_size) if a.admission_plan else None
    if a.dp > 1:
        from .workload_replicas import collect_replicas

        return collect_replicas(a, argv)
    data = prompts(a.dataset, a.column, a.start, a.count)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["VLLM_USE_AOT_COMPILE"] = "0"
    os.environ["SIMRL_WORKLOAD_ROUTES"] = "1" if a.sample_routes else "0"
    import torch
    import vllm

    from .compiler_api import compiler_backend

    compiler_backend()
    config_options = engine_options(a)
    previous = os.environ.get("SIMRL_CALIBRATION_WAVES")
    if a.waves:
        config_options.update(
            scheduler_cls="srl.profiler.adapters.vllm.admission_scheduler.CalibrationScheduler",
            async_scheduling=True,
        )
        os.environ["SIMRL_CALIBRATION_WAVES"] = json.dumps(a.waves * a.rounds)
    try:
        model = vllm.LLM(
            model=str(a.checkpoint),
            **config_options,
            tensor_parallel_size=a.tp,
            **({"all2all_backend": a.all2all_backend} if a.all2all_backend else {}),
            enable_expert_parallel=a.ep,
            seed=a.seed,
            worker_cls="srl.profiler.adapters.vllm.workload_worker.WorkloadWorker",
        )
    finally:
        if a.waves:
            if previous is None:
                os.environ.pop("SIMRL_CALIBRATION_WAVES", None)
            else:
                os.environ["SIMRL_CALIBRATION_WAVES"] = previous
    params = sampling_params(model, a, vllm)
    config = model.llm_engine.vllm_config
    ranks = model.collective_rpc("simrl_workload_inventory", args=(str(out),))
    domain = dict(
        config=hashlib.sha256((a.checkpoint / "config.json").read_bytes()).hexdigest(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        vllm=vllm.__version__,
        dtype=str(config.model_config.dtype),
        graph_mode=str(config.compilation_config.cudagraph_mode),
        compile_config=str(config.compilation_config.compute_hash()),
        tp=a.tp,
        async_scheduling=config.scheduler_config.async_scheduling,
        prefix_cache=config.cache_config.enable_prefix_caching,
        ranks=sorted(ranks, key=lambda v: v["rank"]),
    )
    if a.ep:
        domain["ep"] = True
    calls = []
    for cycle, offset, inputs in batches(model, data, a):
        chat = isinstance(inputs[0], list)
        if not all(isinstance(x, list if chat else str) for x in inputs):
            raise ValueError("Supply chat messages or plain text consistently within a call.")
        folder = out / str(len(calls))
        folder.mkdir()
        model.collective_rpc(
            "simrl_workload_start",
            args=(
                str(folder),
                a.sample_kernels,
                a.sample_dispatch,
                str(a.submission_probe.resolve()) if a.submission_probe else None,
            ),
        )
        try:
            t0 = time.perf_counter()
            fn = model.chat if chat else model.generate
            options = {"chat_template_kwargs": a.chat_template_kwargs} if chat and a.chat_template_kwargs else {}
            outputs = fn(inputs, sampling_params=params, use_tqdm=False, **options)
            elapsed_ms = (time.perf_counter() - t0) * 1000
        finally:
            model.collective_rpc("simrl_workload_end")
        if len(outputs) != len(inputs) or not all(
            r.finished and r.outputs and all(o.finish_reason for o in r.outputs) for r in outputs
        ):
            raise RuntimeError("Incomplete generation.")
        request_results = [
            dict(
                row=a.start + offset + i,
                request_id=r.request_id,
                prompt_digest=digest(inputs[i]),
                prompt_tokens=len(r.prompt_token_ids),
                completions=[dict(tokens=len(o.token_ids), finish=o.finish_reason) for o in r.outputs],
            )
            for i, r in enumerate(outputs)
        ]
        calls.append(
            dict(cycle=cycle, folder=folder.name, api="chat" if chat else "generate", requests=request_results)
        )
        write(folder / "wall.json", dict(elapsed_ms=elapsed_ms))
        print(f"Completed {folder.name}: {len(inputs)} requests, {elapsed_ms:.1f} ms", flush=True)
    write(
        out / "workload.json",
        dict(
            schema="workload.capture.v1",
            domain=domain,
            sampled=a.sample_kernels,
            calibration_waves=a.waves,
            sampled_routes=a.sample_routes,
            submission_probe=bool(a.submission_probe),
            submission_pass=a.submission_pass,
            calls=calls,
            dataset=str(a.dataset),
            column=a.column,
            seed=a.seed,
            sampling=dict(
                temperature=params.temperature,
                top_p=params.top_p,
                top_k=params.top_k,
                max_tokens=params.max_tokens,
                ignore_eos=params.ignore_eos,
            ),
        ),
    )


if __name__ == "__main__":
    collect(sys.argv[1:])
