"""Run supervised Megatron calibration or held out measurements under torchrun."""

from __future__ import annotations

import argparse
import json
import os
import time
from functools import wraps
from pathlib import Path


def _read(path):
    return json.loads(Path(path).read_text())


def _intermediate_batch(batch: dict) -> tuple:
    """Pass the local token geometry to positional encoders without enabling a stage-local loss."""
    return (
        batch["tokens"],
        None,
        None,
        batch.get("attention_mask"),
        batch["position_ids"],
        batch.get("cu_seqlens"),
        batch.get("cu_seqlens_argmin"),
        batch.get("max_seqlen"),
        batch.get("cu_seqlens_unpadded"),
        batch.get("cu_seqlens_unpadded_argmin"),
    )


def run(deployment, data, plans, output, mode, *, program=None):
    import torch

    from .launch import _normalize_flash_attn_version, build_config

    _normalize_flash_attn_version()
    from contextlib import ExitStack

    from megatron.bridge import AutoBridge
    from megatron.bridge.training import gpt_step
    from megatron.bridge.training.callbacks import Callback
    from megatron.bridge.training.pretrain import pretrain
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel import schedules

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    output.mkdir(parents=True, exist_ok=True)
    tp, dp = deployment["tp"], deployment["dp"]
    pp = deployment.get("pp", 1)
    if deployment.get("cp", 1) != 1 or deployment.get("vpp", 1) not in (None, 1):
        raise ValueError("Calibration requires CP=1 and noninterleaved pipeline stages.")
    if int(os.environ["WORLD_SIZE"]) != tp * pp * dp:
        raise ValueError("The training launcher world size differs from its calibration plan.")
    checkpoint = _read(Path(deployment["checkpoint"]) / "config.json")
    text = checkpoint.get("text_config", checkpoint)
    from .policy_batches import prepare

    micro_size = deployment.get("micro_batch_size", 1)
    micro_count = deployment.get("num_microbatches", 1)
    batches, local_layouts = prepare(data, plans, rank, deployment)
    cfg = build_config(
        dict(
            run_dir=str(output),
            recipe=deployment["recipe"],
            model_path=deployment["checkpoint"],
            parallelism=dict(tp=tp, pp=pp, cp=1, ep=deployment["ep"], world_size=tp * pp * dp),
            micro_batch_size=micro_size,
            global_batch_size=dp * micro_size * micro_count,
            num_microbatches=micro_count,
            seq_length=deployment["seq_length"],
            recompute=deployment.get("recompute", "none"),
            train_iters=len(plans),
            warmup_steps=deployment["warmup"],
            vocab_size=text["vocab_size"],
            distributed_optimizer=True,
            attention_backend="flash",
            packing=deployment["packing"],
            **(
                {
                    k: deployment[k]
                    for k in (
                        "recompute_method",
                        "recompute_num_layers",
                        "recompute_modules",
                        "optimizer_cpu_offload",
                        "optimizer_offload_fraction",
                        "overlap_cpu_optimizer_d2h_h2d",
                    )
                    if k in deployment
                }
            ),
            mtp_num_layers=0,
        )
    )
    if pp > 1:
        cfg.model.variable_seq_lengths = deployment.get("variable_seq_lengths", True)
        if cfg.model.variable_seq_lengths:
            # Megatron rejects the allgather dispatcher with varying lengths, even on dense recipes.
            cfg.model.moe_token_dispatcher_type = "alltoall"
        elif any(
            micro["token_rows"] != deployment["seq_length"] * micro_size
            for row in local_layouts
            for micro in row["microbatches"]
        ):
            raise ValueError("Static pipeline buffers require a fixed physical sequence length.")
    if deployment.get("optimizer_state_dtype"):
        moment_dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[deployment["optimizer_state_dtype"]]
        cfg.optimizer.use_precision_aware_optimizer = True
        cfg.optimizer.exp_avg_dtype = cfg.optimizer.exp_avg_sq_dtype = moment_dtype
        # BF16 model weights can store only the remaining bits of their FP32 master copy.
        if not getattr(cfg.model, "fp8", None):
            cfg.optimizer.fp8_recipe = None
        cfg.optimizer.store_param_remainders = True
    cfg.model.register_pre_wrap_hook(AutoBridge.from_hf_pretrained(deployment["checkpoint"]).load_hf_weights)
    cfg.model.perform_initialization = False
    cursor = 0

    def get_batch(*args, **kwargs):
        nonlocal cursor
        if parallel_state.get_data_parallel_rank() != local_layouts[cursor // micro_count]["replica"]:
            raise ValueError("The native replica does not match its actual training example.")
        batch = batches[cursor].copy()
        cursor += 1
        return batch

    def event():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    class Timing(Callback):
        def __init__(self, cleanup):
            self.cleanup = cleanup
            self.probe = None
            self.active = False
            self.rows = []

        def wrap(self, obj, name, label):
            original = getattr(obj, name)
            own = name in vars(obj)

            @wraps(original)
            def timed(*args, **kwargs):
                if not self.active:
                    return original(*args, **kwargs)
                if self.probe:
                    self.probe.phase(label)
                begin = event()
                value = original(*args, **kwargs)
                self.times.setdefault(label, []).append((begin, event()))
                if self.probe:
                    self.probe.phase("sync")
                return value

            setattr(obj, name, timed)
            if own:
                self.cleanup.callback(setattr, obj, name, original)
            else:
                self.cleanup.callback(delattr, obj, name)

        def on_train_start(self, context):
            if mode in ("policy_windows", "program_compile", "program") or deployment.get("optimizer_cpu_offload"):
                # The clean run deliberately has no module hooks. Bind it to the same
                # deployment and runtime before its timestamps can enter a price table.
                environment = dict(
                    deployment=deployment,
                    device=torch.cuda.get_device_name(),
                    cuda=torch.version.cuda,
                    torch_version=torch.__version__,
                    rank=rank,
                )
                if pp > 1:
                    from .capture_hooks import pipeline_device

                    environment["pipeline_device"] = pipeline_device()
                if deployment.get("optimizer_cpu_offload"):
                    from .optimizer_probe import optimizer_host, optimizer_placement

                    environment["optimizer_host"] = optimizer_host()
                    if program is not None:
                        from srl.cost.training.megatron.program.record import check_optimizer_host
                        from srl.cost.training.megatron.program.runtime import TrainingProgram
                        from srl.cost.training.optimizer_offload import placement_digest

                        frozen = TrainingProgram.load(program).ranks[rank]
                        if any(frozen[k] != environment[k] for k in ("deployment", "device", "torch_version", "cuda")):
                            raise ValueError("Optimizer measurement and training deployment differ.")
                        check_optimizer_host(frozen, environment["optimizer_host"])
                        actual = optimizer_placement(context.optimizer)
                        if placement_digest(actual) != placement_digest(frozen["placement"]):
                            raise ValueError("Optimizer bucket layout differs from the training inventory.")
                (output / f"program-environment-{rank}.json").write_text(json.dumps(environment))
            if mode in ("program", "program_compile"):
                from .capture_hooks import CompilerCapture
                from .program_capture import ProgramCapture

                if mode == "program":
                    self.probe = ProgramCapture(context, output, rank, deployment)
                else:
                    self.probe = CompilerCapture(context, output, rank)
                self.cleanup.callback(self.probe.close)
            elif mode == "policy_windows":
                from .window_capture import StepWindowCapture

                self.probe = StepWindowCapture(output, rank, pipeline=pp > 1)
                self.cleanup.callback(self.probe.close)
            self.wrap(context.optimizer, "step", "optimizer")

        def on_train_step_start(self, context):
            torch.cuda.synchronize()
            self.times = {}
            self.active = True
            self.start = time.perf_counter()
            if self.probe:
                i = len(self.rows)
                self.probe.begin(i, local_layouts[i])

        def on_train_step_end(self, context):
            torch.cuda.synchronize()
            wall = (time.perf_counter() - self.start) * 1000
            self.active = False
            if mode == "policy_windows":
                self.probe.end()
            if cursor != (len(self.rows) + 1) * micro_count:
                raise ValueError("A training step consumed a different number of microbatches.")
            self.rows.append(
                dict(
                    wall_ms=wall,
                    phases_ms={k: sum(a.elapsed_time(b) for a, b in pairs) for k, pairs in self.times.items()},
                    layout=local_layouts[len(self.rows)],
                )
            )
            (output / f"measured-{rank}.json").write_text(json.dumps(self.rows))
            if self.probe and mode != "policy_windows":
                self.probe.end()

    with ExitStack() as cleanup:
        callback = Timing(cleanup)
        cleanup.callback(setattr, gpt_step, "get_batch_from_iterator", gpt_step.get_batch_from_iterator)
        gpt_step.get_batch_from_iterator = get_batch
        if pp > 2:
            original_batch = gpt_step.get_batch

            @wraps(original_batch)
            def pipeline_batch(*args, **kwargs):
                if parallel_state.is_pipeline_first_stage() or parallel_state.is_pipeline_last_stage():
                    return original_batch(*args, **kwargs)
                # Bridge skips its data iterator here. Each rank already owns the same replica's inputs.
                return _intermediate_batch(get_batch())

            cleanup.callback(setattr, gpt_step, "get_batch", original_batch)
            gpt_step.get_batch = pipeline_batch
        if deployment["packing"] == "thd":
            from megatron.core.packed_seq_params import PackedSeqParams

            def packed(batch):
                cu, maximum = batch["cu_seqlens"], batch["max_seqlen"]
                return PackedSeqParams(
                    qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=maximum, max_seqlen_kv=maximum
                )

            cleanup.callback(setattr, gpt_step, "get_packed_seq_params", gpt_step.get_packed_seq_params)
            gpt_step.get_packed_seq_params = packed
        callback.wrap(schedules, "forward_step", "forward")
        callback.wrap(schedules, "backward_step", "backward")
        pretrain(config=cfg, forward_step_func=gpt_step.forward_step, callbacks=[callback])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--batches", type=Path, required=True)
    parser.add_argument("--layouts", type=Path, required=True)
    parser.add_argument("--warmup-batches", type=Path)
    parser.add_argument("--warmup-layouts", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-program", type=Path, help="Validate optimizer placement before measuring.")
    parser.add_argument(
        "--mode",
        choices=(
            "program",
            "program_compile",
            "policy_measure",
            "policy_windows",
        ),
        required=True,
    )
    args = parser.parse_args()
    deployment = _read(args.deployment)
    data, plans = _read(args.batches), _read(args.layouts)
    if bool(args.warmup_batches) != bool(args.warmup_layouts):
        parser.error("Both warmup batches and their layouts are required together.")
    if args.warmup_batches:
        warm = _read(args.warmup_batches)
        warm_plans = _read(args.warmup_layouts)
        if warm["pad"] != data["pad"] or len(warm_plans) != len(warm["steps"]):
            raise ValueError("Warmup examples do not agree with the collator layout.")
        data["steps"] = warm["steps"] + data["steps"]
        plans = warm_plans + plans
    if len(data["steps"]) != len(plans):
        raise ValueError("Expected one plan per global training step.")
    if args.limit is not None:
        if args.limit < 1:
            parser.error("The step limit must be positive.")
        plans, data["steps"] = plans[: args.limit], data["steps"][: args.limit]
    if args.check_program and (args.mode != "policy_measure" or not deployment.get("optimizer_cpu_offload")):
        parser.error("A program check requires a measurement with CPU offload.")
    run(deployment, data, plans, args.output, args.mode, program=args.check_program)


if __name__ == "__main__":
    main()
