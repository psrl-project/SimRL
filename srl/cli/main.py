"""Hydra-based CLI entrypoint for SimRL."""

from __future__ import annotations

import inspect
import os
from collections import Counter
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from .._logging import setup_logging, srl_logger
from ..component.coordinator import LifecycleCost
from ..component.recompute.cost import (
    AnalyticalRecomputeCost,
    FittedForwardRecomputeCost,
    FixedRecomputeCost,
    RecomputeCostModel,
    TrainingForwardRecomputeCost,
)
from ..component.sync.cost import FixedSyncCost, SyncCostModel
from ..config import register_configs
from ..config.policies import preset_config
from ..cost.rollout import (
    ROLLOUT_MODEL_REGISTRY,
    DistServe,
    RolloutCostModel,
    UnifiedRoofline,
)
from ..cost.rollout.kv_cache import (
    KvCacheGeometry,
    KvCacheLayout,
    LinearStateSpec,
    kv_blocks_from_memory,
    parameter_bytes_from_checkpoint,
)
from ..cost.rollout.kv_probe import probe_kv_capacity
from ..cost.training import (
    TRAINING_MODEL_REGISTRY,
    AnalyticalTrainingCost,
    FixedTrainingCost,
    LinearTrainingCost,
    TrainingCostModel,
    TrainingParallelism,
)
from ..policy.base import StalenessPolicy
from ..policy.registry import POLICY_REGISTRY
from ..profiler.hf import load_hf_model_descriptor
from ..profiler.schema import Parallelism, mib_to_bytes
from ..simulator import SimConfig, Simulator
from ..simulator.elastic import ElasticConfig
from ..simulator.measure import gated_values
from ..telemetry.manifest import code_state, write_manifest
from ..telemetry.store import JsonlStore
from ..visualizer.plots import SimPlotter
from ..workload.agentic import AgenticWorkload, read_agentic_trace
from ..workload.agentic.fit import AgenticWorkloadFit
from ..workload.collect.sharding import read_trace_header
from ..workload.distributions import bimodal, fixed, lognormal, normal, powerlaw, uniform
from ..workload.fit import WorkloadFit
from ..workload.grouped import GroupedWorkload
from ..workload.trace import read_group_trace

register_configs()


def _rollout_parallelism(cfg: DictConfig) -> Parallelism:
    value = cfg.get("parallelism", {})
    return Parallelism(
        tp=value.get("tp", 1),
        pp=value.get("pp", 1),
        dp=value.get("dp", 1),
        cp=value.get("cp", 1),
    )


def _build_composed_rollout(cfg: DictConfig, parallelism: Parallelism) -> RolloutCostModel:
    """Build a ComposedRollout from measured kernel tables."""
    from ..cost.kernel.database import KernelDatabase
    from ..cost.kernel.model_ops import ModelOps
    from ..cost.rollout.composed import ComposedRollout

    for field in ("kernel_table_root", "gpu", "model_path"):
        if not cfg.get(field, ""):
            raise ValueError(f"rollout_cost.{field} is required for the composed model.")
    database = KernelDatabase.from_root(
        cfg.kernel_table_root,
        gpu=cfg.gpu,
        utility_surface=cfg.get("utility_surface", "pchip"),
    )
    ops = ModelOps.from_checkpoint(cfg.model_path, tensor_parallel=parallelism.tp)
    return ComposedRollout(
        database,
        ops,
        tensor_parallel=parallelism.tp,
        stride=cfg.get("decode_integration_stride", 1024),
        attention_backend=cfg.get("attention_backend", "") or None,
        saturation_step_threshold=cfg.get("saturation_step_threshold", 1 << 62),
        prefill_attention=cfg.get("prefill_attention", "chunk_work"),
        decode_comm_backend=cfg.get("decode_comm_backend", "") or None,
    )


def build_rollout_cost(cfg: DictConfig) -> RolloutCostModel:
    """Instantiate a rollout cost model from config."""
    name = cfg.get("name", "roofline")
    artifact_path = cfg.get("artifact_path", "")
    parallelism = _rollout_parallelism(cfg)
    model_type = ROLLOUT_MODEL_REGISTRY.get(name)
    if model_type is None:
        raise ValueError(f"Unknown rollout cost model: {name!r}.")
    if name == "composed":
        model = _build_composed_rollout(cfg, parallelism)
        model.parallelism = parallelism
        return model
    if name == "program" and not artifact_path:
        raise ValueError("rollout_cost.artifact_path is required for a rollout program.")
    if artifact_path:
        options = {"allow_approximation": cfg.get("allow_approximation", False)} if name == "program" else {}
        model = model_type.from_artifact(artifact_path, parallelism, **options)
        if name == "program" and cfg.get("model_path"):
            model.check_checkpoint(cfg.model_path)
    elif name == "roofline":
        model = UnifiedRoofline(
            F=cfg.get("F", 0.005),
            W=cfg.get("W", 0.001),
            G=cfg.get("G", 0.0001),
            A_p=cfg.get("A_p", 0.0),
            A_d=cfg.get("A_d", 1e-7),
            b=cfg.get("b", 16),
        )
    elif name == "psrl":
        raise ValueError("rollout_cost.artifact_path is required for psrl.")
    elif name == "distserve":
        model = DistServe(
            h=cfg.get("h", 4096),
            m=cfg.get("m", 11008),
            C1=cfg.get("C1", 0.0),
            C2=cfg.get("C2", 0.0),
            C3=cfg.get("C3", 0.0),
            C4=cfg.get("C4", 0.0),
            C5=cfg.get("C5", 0.0),
            b=cfg.get("b", 16),
            F=cfg.get("F", 0.0),
        )
    else:
        raise AssertionError(f"Unhandled rollout cost registry entry: {name!r}.")
    model.prefill_attention = cfg.get("prefill_attention", "chunk_work")
    # The fleet builder reads this to label each instance with the TP degree it
    # actually runs at. The fitted models do not carry parallelism otherwise, and
    # a default of TP1 mislabels every TP2 deployment in the instance-load plot.
    model.parallelism = parallelism
    return model


def build_policy(cfg: DictConfig, max_inflight: int | None = None) -> StalenessPolicy:
    """Instantiate a staleness policy from its preset config."""
    build = getattr(cfg, "build", None)
    if callable(build):
        return build(max_inflight=max_inflight)
    name = cfg.get("name", "psrl")
    cls = POLICY_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"Unknown policy: {name!r}.")
    params = inspect.signature(cls.__init__).parameters
    fields = {name for name, param in params.items() if name != "self" and param.kind is param.POSITIONAL_OR_KEYWORD}
    kwargs = {key: value for key, value in cfg.items() if key in fields and key != "max_inflight"}
    if "max_inflight" in fields:
        kwargs["max_inflight"] = max_inflight
    policy = cls(**kwargs)
    policy.name = name
    return policy


def build_distribution(cfg: DictConfig) -> list[int]:
    """Generate a list of lengths from a single distribution config."""
    name = cfg.get("name", "uniform")
    n = cfg.get("n", 200)
    seed = cfg.get("seed", 42)
    if name == "uniform":
        return uniform(n, cfg.get("lo", 50), cfg.get("hi", 200), seed=seed)
    if name == "bimodal":
        return bimodal(
            n,
            cfg.get("short_len", 50),
            cfg.get("long_len", 500),
            cfg.get("long_frac", 0.25),
            seed=seed,
        )
    if name == "lognormal":
        return lognormal(
            n,
            cfg.get("mu", 4.0),
            cfg.get("sigma", 1.0),
            lo=cfg.get("lo", 1),
            hi=cfg.get("hi", None),
            seed=seed,
        )
    if name == "normal":
        return normal(
            n,
            cfg.get("mu", 512.0),
            cfg.get("sigma", 128.0),
            lo=cfg.get("lo", 1),
            hi=cfg.get("hi", None),
            seed=seed,
        )
    if name == "powerlaw":
        return powerlaw(
            n, cfg.get("alpha", 2.0), cfg.get("lo", 10), cfg.get("hi", 1000), seed=seed
        )
    if name == "fixed":
        return fixed(n, cfg.get("lo", 512), seed=seed)
    raise ValueError(f"Unknown workload distribution: {name!r}.")


def _trace_path(cfg: DictConfig, source: str) -> str:
    """Read `cfg.trace.path`, raising if it is unset."""
    path = cfg.trace.get("path", "")
    if not path:
        raise ValueError(f"workload.trace.path is required when workload.source is {source}.")
    return path


def _build_fit_workload(cfg: DictConfig) -> GroupedWorkload:
    """Fit a statistical model from a small real seed trace and sample a larger one."""
    path = _trace_path(cfg, "fit")
    header = read_trace_header(path)
    if "max_output_tokens" not in header:
        raise ValueError(
            f"Trace {path!r} is missing max_output_tokens in its header, required to fit "
            "workload.source=fit's truncation point mass."
        )
    seed_groups = read_group_trace(path, n_groups=cfg.trace.get("n_groups", 0))
    fitted = WorkloadFit.fit(
        seed_groups,
        prompt_mode=cfg.fit.get("prompt_mode", "exact"),
        group_mode=cfg.fit.get("group_mode", "exact"),
        max_output_tokens=int(header["max_output_tokens"]),
    )
    n_groups = cfg.fit.get("n_groups", 0) or len(seed_groups)
    sampled = fitted.sample(n_groups=n_groups, seed=cfg.fit.get("seed", 42))
    return GroupedWorkload.from_groups(sampled)


def _build_agentic_fit_workload(cfg: DictConfig) -> AgenticWorkload:
    """Fit a statistical model from a small real agentic seed trace and sample a larger one."""
    path = _trace_path(cfg, "agentic_fit")
    seed_groups = read_agentic_trace(path, n_groups=cfg.trace.get("n_groups", 0))
    fitted = AgenticWorkloadFit.fit(
        seed_groups,
        prompt_mode=cfg.agentic_fit.get("prompt_mode", "exact"),
        turn_count_mode=cfg.agentic_fit.get("turn_count_mode", "exact"),
        next_gen_len_mode=cfg.agentic_fit.get("next_gen_len_mode", "exact"),
        tool_tokens_mode=cfg.agentic_fit.get("tool_tokens_mode", "exact"),
        tool_latency_mode=cfg.agentic_fit.get("tool_latency_mode", "exact"),
    )
    n_groups = cfg.agentic_fit.get("n_groups", 0) or len(seed_groups)
    sampled = fitted.sample(n_groups=n_groups, seed=cfg.agentic_fit.get("seed", 42))
    return AgenticWorkload.from_groups(sampled)


def build_workload(cfg: DictConfig) -> GroupedWorkload | AgenticWorkload:
    """Build the simulator's workload source from config."""
    source = cfg.get("source", "distributions")
    if source == "distributions":
        return GroupedWorkload.from_lengths(
            build_distribution(cfg.prompt),
            build_distribution(cfg.output),
        )
    if source == "trace":
        path = _trace_path(cfg, source)
        return GroupedWorkload.from_trace(path, n_groups=cfg.trace.get("n_groups", 0))
    if source == "agentic":
        path = _trace_path(cfg, source)
        return AgenticWorkload.from_trace(path, n_groups=cfg.trace.get("n_groups", 0))
    if source == "fit":
        return _build_fit_workload(cfg)
    if source == "agentic_fit":
        return _build_agentic_fit_workload(cfg)
    raise ValueError(f"Unknown workload source: {source!r}.")


def build_training_cost(cfg: DictConfig) -> TrainingCostModel:
    """Instantiate composable training latency and memory models."""
    name = cfg.get("name", "fixed")
    if name == "fixed":
        return FixedTrainingCost(
            cfg.get("latency_s", 1.0),
            cfg.get("peak_memory_bytes", 0),
        )
    if name == "analytical":
        return AnalyticalTrainingCost(
            model_params=cfg.get("model_params", 0),
            peak_flops=cfg.get("peak_flops", 312e12),
            memory_bandwidth=cfg.get("memory_bandwidth", 2e12),
            overhead_factor=cfg.get("overhead_factor", 1.1),
            bytes_per_parameter=cfg.get("bytes_per_parameter", 16.0),
        )
    if name == "linear":
        return LinearTrainingCost(
            cfg.get("time_per_token", 1e-4),
            cfg.get("base_memory_bytes", 0),
        )
    if name == "program":
        from ..cost.training.megatron.program.adapter import ProgramTrainingCost

        if not cfg.get("artifact_path"):
            raise ValueError("training_cost.artifact_path is required for program.")
        return ProgramTrainingCost.from_artifact(
            cfg.artifact_path, build_training_parallelism(cfg), peak_memory_bytes=cfg.get("peak_memory_bytes", 0),
            track_visits=cfg.get("track_visits", False),
            allow_approximation=cfg.get("allow_approximation", False),
        )
    if name == "composed":
        return _build_composed(cfg)
    model_type = TRAINING_MODEL_REGISTRY.get(name)
    if model_type is not None:
        artifact_path = cfg.get("artifact_path", "")
        if not artifact_path:
            raise ValueError(f"training_cost.artifact_path is required for {name}.")
        selectors = {
            "parameter_dtype": cfg.get("parameter_dtype", "bf16"),
            "gradient_dtype": cfg.get("gradient_dtype", "fp32"),
            "optimizer_state_dtype": cfg.get("optimizer_state_dtype", "fp32"),
            "extrapolate": list(cfg.get("extrapolate", [])) or None,
        }
        # Batching is an FSDP-only concept: profiling measures uniform shapes, and only
        # the FSDP model owns a planner that turns real trajectory lengths into
        # microbatches. Passing these to a model without a planner is a TypeError, so the
        # arguments are selected by what the model actually accepts rather than sent to
        # every registry entry.
        parameters = inspect.signature(model_type.from_artifact).parameters
        # FSDP2 shards optimizer state unconditionally, so it has no
        # `distributed_optimizer` selector at all and rejects one as unknown.
        if "distributed_optimizer" in parameters:
            selectors["distributed_optimizer"] = cfg.get("distributed_optimizer", True)
        if "batching_mode" in parameters:
            selectors["batching_mode"] = cfg.get("batching_mode", "pad_to_max")
        if "max_tokens_per_rank" in parameters:
            selectors["max_tokens_per_rank"] = cfg.get("max_tokens_per_rank", None)
        # An FSDP cell is a measurement of ONE mesh, so a multi-mesh artifact cannot infer
        # which one to answer for. These reach `from_artifact` through its **selectors, so
        # they are invisible to the signature check above and are passed by name.
        for field in (
            "shard_size",
            "replicate_size",
            "optimizer_offload",
            "reshard_after_forward",
            "sequence_parallel",
            "gdn_impl",
            "packing",
        ):
            value = cfg.get(field, None)
            if value is not None and "selectors" in parameters:
                selectors[field] = value
        if "allow_pp_extrapolation" in parameters:
            selectors["allow_pp_extrapolation"] = cfg.get("allow_pp_extrapolation", False)
        if "allow_context_parallel" in parameters:
            selectors["allow_context_parallel"] = cfg.get("allow_context_parallel", False)
        return model_type.from_artifact(artifact_path, **selectors)
    raise ValueError(f"Unknown training cost model: {name!r}.")


def _build_composed(cfg: DictConfig) -> TrainingCostModel:
    """Dispatch the kernel-composed cost to the framework the schedule names."""
    schedule = str(cfg.get("schedule", "fsdp")).lower()
    if schedule == "fsdp":
        return _build_composed_fsdp(cfg)
    if schedule == "1f1b":
        return _build_composed_megatron(cfg)
    raise ValueError(
        f"training_cost.name=composed covers schedule 'fsdp' and '1f1b', got {schedule!r}."
    )


def _load_framework_calibration(
    cfg: DictConfig,
    *,
    recompute: str,
    packing: str,
    tensor_parallel: int,
    dtype: str,
):
    """Load the 1f1b calibration and refuse one written for another configuration.

    The file names its model, framework build and traced switches; applying it to a
    different schedule would silently carry one traced population's overhead to another.
    """
    from pathlib import Path

    from ..cost.training.framework_calibration import FrameworkCalibration

    path = str(cfg.get("framework_calibration_path", "") or "")
    if not path:
        return None
    calibration = FrameworkCalibration.from_json(path)
    if Path(calibration.model).resolve() != Path(str(cfg.model_path)).resolve():
        raise ValueError(
            f"training_cost.framework_calibration_path {path!r} was measured on "
            f"{calibration.model!r}, not on model_path {cfg.model_path!r}."
        )
    if calibration.framework != "megatron_bridge":
        raise ValueError(
            "The 1f1b composed cost needs a megatron_bridge calibration, got "
            f"{calibration.framework!r}."
        )
    calibration.require_compatible(
        recompute=recompute,
        packing=packing,
        tensor_parallel=tensor_parallel,
        dtype=dtype,
    )
    return calibration


def _build_composed_megatron(cfg: DictConfig) -> TrainingCostModel:
    """Build the graph-composed Megatron cost from measured kernel tables.

    Latency is the scheduled 1F1B graph; memory comes from the fitted Hydraulis artifact,
    because the 1F1B peak depends on stage occupancy and no analytic treatment of it is
    validated. `artifact_path` is therefore required, as the Hydraulis preset requires it.
    """
    import inspect

    from ..cost.kernel.database import KernelDatabase
    from ..cost.kernel.hardware import canonical_dtype
    from ..cost.training.megatron.cost import build_composed_megatron_cost
    from ..cost.training.megatron.fitted import HydraulisTrainingCost
    from ..cost.training.megatron.ops import MegatronTrainingOps

    for field in ("kernel_table_root", "gpu", "model_path", "artifact_path"):
        if not cfg.get(field, ""):
            raise ValueError(f"training_cost.{field} is required for composed 1F1B.")
    parallelism = cfg.get("parallelism", {})
    tp = int(parallelism.get("tp", 1))
    dp = int(parallelism.get("dp", 1))
    cp = int(parallelism.get("cp", 1))
    if cp > 1 and dp % cp != 0:
        raise ValueError(
            f"parallelism.cp {cp!r} must divide parallelism.dp {dp!r}: context parallelism "
            "is a subdivision of the data-parallel group."
        )
    model = load_hf_model_descriptor(cfg.model_path)
    recompute = str(cfg.get("activation_recompute", "none"))
    packing = str(cfg.get("packing", "thd"))
    parameter_dtype = canonical_dtype(str(cfg.get("parameter_dtype", "bf16")))
    calibration = _load_framework_calibration(
        cfg,
        recompute=recompute,
        packing=packing,
        tensor_parallel=tp,
        dtype=parameter_dtype,
    )
    ops = MegatronTrainingOps(
        model,
        tensor_parallel=tp,
        context_parallel=cp,
        dp=dp,
        recompute=recompute,
        dtype=parameter_dtype,
        gradient_dtype=canonical_dtype(str(cfg.get("gradient_dtype", "fp32"))),
        distributed_optimizer=bool(cfg.get("distributed_optimizer", True)),
        calibration=calibration,
    )
    database = KernelDatabase.from_root(
        cfg.kernel_table_root,
        gpu=cfg.gpu,
        utility_surface=str(cfg.get("utility_surface", "pchip")),
    )
    selectors = {
        "parameter_dtype": cfg.get("parameter_dtype", "bf16"),
        "gradient_dtype": cfg.get("gradient_dtype", "fp32"),
        "optimizer_state_dtype": cfg.get("optimizer_state_dtype", "fp32"),
        "extrapolate": list(cfg.get("extrapolate", [])) or None,
    }
    parameters = inspect.signature(HydraulisTrainingCost.from_artifact).parameters
    if "distributed_optimizer" in parameters:
        selectors["distributed_optimizer"] = cfg.get("distributed_optimizer", True)
    if "allow_pp_extrapolation" in parameters:
        selectors["allow_pp_extrapolation"] = cfg.get("allow_pp_extrapolation", False)
    if "allow_context_parallel" in parameters:
        selectors["allow_context_parallel"] = cfg.get("allow_context_parallel", False)
    fitted = HydraulisTrainingCost.from_artifact(cfg.artifact_path, **selectors)
    return build_composed_megatron_cost(
        model,
        database=database,
        ops=ops,
        memory_model=fitted.memory_model,
        packing=packing,
        charge_optimizer=bool(cfg.get("charge_optimizer", True)),
    )


def _build_composed_fsdp(cfg: DictConfig) -> TrainingCostModel:
    """Build the kernel-composed FSDP cost from measured kernel tables."""
    from ..cost.kernel.database import KernelDatabase
    from ..cost.kernel.hardware import canonical_dtype
    from ..cost.training.fsdp.builder import FsdpGraphBuilder
    from ..cost.training.fsdp.cost import build_composed_fsdp_cost
    from ..cost.training.fsdp.ops import FsdpTrainingOps
    from ..cost.training.microbatch import BatchingMode, MicrobatchPlanner

    for field in ("kernel_table_root", "gpu", "model_path"):
        if not cfg.get(field, ""):
            raise ValueError(f"training_cost.{field} is required for the composed model.")
    parallelism = cfg.get("parallelism", {})
    dp = int(parallelism.get("dp", 1))
    replicate = int(cfg.get("replicate_size", 1) or 1)
    shard = cfg.get("shard_size", None)
    if shard is not None and int(shard) * replicate != dp:
        raise ValueError(
            f"training_cost.shard_size {shard!r} x replicate_size {replicate!r} must equal "
            f"parallelism.dp {dp!r}."
        )
    mode = str(cfg.get("batching_mode", "pad_to_max"))
    if mode not in ("pad_to_max", "token_budget", "packed_no_pad"):
        raise ValueError(f"Unknown training_cost.batching_mode {mode!r}.")
    if mode == "token_budget" and not cfg.get("max_tokens_per_rank", None):
        raise ValueError("training_cost.batching_mode=token_budget needs max_tokens_per_rank.")
    model = load_hf_model_descriptor(cfg.model_path)
    packing = str(cfg.get("packing", "thd"))
    recompute = str(cfg.get("activation_recompute", "none"))
    sequence_parallel = int(cfg.get("sequence_parallel", 1) or 1)
    compute_dtype = canonical_dtype(str(cfg.get("parameter_dtype", "bf16")))
    gradient_dtype = canonical_dtype(str(cfg.get("gradient_dtype", "fp32")))
    state_dtype = canonical_dtype(str(cfg.get("optimizer_state_dtype", "fp32")))
    gdn_impl = str(cfg.get("gdn_impl", "fla"))
    host_stall = None
    offload_s_per_parameter = None
    calibration_path = str(cfg.get("host_calibration_path", ""))
    if calibration_path:
        from ..cost.training.fsdp.host import HostCalibration

        calibration = HostCalibration.from_json(calibration_path)
        host_stall = calibration.stall_for(gdn_impl)
        offload_s_per_parameter = calibration.offload_s_per_parameter
    operations = {
        "recompute": recompute,
        "dtype": compute_dtype,
        "gradient_dtype": gradient_dtype,
        "layout": packing,
        "gdn_impl": gdn_impl,
        "sequence_parallel": sequence_parallel,
        "optimizer_offload": bool(cfg.get("optimizer_offload", False)),
    }
    if host_stall is not None:
        operations["host_stall"] = host_stall
    if offload_s_per_parameter is not None:
        operations["offload_s_per_parameter"] = offload_s_per_parameter
    ops = FsdpTrainingOps(model, **operations)
    planner: MicrobatchPlanner | None = None
    if mode == "token_budget":
        planner = MicrobatchPlanner(
            BatchingMode.TOKEN_BUDGET,
            max_tokens_per_rank=int(cfg.max_tokens_per_rank),
            packed_layout=packing == "thd",
        )
    elif mode == "pad_to_max":
        planner = MicrobatchPlanner(BatchingMode.PAD_TO_MAX)
    else:
        planner = MicrobatchPlanner(BatchingMode.PACKED_NO_PAD)
    builder = FsdpGraphBuilder(
        ops,
        world_size=dp,
        replicate_size=replicate,
        sequence_parallel=sequence_parallel,
        reshard_after_forward=bool(cfg.get("reshard_after_forward", True)),
        packing=packing,
        planner=planner,
    )
    database = KernelDatabase.from_root(
        cfg.kernel_table_root,
        gpu=cfg.gpu,
        utility_surface=str(cfg.get("utility_surface", "pchip")),
        interpolate_gemm_k_axis=bool(cfg.get("interpolate_gemm_token_axis", False)),
    )
    return build_composed_fsdp_cost(
        model,
        database=database,
        builder=builder,
        world_size=dp,
        replicate_size=replicate,
        compute_dtype=compute_dtype,
        gradient_dtype=gradient_dtype,
        state_dtype=state_dtype,
        optimizer_offload=bool(cfg.get("optimizer_offload", False)),
        recompute=recompute,
        packing=packing,
        gdn_impl=str(cfg.get("gdn_impl", "fla")),
    )


def build_training_parallelism(cfg: DictConfig) -> TrainingParallelism:
    """Build the simulator's explicit training topology."""
    value = cfg.get("parallelism", {})
    layout = value.get("pipeline_layout", None)
    return TrainingParallelism(
        tp=value.get("tp", 1),
        pp=value.get("pp", 1),
        dp=value.get("dp", 1),
        cp=value.get("cp", 1),
        ep=value.get("ep", 1),
        pipeline_layout=tuple(layout) if layout else None,
    )


def build_sync_cost(cfg: DictConfig) -> SyncCostModel:
    """Instantiate a sync cost model from config."""
    name = cfg.get("name", "fixed")
    if name == "fixed":
        return FixedSyncCost(sync_time=cfg.get("sync_time", 0.0))
    raise ValueError(f"Unknown sync cost model: {name!r}.")


def build_placement(cfg: DictConfig) -> dict:
    """Return the `SimConfig` placement fields for a `placement` node."""
    return {"shared_gpus": int(cfg.get("shared_gpus", 0))}


def build_lifecycle(cfg: DictConfig) -> LifecycleCost:
    """Return the `LifecycleCost` a `lifecycle` node declares."""
    return LifecycleCost(
        rollout_sleep_s=float(cfg.get("rollout_sleep_s", 0.0)),
        rollout_wake_s=float(cfg.get("rollout_wake_s", 0.0)),
        training_sleep_s=float(cfg.get("training_sleep_s", 0.0)),
        training_wake_s=float(cfg.get("training_wake_s", 0.0)),
    )


def build_elastic(cfg: DictConfig) -> ElasticConfig:
    """Return the `ElasticConfig` an `elastic` node declares. Disabled by default, which
    keeps `Simulator._maybe_elastic` unconsulted."""
    tp_degrees = cfg.get("tp_degrees")
    return ElasticConfig(
        enabled=bool(cfg.get("enabled", False)),
        planner=cfg.get("planner", "none"),
        planner_args=dict(cfg.get("planner_args", {}) or {}),
        tp_degrees=tuple(int(d) for d in tp_degrees) if tp_degrees is not None else None,
        n_gpus=int(cfg["n_gpus"]) if cfg.get("n_gpus") is not None else None,
        kv_blocks_per_tp={
            int(k): int(v) for k, v in (cfg.get("kv_blocks_per_tp") or {}).items()
        },
        initial_tp=int(cfg["initial_tp"]) if cfg.get("initial_tp") is not None else None,
    )


def _recompute_geometry(
    training_cost: TrainingCostModel,
    model_path: str,
) -> tuple[int, int, int]:
    """Return `(hidden_size, vocab_size, parameter_count)` for the forward share.

    These describe the model whose fitted training curve `training_forward`
    scales, so they are read from that fit rather than configured. A configured
    triple is a per-model constant that survives a model change in silence: the
    unembedding correction would then describe one architecture while the curve
    it multiplies describes another.

    The artifact is preferred because it is the curve being corrected. The
    checkpoint is the fallback for a training model with no fit behind it
    (`fixed`, `analytical`, `linear`), where there is no artifact to read and the
    actor's checkpoint is the same model either way.

    Args:
        training_cost: The model pricing the optimizer step.
        model_path: Checkpoint the run already names, used only when the
            training model carries no descriptor.

    Raises:
        ValueError: If neither source is available, or either one is missing a
            field. Never defaults: a wrong geometry here is silent.
    """
    descriptor = training_cost.model
    source = "the training artifact"
    if descriptor is None:
        if not model_path:
            raise ValueError(
                "recompute_cost.name=training_forward needs the model's geometry, and "
                f"{type(training_cost).__name__} carries no architecture descriptor. "
                "Either fit the training cost from an artifact, or name a checkpoint "
                "under rollout_cost.model_path or rollout.kv_cache_sizing.model_path."
            )
        descriptor = load_hf_model_descriptor(model_path)
        source = f"the checkpoint at {model_path}"

    hidden_size = descriptor.hidden_size
    vocab_size = descriptor.extra.get("vocab_size")
    parameter_count = descriptor.parameter_count
    missing = [
        name
        for name, value in (
            ("hidden_size", hidden_size),
            ("vocab_size", vocab_size),
            ("parameter_count", parameter_count),
        )
        if not value
    ]
    if missing:
        raise ValueError(
            f"{source} does not carry {', '.join(missing)}, which the training_forward "
            "model needs to correct the forward share for the unembedding."
        )
    srl_logger.info(
        "Log-prob forward share from %s: hidden_size=%d, vocab_size=%d, parameters=%d.",
        source,
        hidden_size,
        vocab_size,
        parameter_count,
    )
    return int(hidden_size), int(vocab_size), int(parameter_count)


def build_recompute_cost(
    cfg: DictConfig,
    training_cost: TrainingCostModel,
    model_path: str = "",
) -> RecomputeCostModel:
    """Instantiate a recompute cost model from config.

    Args:
        cfg: The `recompute_cost` config block.
        training_cost: The model pricing the optimizer step. The
            `training_forward` model prices the log-prob pass as a fraction of
            it, so the two cannot disagree about topology or sequence lengths.
        model_path: Checkpoint to read the architecture from when the training
            model carries no descriptor of its own.
    """
    name = cfg.get("name", "fixed")
    if name == "fixed":
        return FixedRecomputeCost(time_per_token=cfg.get("time_per_token", 0.0))
    if name == "analytical":
        return AnalyticalRecomputeCost(
            model_params=cfg.get("model_params", 0),
            peak_flops=cfg.get("peak_flops", 312e12),
            overhead_factor=cfg.get("overhead_factor", 1.1),
        )
    if name == "training_forward":
        hidden_size, vocab_size, parameter_count = _recompute_geometry(
            training_cost,
            model_path,
        )
        return TrainingForwardRecomputeCost(
            training_cost=training_cost,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            parameter_count=parameter_count,
        )
    if name == "training_forward_fitted":
        return FittedForwardRecomputeCost(training_cost)
    raise ValueError(f"Unknown recompute cost model: {name!r}.")


def _length_cap(value) -> int | None:
    if value is None:
        return None
    return int(value)


def _max_model_len(job: DictConfig | None) -> int:
    """The longest sequence the engine must hold.

    vLLM sizes its activation peak against `max_model_len`, and an agentic
    trajectory spends it turn by turn, so this has to be the deployment's own
    value. `job.max_model_len` states it directly; zero falls back to the sum of
    the per-dimension caps, which is only correct when those caps were chosen to
    add up to the engine's limit. Falls back to vLLM's own 32768 default when the
    job leaves every limit open.
    """
    if job is None:
        return 32768
    stated = int(job.get("max_model_len", 0) or 0)
    if stated > 0:
        return stated
    prompt = job.get("max_prompt_length", None)
    output = job.get("max_output_length", None)
    if prompt is None or output is None:
        return 32768
    return int(prompt) + int(output)


def _rollout_dtype(rollout_cost: DictConfig | None) -> str:
    """Weight dtype of the simulated engine, defaulting to bf16."""
    if rollout_cost is None:
        return "bfloat16"
    return str(rollout_cost.get("dtype", "bfloat16"))


def _resolve_mamba_mode(
    requested: str,
    is_hybrid: bool | None,
    prefix_caching: bool,
) -> str:
    """
    Resolve the configured mamba cache mode against the model and prefix caching.

    Args:
        requested (str): `auto`, `off`, `none` or `align`.
        is_hybrid (bool | None): Whether the model has linear-attention layers.
            None when the model is unknown, as on the literal path.
        prefix_caching (bool): Whether the engine reuses KV blocks.

    Returns:
        str: `off`, `none` or `align`.

    Raises:
        ValueError: If the mode is unknown, names a lifecycle on a dense model,
            or requests `align` without prefix caching.
    """
    if requested == "auto":
        if not is_hybrid:
            return "off"
        return "align" if prefix_caching else "none"
    if requested == "off":
        return "off"
    if requested not in ("none", "align"):
        raise ValueError(
            f"Unknown mamba_cache_mode {requested!r}. Expected auto|off|none|align."
        )
    if is_hybrid is False:
        raise ValueError(
            "mamba_cache_mode requires a hybrid model. This model has no linear layers."
        )
    if requested == "align" and not prefix_caching:
        raise ValueError("mamba_cache_mode 'align' requires enable_prefix_caching.")
    return requested


def _kv_layout(num_blocks: int, block_size: int, mode: str) -> KvCacheLayout:
    """Package the resolved block geometry and linear-state lifecycle."""
    linear_state = LinearStateSpec(mode=mode) if mode in ("none", "align") else None
    return KvCacheLayout(
        num_blocks=num_blocks,
        block_size=block_size,
        linear_state=linear_state,
    )


def resolve_kv_blocks(
    rollout: DictConfig,
    job: DictConfig | None = None,
    rollout_cost: DictConfig | None = None,
) -> KvCacheLayout:
    """Return the KV capacity and its block geometry.

    `rollout.kv_blocks` is a literal placeholder by default. Naming a
    `kv_cache_sizing.model_path` derives the capacity the way vLLM would, from
    the model's KV geometry and the memory budget, which is what lets a
    configuration be simulated before anyone has run it.

    The block count and page size travel together because a block count is
    meaningless without the page it was measured with. vLLM may answer with a
    different page size than the one it was asked for. A hybrid model pads its
    mamba pages to the attention page, so applying the measured count to the
    configured block size would understate the cache by the ratio of the two.
    """
    sizing = rollout.get("kv_cache_sizing", None)
    model_path = sizing.get("model_path", None) if sizing is not None else None
    configured_block_size = int(rollout.get("block_size", 16))
    requested_mode = str(rollout.get("mamba_cache_mode", "auto"))
    prefix_caching = bool(rollout.get("enable_prefix_caching", True))

    if not model_path:
        # Without a checkpoint the model's architecture is unknown, so only an
        # explicit mode can name a linear-state lifecycle.
        mode = _resolve_mamba_mode(requested_mode, None, prefix_caching)
        return _kv_layout(int(rollout.kv_blocks), configured_block_size, mode)

    # Ask a real engine and cache the answer. The arithmetic below cannot derive
    # vLLM's measured peak-activation and non-torch memory, nor a hybrid model's
    # page alignment, so outside a plain dense model its error is unbounded and
    # silent.
    if bool(sizing.get("probe", True)):
        # Engine parameters come from the simulation config rather than being
        # configured twice, so they cannot describe a different deployment.
        capacity = probe_kv_capacity(
            model_path,
            tensor_parallel=int(sizing.get("tp_size", 1)),
            gpu_memory_utilization=float(sizing.get("gpu_memory_utilization", 0.9)),
            max_model_len=_max_model_len(job),
            dtype=_rollout_dtype(rollout_cost),
            block_size=configured_block_size,
            max_num_batched_tokens=int(rollout.get("token_budget", 0) or 0),
            max_num_seqs=int(rollout.get("max_concurrency", 0) or 0),
            gpu_name=str(sizing.get("gpu_name", "unknown")),
        )
        srl_logger.info(
            "KV capacity from %s: %d blocks x %d tokens = %d tokens (tp=%d).",
            capacity.source,
            capacity.num_gpu_blocks,
            capacity.block_size,
            capacity.total_tokens,
            int(sizing.get("tp_size", 1)),
        )
        if capacity.block_size != configured_block_size:
            srl_logger.info(
                "The engine uses %d-token KV pages, not the configured %d; adopting the "
                "measured page size so the token capacity matches.",
                capacity.block_size,
                configured_block_size,
            )
        if capacity.mamba_cache_mode == "all":
            raise ValueError(
                "mamba_cache_mode 'all' is not modelled. Qwen3.5 deployments use 'align'."
            )
        mode = _resolve_mamba_mode(requested_mode, capacity.is_hybrid, prefix_caching)
        return _kv_layout(capacity.num_gpu_blocks, capacity.block_size, mode)

    geometry = KvCacheGeometry.from_hf_config(model_path)
    mode = _resolve_mamba_mode(requested_mode, geometry.is_hybrid, prefix_caching)
    # The checkpoint is authoritative for the weight footprint: a configured
    # `parameter_count` is a per-model constant that silently survives a model
    # change.
    weight_bytes_total = parameter_bytes_from_checkpoint(model_path)
    parameter_count = sizing.get("parameter_count", None)
    if weight_bytes_total is None and not parameter_count:
        raise ValueError(
            f"Cannot determine the weight footprint for {model_path!s}: it has no "
            "model.safetensors.index.json, and rollout.kv_cache_sizing.parameter_count "
            "is unset. The weight size is the largest subtraction in the KV budget, so "
            "it cannot be defaulted."
        )
    if weight_bytes_total is not None and parameter_count:
        configured = int(parameter_count) * 2
        # Flag rather than fail: a quantized or partially-tied checkpoint has a
        # legitimate gap. A 2x one does not.
        if not 0.5 <= configured / weight_bytes_total <= 2.0:
            srl_logger.warning(
                "rollout.kv_cache_sizing.parameter_count implies %.2f GiB of weights but "
                "the checkpoint holds %.2f GiB. Using the checkpoint. A configured count "
                "left over from another model is the usual cause.",
                configured / 1024**3,
                weight_bytes_total / 1024**3,
            )
    tp_size = int(sizing.get("tp_size", 1))
    blocks = kv_blocks_from_memory(
        geometry,
        gpu_memory_mib=int(sizing.get("gpu_memory_mib", 97_871)),
        gpu_memory_utilization=float(sizing.get("gpu_memory_utilization", 0.9)),
        parameter_count=int(parameter_count) if parameter_count else None,
        weight_bytes_total=weight_bytes_total,
        block_size=configured_block_size,
        tp_size=tp_size,
        non_kv_overhead_bytes=int(sizing.get("non_kv_overhead_bytes", 0)),
    )
    # `kv_blocks_from_memory` divides by the unified block cost, so the layout
    # must report the same aligned page size the engine would allocate.
    unified_block_size = geometry.unified_block_size(configured_block_size, tp_size)
    return _kv_layout(blocks, unified_block_size, mode)


def build_simulator(cfg: DictConfig, store: JsonlStore | None) -> Simulator:
    """
    Build an unstarted `Simulator` from a resolved Hydra config.

    Args:
        cfg (DictConfig): The composed `simulate` config.
        store (JsonlStore | None): Where telemetry goes. None writes nothing, which is also what
            `telemetry.level=off` means.

    Returns:
        Simulator: Ready to `run()`. Nothing has been simulated yet.
    """
    job = cfg.job
    rollout = cfg.rollout
    training = cfg.training_cost
    training_parallelism = build_training_parallelism(training)
    admit = rollout.admission_control
    router = rollout.get("router", {})

    memory_mib = training.get("gpu_memory_mib", None)
    workload = build_workload(cfg.workload)
    # An AgenticWorkload is passed through agentic_workload instead, leaving
    # `workload` at SimConfig's own default. SimConfig.__post_init__ already
    # expects exactly one of the two to be the active source.
    workload_kwargs = (
        {"agentic_workload": workload} if isinstance(workload, AgenticWorkload) else {"workload": workload}
    )
    # None adopts the workload's own arity. An explicit value is checked against
    # it by SimConfig, so a run against the wrong trace fails loudly.
    group_size = job.group_size if job.group_size is not None else workload.group_size
    preset = preset_config(cfg.policy)
    policy = build_policy(preset, max_inflight=rollout.get("max_inflight", None))
    ingest_groups = preset.ingress_window_groups(
        batch_size=job.batch_size,
        group_size=group_size,
        n_instances=rollout.n_instances,
    )
    kv_layout = resolve_kv_blocks(rollout, cfg.job, cfg.rollout_cost)
    sim_cfg = SimConfig(
        batch_size=job.batch_size,
        group_size=group_size,
        staleness_horizon=preset.horizon,
        ingress_window_groups=ingest_groups,
        ingress_lifetime_cap=job.get("ingress_lifetime_cap", False),
        n_versions=job.n_versions,
        sync_time=cfg.sync_cost.get("sync_time", 0.0),
        weight_load_time=cfg.sync_cost.get("weight_load_time", 0.0),
        **build_placement(cfg.placement),
        lifecycle_cost=build_lifecycle(cfg.lifecycle),
        elastic=build_elastic(cfg.elastic),

        training_tp=training_parallelism.tp,
        training_pp=training_parallelism.pp,
        training_dp=training_parallelism.dp,
        training_cp=training_parallelism.cp,
        training_ep=training_parallelism.ep,
        training_pipeline_layout=training_parallelism.pipeline_layout,
        training_micro_batch_size=training.get("micro_batch_size", 1),
        # None keeps count-based grouping. Set it to the real trainer's
        # `ppo_max_token_len_per_gpu * sp_size` to reproduce dynamic batching.
        training_max_tokens_per_microbatch=training.get("max_tokens_per_microbatch"),
        training_schedule=training.get("schedule", "1f1b"),
        activation_recompute=training.get("activation_recompute", "none"),
        training_optimizer=training.get("optimizer", "adam"),
        training_gpu_memory_bytes=None if memory_mib is None else mib_to_bytes(int(memory_mib)),
        token_budget=rollout.token_budget,
        kv_blocks=kv_layout.num_blocks,
        block_size=kv_layout.block_size,
        mamba_cache_mode=kv_layout.mamba_cache_mode,
        enable_prefix_caching=rollout.get("enable_prefix_caching", True),
        scheduling_policy=rollout.get("scheduling_policy", "fcfs"),
        max_concurrency=rollout.get("max_concurrency", None),
        max_active_trajectories=rollout.get("max_active_trajectories", 0),
        session_scheduler=rollout.get("session_scheduler", "passthrough"),
        session_scheduler_args=dict(rollout.get("session_scheduler_args", {}) or {}),
        reject_if_kv_full=admit.get("reject_if_kv_full", False),
        reject_if_waiting=admit.get("reject_if_waiting", False),
        reject_if_running_full=admit.get("reject_if_running_full", False),
        eviction_strategy=router.get("eviction", "vllm_lru"),
        routing_strategy=router.get("strategy", "request_num_balance"),
        routing_strategy_args=dict(router.get("strategy_args", {}) or {}),
        router_sort_key=router.get("sort_key", "small_id"),
        router_queue_window=router.get("queue_window", 32),
        max_concurrent_seqs_per_instance=router.get("max_concurrent_seqs_per_instance", 0),
        router_reject_on_waiting=router.get("reject_on_waiting", False),
        router_reject_preempted_on_waiting=router.get(
            "reject_preempted_on_waiting", False
        ),
        enable_group_sticky=router.get("enable_group_sticky", False),
        enable_trajectory_sticky=router.get("enable_trajectory_sticky", False),
        max_waiting_after_preempt=router.get("max_waiting_after_preempt", None),
        n_instances=rollout.n_instances,
        **workload_kwargs,
        max_prompt_length=_length_cap(job.get("max_prompt_length", None)),
        max_output_length=_length_cap(job.get("max_output_length", None)),
        max_model_len=_max_model_len(job),
        livelock_rounds=rollout.get("livelock_rounds", 50),
        telemetry_level=cfg.telemetry.level,
    )

    rollout_cost = build_rollout_cost(cfg.rollout_cost)
    training_cost = build_training_cost(cfg.training_cost)
    sync_cost = build_sync_cost(cfg.sync_cost)
    # The checkpoint is only consulted when the training model carries no fitted
    # descriptor. Either key names the actor, which is one model per run.
    recompute_cost = build_recompute_cost(
        cfg.recompute_cost,
        training_cost,
        model_path=str(
            cfg.rollout_cost.get("model_path", "")
            or rollout.get("kv_cache_sizing", {}).get("model_path", "")
            or ""
        ),
    )

    srl_logger.info(
        f"Starting simulation: policy={policy.name}, n_versions={sim_cfg.n_versions}, "
        f"n_instances={sim_cfg.n_instances}, batch_size={sim_cfg.batch_size} groups "
        f"x group_size={sim_cfg.group_size} = {sim_cfg.responses_per_step} responses/step, "
        f"max_prompt_length={sim_cfg.max_prompt_length!r}, "
        f"max_output_length={sim_cfg.max_output_length!r}, "
        f"telemetry.level={cfg.telemetry.level}."
    )

    backend = os.environ.get("SIMRL_BACKEND", "cpp")

    return Simulator(
        rollout_cost=rollout_cost,
        policy=policy,
        cfg=sim_cfg,
        training_cost=training_cost,
        sync_cost=sync_cost,
        recompute_cost=recompute_cost,
        store=store,
        backend=backend,
    )


def run_simulate(cfg: DictConfig) -> None:
    """
    Run a simulation from a resolved Hydra config.

    Raises:
        RuntimeError: When the process is pinned to a tree that this `srl` is not part of, before anything runs.
    """
    code_state()
    level = cfg.telemetry.level
    exclude = list(cfg.telemetry.get("exclude", []) or [])
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(level=cfg.get("log_level", "INFO"), log_file=output_dir / "run.log")

    # `off` must not touch disk, so no store is created at all.
    store = JsonlStore(output_dir / "logs", overwrite=True, exclude=exclude) if level != "off" else None
    if exclude:
        srl_logger.info(f"Telemetry streams excluded in addition to the level: {', '.join(exclude)}.")

    sim = build_simulator(cfg, store)
    sim_cfg = sim.cfg
    result = sim.run()

    print(f"Simulation complete: {result.versions_done} versions in {result.sim_time:.2f}s")
    print(f"  Consumed: {result.n_consumed} requests")
    print(f"  Dropped: {len(result.dropped)} requests")
    print(f"  Throughput: {result.throughput:.1f} tokens/s")
    eng = result.engine_time
    if eng is not None and eng.instances:
        busy = (eng.prefill_s + eng.decode_s) / result.sim_time
        print(
            f"  Engine time per instance (mean +/- sd over {eng.instances} instances, "
            f"each busy {busy:.1%} of the {result.sim_time:.0f}s span):"
        )
        print(
            f"    prefill {eng.prefill_s:.1f} +/- {eng.prefill_s_std:.1f} s "
            f"({eng.prefill_share:.1%} +/- {eng.prefill_share_std:.1%} of its own engine time)"
        )
        print(
            f"    decode  {eng.decode_s:.1f} +/- {eng.decode_s_std:.1f} s "
            f"({1 - eng.prefill_share:.1%} of it)"
        )
        print(
            f"    a prefill-bearing step: {eng.prefill_step_ms:.1f} +/- {eng.prefill_step_ms_std:.1f} ms, "
            f"of which prefill {eng.prefill_in_step:.1%} +/- {eng.prefill_in_step_std:.1%}; "
            f"{eng.prefill_steps:.0f} +/- {eng.prefill_steps_std:.0f} such steps"
        )
        print(
            f"  Prefill cache hit rate: {eng.hit_rate:.1%} +/- {eng.hit_rate_std:.1%} "
            f"({eng.computed_tokens} tokens computed fleet-wide)"
        )
    if result.session_hangs or result.session_continues:
        print(f"  Session scheduler: {result.session_hangs} hangs, {result.session_continues} continues")
    rd = result.route_decisions
    if rd is not None and rd.decisions:
        imbalanced_pct = rd.imbalanced / rd.decisions
        scored_pct = rd.scored / rd.decisions
        gated_pct = rd.scored_gated_fallback / rd.decisions
        cold_pct = rd.no_score_fallback / rd.decisions
        imbalanced_mean_lost = rd.imbalanced_tokens_lost / rd.imbalanced if rd.imbalanced else 0.0
        gated_mean_lost = (
            rd.scored_gated_fallback_tokens_lost / rd.scored_gated_fallback
            if rd.scored_gated_fallback
            else 0.0
        )
        print(f"  Route decisions ({sim_cfg.routing_strategy}): {rd.decisions} decisions")
        print(
            f"    imbalanced-routed: {imbalanced_pct:.1%} (bypassed cache scoring entirely), "
            f"mean tokens lost vs best-hit candidate: {imbalanced_mean_lost:.1f}"
        )
        print(f"    scored, admitted as scored:        {scored_pct:.1%}")
        print(
            f"    scored but gated out by admission: {gated_pct:.1%}, "
            f"mean tokens lost: {gated_mean_lost:.1f}"
        )
        print(f"    no candidate scored (cold start):  {cold_pct:.1%}")
    if rd is not None and rd.refused:
        print(
            f"  Route decisions refused outright ({sim_cfg.routing_strategy}): "
            f"{rd.refused} dispatch attempts (every candidate gated out, "
            f"counted per retry not per request, excluded from any percentages above)"
        )
    if result.consumed:
        print(f"  Max staleness (true): {result.max_staleness_true}")
        staleness_counts = Counter(result.staleness_true_values)
        print("  Staleness distribution:")
        for staleness, count in sorted(staleness_counts.items()):
            percentage = count / result.n_consumed * 100
            print(f"    {staleness}: {count} requests ({percentage:.2f}%)")

        # SCG(S): tokens from trajectories consumed with staleness_true <= S, per
        # simulated second. The last S equals `Throughput:` above by construction.
        # The whole curve is printed because the optimal fleet shape is
        # S-dependent, so a single S hides the trade being made.
        #
        # NOTE(claude): SCG is a rate, so it is only comparable across runs that
        # consumed the same number of trajectories. A run that ended early divides
        # a smaller total by a smaller span and scores arbitrarily well. Check
        # `Consumed:` above matches before comparing.
        print("  SCG(S) = tokens from trajectories with staleness <= S, per second:")
        for staleness, value in sorted(result.scg_curve().items()):
            marker = "  <- policy.horizon" if staleness == sim_cfg.staleness_horizon else ""
            share = value / result.throughput * 100 if result.throughput > 0 else 0.0
            print(f"    S={staleness}: {value:>9.1f} tok/s ({share:>5.1f}% of throughput){marker}")

        report = result.staleness_report()
        print(
            f"  Staleness report: mean={report.mean:.2f} p50={report.p50:.0f} "
            f"p95={report.p95:.0f} p99={report.p99:.0f} max={report.max} "
            f"horizon={report.configured_horizon} strict={report.strict}"
        )
        if report.wasted_tokens:
            wasted_total = sum(report.wasted_tokens.values())
            breakdown = ", ".join(f"{reason}={count}" for reason, count in sorted(report.wasted_tokens.items()))
            print(f"  Wasted tokens: {wasted_total} ({breakdown})")
    if result.livelocked:
        print("  WARNING: Simulation livelocked!")

    if store is not None:
        plotter = SimPlotter(store, output_dir / "plots")
        paths = plotter.plot_all()
        print(f"\n  Logs saved to: {output_dir / 'logs'}")
        print(f"  Plots saved to: {output_dir / 'plots'}")
        for p in paths:
            print(f"    {p.name}")
        store.close()
        write_manifest(
            output_dir,
            source="sim",
            level=level,
            config=OmegaConf.to_container(cfg, resolve=True),
            n_instances=len(sim.instances),
            span_s=result.sim_time,
            gated=gated_values(sim, result, len(sim.instances)),
        )
        print(f"  Manifest: {output_dir / 'manifest.json'}")
    else:
        srl_logger.info("telemetry.level=off: skipped writing logs, manifest and plots.")


_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "defaults")


@hydra.main(version_base=None, config_path=_CONFIG_PATH, config_name="simulate")
def main(cfg: DictConfig) -> None:
    """SimRL simulation entrypoint."""
    run_simulate(cfg)


if __name__ == "__main__":
    main()
