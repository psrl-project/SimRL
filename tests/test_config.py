"""Tests for Hydra configuration system."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import srl.config
from srl.cli.main import (
    _max_model_len,
    build_distribution,
    build_policy,
    build_recompute_cost,
    build_rollout_cost,
    build_sync_cost,
    build_training_cost,
    build_training_parallelism,
    build_workload,
)
from srl.component.recompute.cost import FixedRecomputeCost, TrainingForwardRecomputeCost
from srl.component.sync.cost import FixedSyncCost
from srl.config.policies import preset_config
from srl.config.schema import (
    DistributionConfig,
    RolloutCostConfig,
    SimulateConfig,
    WorkloadConfig,
)
from srl.cost.rollout import DistServe, UnifiedRoofline
from srl.cost.training import (
    AnalyticalTrainingLatency,
    FixedTrainingCost,
    FixedTrainingLatency,
    FixedTrainingMemory,
    LinearTrainingCost,
    LinearTrainingLatency,
    LinearTrainingMemory,
    TrainingCostModel,
    TrainingParallelism,
    TrainingWorkload,
)
from srl.profiler.schema import ModelDescriptor


class TestStructuredConfigs:
    """Test that dataclass configs have correct defaults."""

    def test_simulate_defaults(self):
        cfg = SimulateConfig()
        assert cfg.job.batch_size == 8
        assert cfg.job.n_versions == 20
        assert cfg.job.max_prompt_length is None
        assert cfg.job.max_output_length is None
        assert cfg.job.max_model_len == 0
        assert cfg.rollout.n_instances == 1
        assert cfg.rollout.max_active_trajectories == 0
        assert cfg.rollout.admission_control.reject_if_kv_full is False
        assert cfg.rollout.admission_control.reject_if_waiting is False
        assert cfg.rollout.admission_control.reject_if_running_full is False
        assert cfg.rollout.router.reject_on_waiting is False
        assert cfg.rollout.router.reject_preempted_on_waiting is False
        assert cfg.rollout_cost.name == "roofline"
        assert cfg.training_cost.name == "fixed"
        assert cfg.training_cost.gdn_impl == "fla"
        assert cfg.training_cost.packing == "thd"
        assert cfg.policy.name == "psrl"
        assert cfg.workload.output.name == "uniform"
        assert cfg.workload.prompt.name == "fixed"
        assert cfg.workload.prompt.lo == 512

    def test_rollout_cost_defaults(self):
        cfg = RolloutCostConfig()
        assert cfg.name == "roofline"
        assert cfg.F == 0.005
        assert cfg.W == 0.001
        assert cfg.G == 0.0001
        assert cfg.A_d == 1e-7

    def test_policy_defaults(self):
        cfg = SimulateConfig()
        assert cfg.policy.name == "psrl"

    def test_policy_presets_compose(self) -> None:
        from hydra import compose, initialize_config_dir

        from srl.config import register_configs

        register_configs()
        config_dir = str(Path(srl.config.__file__).parent / "defaults")
        for name in [
            "psrl", "verl", "verl_v1", "areal", "roll", "slime", "skyrl", "openrlhf",
            "dressage", "nemo_rl", "trl", "prime_rl", "stacked",
        ]:
            with initialize_config_dir(config_dir=config_dir, version_base=None):
                cfg = compose(config_name="simulate", overrides=[f"policy={name}"])
            assert cfg.policy.name == name
            assert "max_staleness" not in cfg.job
            preset = preset_config(cfg.policy)
            assert preset.name == name
            assert preset.ingress_window_groups(batch_size=8) >= 8

    def test_unknown_policy_key_fails_to_compose(self) -> None:
        from hydra import compose, initialize_config_dir

        from srl.config import register_configs

        register_configs()
        config_dir = str(Path(srl.config.__file__).parent / "defaults")
        with pytest.raises(Exception):
            with initialize_config_dir(config_dir=config_dir, version_base=None):
                compose(config_name="simulate", overrides=["policy=psrl", "policy.bogus_knob=1"])

    def test_telemetry_level_override_composes(self) -> None:
        from hydra import compose, initialize_config_dir

        from srl.config import register_configs

        register_configs()
        config_dir = str(Path(srl.config.__file__).parent / "defaults")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            default = compose(config_name="simulate")
            full = compose(config_name="simulate", overrides=["telemetry.level=full"])
        assert default.telemetry.level == "standard"
        assert full.telemetry.level == "full"

    def test_telemetry_exclude_override_composes_as_a_list(self) -> None:
        from hydra import compose, initialize_config_dir

        from srl.config import register_configs

        register_configs()
        config_dir = str(Path(srl.config.__file__).parent / "defaults")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            default = compose(config_name="simulate")
            excluding = compose(
                config_name="simulate", overrides=["telemetry.exclude=[instance,rollout_step]"]
            )
        assert list(default.telemetry.exclude) == []
        assert list(excluding.telemetry.exclude) == ["instance", "rollout_step"]

    def test_build_policy_reads_its_own_name(self) -> None:
        policy = build_policy(OmegaConf.create({"name": "areal", "max_head_offpolicyness": 0}))
        assert policy.name == "areal"

    def test_each_policy_declares_an_ingress_window(self) -> None:
        from srl.config.policies import PRESETS

        for name, cls in PRESETS.items():
            preset = cls()
            assert preset.name == name
            assert preset.ingress_window_groups(batch_size=8) >= 8

    def test_distribution_defaults(self):
        cfg = DistributionConfig()
        assert cfg.name == "uniform"
        assert cfg.n == 200
        assert cfg.seed == 42

    def test_workload_defaults(self):
        cfg = WorkloadConfig()
        assert cfg.output.name == "uniform"
        assert cfg.prompt.name == "fixed"
        assert cfg.prompt.lo == 512
        assert cfg.prompt.hi == 512


class TestFactoryFunctions:
    """Test that factory functions produce correct instances."""

    def test_build_roofline(self):
        cfg = OmegaConf.create({"name": "roofline", "F": 0.01, "W": 0.002, "G": 0.0002, "A_p": 0, "A_d": 2e-7})
        model = build_rollout_cost(cfg)
        assert isinstance(model, UnifiedRoofline)
        assert model.F == 0.01
        assert model.A_d == 2e-7

    def test_build_distserve(self):
        cfg = OmegaConf.create({
            "name": "distserve", "h": 4096, "m": 11008,
            "C1": 1e-13, "C2": 1e-13, "C3": 0.001, "C4": 0, "C5": 1e-13,
        })
        model = build_rollout_cost(cfg)
        assert isinstance(model, DistServe)

    def test_build_unknown_cost_model(self):
        cfg = OmegaConf.create({"name": "nonexistent"})
        with pytest.raises(ValueError, match="Unknown rollout cost model"):
            build_rollout_cost(cfg)

    def test_build_unknown_policy(self):
        cfg = OmegaConf.create({"name": "nonexistent"})
        with pytest.raises(ValueError, match="Unknown policy"):
            build_policy(cfg)

    def test_build_all_distributions(self):
        for name in ["uniform", "bimodal", "lognormal", "normal", "powerlaw"]:
            cfg = OmegaConf.create({"name": name, "n": 50, "seed": 42})
            lengths = build_distribution(cfg)
            assert len(lengths) == 50
            assert all(isinstance(length, int) for length in lengths)

    def test_build_normal_distribution_optional_hi(self):
        cfg = OmegaConf.create({
            "name": "normal",
            "n": 40,
            "seed": 0,
            "mu": 100.0,
            "sigma": 50.0,
            "lo": 16,
            "hi": 64,
        })
        lengths = build_distribution(cfg)
        assert len(lengths) == 40
        assert all(16 <= length <= 64 for length in lengths)

    def test_build_fixed_distribution(self):
        cfg = OmegaConf.create({"name": "fixed", "n": 10, "lo": 512})
        lengths = build_distribution(cfg)
        assert lengths == [512] * 10

    def test_build_unknown_distribution(self):
        cfg = OmegaConf.create({"name": "nonexistent"})
        with pytest.raises(ValueError, match="Unknown workload distribution"):
            build_distribution(cfg)

    def test_build_workload_prompt_and_output(self):
        cfg = OmegaConf.create({
            "output": {"name": "uniform", "n": 20, "seed": 1, "lo": 50, "hi": 100},
            "prompt": {"name": "fixed", "n": 20, "seed": 1, "lo": 512},
        })
        workload = build_workload(cfg)
        assert workload.n_requests == 20
        assert {workload.request(i)[1] for i in range(20)} == {512}

    def test_build_fixed_training_cost(self):
        cfg = OmegaConf.create({"name": "fixed", "latency_s": 2.5, "peak_memory_bytes": 123})
        model = build_training_cost(cfg)
        assert isinstance(model.latency_model, FixedTrainingLatency)
        estimate = model.estimate(
            TrainingWorkload(sequence_lengths=(100,) * 8, micro_batch_size=1),
            TrainingParallelism(),
        )
        assert estimate.latency_s == 2.5
        assert estimate.peak_memory_bytes == 123

    def test_build_analytical_training_cost(self):
        cfg = OmegaConf.create({
            "name": "analytical",
            "model_params": 8_000_000_000,
            "peak_flops": 312e12,
            "memory_bandwidth": 2e12,
        })
        model = build_training_cost(cfg)
        assert isinstance(model.latency_model, AnalyticalTrainingLatency)
        estimate = model.estimate(
            TrainingWorkload(sequence_lengths=(1000,) * 8, micro_batch_size=1),
            TrainingParallelism(),
        )
        assert estimate.latency_s > 0
        assert estimate.peak_memory_bytes > 0

    def test_build_linear_training_cost(self):
        cfg = OmegaConf.create({
            "name": "linear",
            "time_per_token": 1e-4,
            "base_memory_bytes": 80_000_000_000,
        })
        model = build_training_cost(cfg)
        assert isinstance(model, LinearTrainingCost)
        assert isinstance(model.latency_model, LinearTrainingLatency)
        assert isinstance(model.memory_model, LinearTrainingMemory)
        estimate = model.estimate(
            TrainingWorkload(sequence_lengths=(1000,) * 8, micro_batch_size=1),
            TrainingParallelism(tp=2, pp=1, dp=2, cp=1),
        )
        assert estimate.latency_s == pytest.approx(0.8)
        assert estimate.peak_memory_bytes == 20_000_000_000

    def test_build_training_parallelism(self):
        cfg = OmegaConf.create({"parallelism": {"tp": 2, "pp": 2, "dp": 4, "cp": 1}})
        parallelism = build_training_parallelism(cfg)
        assert parallelism == TrainingParallelism(tp=2, pp=2, dp=4, cp=1)

    def test_build_sync_cost(self):
        cfg = OmegaConf.create({"name": "fixed", "sync_time": 0.5})
        model = build_sync_cost(cfg)
        assert isinstance(model, FixedSyncCost)

    def test_build_recompute_cost(self):
        cfg = OmegaConf.create({"name": "fixed", "time_per_token": 0.001})
        model = build_recompute_cost(cfg, FixedTrainingCost(latency_s=1.0, peak_memory_bytes=0))
        assert isinstance(model, FixedRecomputeCost)

    def test_the_fitted_forward_recompute_needs_a_forward_component(self):
        training = TrainingCostModel(FixedTrainingLatency(100.0), FixedTrainingMemory(0))
        with pytest.raises(ValueError, match="forward component"):
            build_recompute_cost(
                OmegaConf.create({"name": "training_forward_fitted"}), training
            )

    def test_build_training_forward_recompute_cost(self):
        """The log-prob pass priced off the same training model as the optimizer step."""
        training = TrainingCostModel(
            FixedTrainingLatency(100.0),
            FixedTrainingMemory(0),
            model=ModelDescriptor(
                name="qwen3-8b",
                parameter_count=8_190_735_360,
                hidden_size=4096,
                extra={"vocab_size": 151936},
            ),
        )
        model = build_recompute_cost(OmegaConf.create({"name": "training_forward"}), training)
        assert isinstance(model, TrainingForwardRecomputeCost)
        # Read off the training model's own descriptor, not configured.
        assert model.hidden_size == 4096
        assert model.vocab_size == 151936
        assert model.parameter_count == 8_190_735_360
        # Full activation recompute makes a step 8 FLOPs per param per token and
        # the forward pass 2, so a quarter, plus the unembedding correction.
        assert model.forward_fraction("full") == pytest.approx(0.269, abs=0.002)
        # Without checkpointing a step is only 6, so the forward share is larger.
        assert model.forward_fraction("none") > model.forward_fraction("full")

    def test_training_forward_recompute_reads_the_checkpoint_without_an_artifact(self, tmp_path):
        """A training model with no fit behind it falls back to the run's checkpoint."""
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["Qwen2ForCausalLM"],
                    "model_type": "qwen2",
                    "hidden_size": 5120,
                    "num_hidden_layers": 48,
                    "num_attention_heads": 40,
                    "num_key_value_heads": 8,
                    "vocab_size": 152064,
                    "num_parameters": 14_770_033_664,
                }
            ),
            encoding="utf-8",
        )
        model = build_recompute_cost(
            OmegaConf.create({"name": "training_forward"}),
            FixedTrainingCost(latency_s=1.0, peak_memory_bytes=0),
            model_path=str(tmp_path),
        )
        assert model.hidden_size == 5120
        assert model.vocab_size == 152064

    def test_training_forward_recompute_needs_a_geometry_source(self):
        """Neither an artifact nor a checkpoint: refuse rather than default."""
        cfg = OmegaConf.create({"name": "training_forward"})
        with pytest.raises(ValueError, match="carries no architecture descriptor"):
            build_recompute_cost(cfg, FixedTrainingCost(latency_s=1.0, peak_memory_bytes=0))

    def test_unknown_recompute_model_raises(self):
        cfg = OmegaConf.create({"name": "nonesuch"})
        with pytest.raises(ValueError, match="Unknown recompute cost model"):
            build_recompute_cost(cfg, FixedTrainingCost(latency_s=1.0, peak_memory_bytes=0))


class TestOmegaConfIntegration:
    """Test that OmegaConf properly resolves structured configs."""

    def test_from_dataclass(self):
        cfg = OmegaConf.structured(SimulateConfig())
        assert cfg.job.batch_size == 8
        assert cfg.rollout_cost.name == "roofline"
        assert cfg.policy.name == "psrl"

    def test_override(self):
        cfg = OmegaConf.structured(SimulateConfig())
        cfg = OmegaConf.merge(cfg, {"job": {"batch_size": 16}, "policy": {"name": "areal"}})
        assert cfg.job.batch_size == 16
        assert cfg.policy.name == "areal"

    def test_yaml_roundtrip(self, tmp_path):
        cfg = OmegaConf.structured(SimulateConfig())
        yaml_path = tmp_path / "test.yaml"
        OmegaConf.save(cfg, yaml_path)
        loaded = OmegaConf.load(yaml_path)
        assert loaded.job.batch_size == cfg.job.batch_size
        assert loaded.rollout_cost.name == cfg.rollout_cost.name


class TestWorkloadSource:
    def test_distributions_source_builds_single_response_groups(self):
        cfg = OmegaConf.create({
            "source": "distributions",
            "output": {"name": "uniform", "n": 20, "seed": 1, "lo": 50, "hi": 100},
            "prompt": {"name": "fixed", "n": 20, "seed": 1, "lo": 512},
        })
        workload = build_workload(cfg)
        assert workload.group_size == 1
        assert workload.n_requests == 20

    def test_source_defaults_to_distributions(self):
        cfg = OmegaConf.create({
            "output": {"name": "uniform", "n": 4, "seed": 1, "lo": 50, "hi": 100},
            "prompt": {"name": "fixed", "n": 4, "seed": 1, "lo": 512},
        })
        assert build_workload(cfg).group_size == 1

    def test_trace_source_reads_groups(self, tmp_path):
        from srl.workload.trace import RequestGroup, write_group_trace

        path = write_group_trace(
            [RequestGroup(0, 100, (7, 8)), RequestGroup(1, 200, (9, 10))],
            tmp_path / "joint.jsonl",
            metadata={"max_output_tokens": 10},
        )
        cfg = OmegaConf.create({"source": "trace", "trace": {"path": str(path), "n_groups": 0}})
        workload = build_workload(cfg)
        assert workload.group_size == 2
        assert workload.n_requests == 4

    def test_trace_source_requires_a_path(self):
        cfg = OmegaConf.create({"source": "trace", "trace": {"path": "", "n_groups": 0}})
        with pytest.raises(ValueError, match="workload.trace.path is required"):
            build_workload(cfg)

    def test_unknown_source_is_rejected(self):
        cfg = OmegaConf.create({"source": "nonsense"})
        with pytest.raises(ValueError, match="Unknown workload source"):
            build_workload(cfg)

    def test_agentic_source_reads_groups(self, tmp_path):
        from srl.workload.agentic import (
            AgenticGroup,
            AgenticTrajectory,
            AgenticWorkload,
            ToolTurn,
            write_agentic_trace,
        )

        path = write_agentic_trace(
            [
                AgenticGroup(
                    group_id=0,
                    prompt_len=100,
                    trajectories=(
                        AgenticTrajectory(first_gen_len=11),
                        AgenticTrajectory(
                            first_gen_len=12,
                            turns=(ToolTurn(tool_tokens=3, tool_latency=1.5, next_gen_len=9),),
                        ),
                    ),
                ),
            ],
            tmp_path / "agentic.jsonl",
            metadata={},
        )
        cfg = OmegaConf.create({"source": "agentic", "trace": {"path": str(path), "n_groups": 0}})
        workload = build_workload(cfg)
        assert isinstance(workload, AgenticWorkload)
        assert workload.group_size == 2
        assert workload.n_requests == 2

    def test_agentic_source_requires_a_path(self):
        cfg = OmegaConf.create({"source": "agentic", "trace": {"path": "", "n_groups": 0}})
        with pytest.raises(ValueError, match="workload.trace.path is required"):
            build_workload(cfg)

    def test_agentic_source_error_names_the_actual_source(self):
        cfg = OmegaConf.create({"source": "agentic", "trace": {"path": "", "n_groups": 0}})
        with pytest.raises(ValueError, match="workload.source is agentic"):
            build_workload(cfg)

    def test_fit_source_builds_a_sampled_workload(self, tmp_path):
        from srl.workload.trace import RequestGroup, write_group_trace

        real_groups = [
            RequestGroup(group_id=i, prompt_len=100 + 10 * i, output_lens=(50 + i, 60 + i))
            for i in range(6)
        ]
        path = write_group_trace(real_groups, tmp_path / "seed.jsonl", metadata={"max_output_tokens": 1000})
        cfg = OmegaConf.create({
            "source": "fit",
            "trace": {"path": str(path), "n_groups": 0},
            "fit": {"prompt_mode": "exact", "group_mode": "exact", "n_groups": 10, "seed": 0},
        })
        workload = build_workload(cfg)
        assert workload.n_groups == 10
        assert workload.group_size == 2
        real_prompt_lens = {g.prompt_len for g in real_groups}
        assert all(group.prompt_len in real_prompt_lens for group in workload.groups)

    def test_fit_source_requires_a_path(self):
        cfg = OmegaConf.create({"source": "fit", "trace": {"path": "", "n_groups": 0}})
        with pytest.raises(ValueError, match="workload.trace.path is required"):
            build_workload(cfg)

    def test_fit_source_requires_max_output_tokens_in_the_trace_header(self, tmp_path):
        import json

        path = tmp_path / "no_cap.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"_meta": True, "n_groups": 1, "group_size": 1}) + "\n")
            fh.write(json.dumps({"group_id": 0, "prompt_len": 100, "output_lens": [50]}) + "\n")
        cfg = OmegaConf.create({
            "source": "fit",
            "trace": {"path": str(path), "n_groups": 0},
            "fit": {"prompt_mode": "exact", "group_mode": "exact", "n_groups": 5, "seed": 0},
        })
        with pytest.raises(ValueError, match="max_output_tokens"):
            build_workload(cfg)

    def test_agentic_fit_source_builds_a_sampled_workload(self, tmp_path):
        from srl.workload.agentic import (
            AgenticGroup,
            AgenticTrajectory,
            AgenticWorkload,
            ToolTurn,
            write_agentic_trace,
        )

        real_groups = [
            AgenticGroup(
                group_id=i,
                prompt_len=100 + 10 * i,
                trajectories=(
                    AgenticTrajectory(first_gen_len=20 + i),
                    AgenticTrajectory(
                        first_gen_len=21 + i,
                        turns=(ToolTurn(tool_tokens=5, tool_latency=0.5, next_gen_len=10),),
                    ),
                ),
            )
            for i in range(6)
        ]
        path = write_agentic_trace(real_groups, tmp_path / "seed.jsonl", metadata={})
        cfg = OmegaConf.create({
            "source": "agentic_fit",
            "trace": {"path": str(path), "n_groups": 0},
            "agentic_fit": {
                "prompt_mode": "exact",
                "turn_count_mode": "exact",
                "next_gen_len_mode": "exact",
                "tool_tokens_mode": "exact",
                "tool_latency_mode": "exact",
                "n_groups": 10,
                "seed": 0,
            },
        })
        workload = build_workload(cfg)
        assert isinstance(workload, AgenticWorkload)
        assert workload.n_groups == 10
        assert workload.group_size == 2
        real_prompt_lens = {g.prompt_len for g in real_groups}
        assert all(group.prompt_len in real_prompt_lens for group in workload.groups)

    def test_agentic_fit_source_requires_a_path(self):
        cfg = OmegaConf.create({"source": "agentic_fit", "trace": {"path": "", "n_groups": 0}})
        with pytest.raises(ValueError, match="workload.trace.path is required"):
            build_workload(cfg)


class TestWorkloadConfigGroups:
    def test_dapo_trace_group_selects_the_trace_source(self):
        from hydra import compose, initialize_config_dir

        from srl.config import register_configs

        register_configs()
        config_dir = str(Path(srl.config.__file__).parent / "defaults")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name="simulate", overrides=["workload=dapo_trace"])
        assert cfg.workload.source == "trace"

    def test_agentic_trace_group_selects_the_agentic_source(self):
        from hydra import compose, initialize_config_dir

        from srl.config import register_configs

        register_configs()
        config_dir = str(Path(srl.config.__file__).parent / "defaults")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name="simulate", overrides=["workload=agentic_trace"])
        assert cfg.workload.source == "agentic"

    def test_fitted_trace_group_selects_the_fit_source(self):
        from hydra import compose, initialize_config_dir

        from srl.config import register_configs

        register_configs()
        config_dir = str(Path(srl.config.__file__).parent / "defaults")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name="simulate", overrides=["workload=fitted_trace"])
        assert cfg.workload.source == "fit"

    def test_agentic_fitted_trace_group_selects_the_agentic_fit_source(self):
        from hydra import compose, initialize_config_dir

        from srl.config import register_configs

        register_configs()
        config_dir = str(Path(srl.config.__file__).parent / "defaults")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name="simulate", overrides=["workload=agentic_fitted_trace"])
        assert cfg.workload.source == "agentic_fit"


class TestMaxModelLen:
    """The engine's context limit is a deployment fact, not a derived sum."""

    def test_stated_value_wins_over_the_cap_sum(self):
        job = OmegaConf.create({"max_prompt_length": 4096, "max_output_length": 16384, "max_model_len": 32768})
        assert _max_model_len(job) == 32768

    def test_zero_falls_back_to_the_cap_sum(self):
        job = OmegaConf.create({"max_prompt_length": 4096, "max_output_length": 16384, "max_model_len": 0})
        assert _max_model_len(job) == 20480

    def test_open_caps_fall_back_to_vllms_default(self):
        job = OmegaConf.create({"max_prompt_length": None, "max_output_length": None, "max_model_len": 0})
        assert _max_model_len(job) == 32768


def test_the_telemetry_level_defaults_to_standard_and_refuses_an_unknown_one():
    from srl.simulator.config import SimConfig

    assert SimConfig().telemetry_level == "standard"
    with pytest.raises(ValueError, match="off, standard, full"):
        SimConfig(telemetry_level="verbose")
