"""Colocated rollout and training: one set of GPUs, handed back and forth every step."""

from __future__ import annotations

import pytest

from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.psrl import PSRLPolicy
from srl.policy.verl_v1 import VerlV1Policy
from srl.simulator import SimConfig, Simulator
from srl.simulator.dynamic_parallel import DynamicParallelConfig
from srl.workload.distributions import uniform
from srl.workload.grouped import GroupedWorkload

COST = UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)


def _colocate_cfg(**overrides) -> SimConfig:
    kwargs = dict(
        batch_size=4,
        n_versions=4,
        n_instances=2,
        training_dp=2,
        workload=GroupedWorkload.from_lengths([128], uniform(64, 40, 200, seed=3)),
        colocate=True,
        rollout_to_train_time=0.7,
        train_to_rollout_time=0.4,
    )
    kwargs.update(overrides)
    return SimConfig(**kwargs)


def _colocate_sim(policy=None, store=None, backend="native", train_s=2.0, **overrides) -> Simulator:
    """A two-instance, two-GPU colocated run. `num_warmup_batches=2` keeps a second batch in flight."""
    return Simulator(
        rollout_cost=COST,
        training_cost=TrainingCostModel(FixedTrainingLatency(train_s), FixedTrainingMemory(0)),
        policy=policy or VerlV1Policy(num_warmup_batches=2.0),
        cfg=_colocate_cfg(**overrides),
        store=store,
        backend=backend,
    )


class TestRefusals:
    def test_rollout_and_training_must_hold_the_same_gpus(self):
        with pytest.raises(ValueError, match="same GPUs"):
            _colocate_sim(training_dp=1)

    def test_dynamic_parallel_cannot_be_colocated(self):
        with pytest.raises(ValueError, match="dynamic_parallel"):
            _colocate_cfg(
                dynamic_parallel=DynamicParallelConfig(tp_degrees=(1,), n_gpus=2, kv_blocks_per_tp={1: 1000})
            )

    def test_a_separate_weight_load_would_be_charged_twice(self):
        with pytest.raises(ValueError, match="weight_load_time"):
            _colocate_cfg(weight_load_time=1.0)

    def test_a_negative_handover_is_refused(self):
        with pytest.raises(ValueError, match="non-negative"):
            _colocate_cfg(rollout_to_train_time=-1.0)

    def test_handover_times_without_colocate_are_refused(self):
        with pytest.raises(ValueError, match="only apply under colocate"):
            _colocate_cfg(colocate=False)

    def test_a_strategy_forecasting_overlap_is_refused(self):
        with pytest.raises(ValueError, match="forecasts"):
            _colocate_sim(policy=PSRLPolicy(), routing_strategy="inventory_deadline")


class TestHydraPlacement:
    def _compose(self, *overrides):
        from pathlib import Path

        from hydra import compose, initialize_config_dir

        import srl.config
        from srl.config import register_configs

        register_configs()
        config_dir = str(Path(srl.config.__file__).parent / "defaults")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            return compose(config_name="simulate", overrides=list(overrides))

    def test_default_is_disaggregate(self):
        from srl.cli.main import build_placement

        assert build_placement(self._compose().placement) == {"colocate": False}

    def test_colocate_needs_both_handover_times(self):
        from srl.cli.main import build_placement

        cfg = self._compose("placement.mode=colocate", "placement.rollout_to_train_s=1.5")
        with pytest.raises(ValueError, match="train_to_rollout_s"):
            build_placement(cfg.placement)

    def test_colocate_passes_both_times_through(self):
        from srl.cli.main import build_placement

        cfg = self._compose(
            "placement.mode=colocate", "placement.rollout_to_train_s=1.5", "placement.train_to_rollout_s=2.5"
        )
        assert build_placement(cfg.placement) == {
            "colocate": True,
            "rollout_to_train_time": 1.5,
            "train_to_rollout_time": 2.5,
        }

    def test_a_handover_time_under_disaggregate_is_refused(self):
        from srl.cli.main import build_placement

        cfg = self._compose("placement.rollout_to_train_s=1.5")
        with pytest.raises(ValueError, match="only applies"):
            build_placement(cfg.placement)

    def test_an_unknown_mode_is_refused(self):
        from srl.cli.main import build_placement

        with pytest.raises(ValueError, match="Unknown placement mode"):
            build_placement(self._compose("placement.mode=hybrid").placement)
