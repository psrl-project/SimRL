"""Tests for fitting a sampleable workload model from a small real agentic trace."""

from __future__ import annotations

import math

import numpy as np
import pytest

from srl.workload.agentic import AgenticGroup, AgenticTrajectory, ToolTurn
from srl.workload.agentic.fit import AgenticWorkloadFit, _AxisFit, _fit_axis, _sample_axis
from srl.workload.fit_core import ContinuousFit


def _trajectory(prompt_center: float, turn_count: int, rng: np.random.Generator) -> AgenticTrajectory:
    """One synthetic real trajectory with a genuine prompt-correlated shape, for fixtures."""
    first_gen_len = max(1, int(round(math.exp(prompt_center + rng.normal(0, 0.2)))))
    turns = tuple(
        ToolTurn(
            tool_tokens=max(0, int(round(rng.normal(20, 5)))),
            tool_latency=max(0.0, float(rng.normal(1.0, 0.3))),
            next_gen_len=max(1, int(round(math.exp(prompt_center + rng.normal(0, 0.2))))),
        )
        for _ in range(turn_count)
    )
    return AgenticTrajectory(first_gen_len=first_gen_len, turns=turns)


def _groups(n: int = 20, group_size: int = 3, seed: int = 0) -> list[AgenticGroup]:
    """A small hand-built real agentic trace with prompt correlation and varied turn counts."""
    rng = np.random.default_rng(seed)
    groups = []
    for i in range(n):
        prompt_len = int(max(1, round(rng.lognormal(mean=math.log(150), sigma=0.3))))
        center = 2.0 + 0.3 * math.log(prompt_len)
        trajectories = tuple(
            _trajectory(center, int(rng.integers(0, 4)), rng) for _ in range(group_size)
        )
        groups.append(AgenticGroup(group_id=i, prompt_len=prompt_len, trajectories=trajectories))
    return groups


ALL_MODES = {
    "prompt_mode": "exact",
    "turn_count_mode": "exact",
    "next_gen_len_mode": "exact",
    "tool_tokens_mode": "exact",
    "tool_latency_mode": "exact",
}


class TestFitAxisSharedMechanism:
    """The shared mechanism behind all four trajectory-level axes."""

    def test_recovers_a_known_regression_slope_and_intercept(self):
        rng = np.random.default_rng(1)
        n = 500
        prompt_lens = np.clip(np.round(rng.lognormal(mean=math.log(150), sigma=0.3, size=n)).astype(int), 1, None)
        true_a, true_b, true_sigma = 2.0, 0.4, 0.15
        centers = true_a + true_b * np.log(prompt_lens) + rng.normal(0, 0.03, size=n)
        trajectories = []
        for i in range(n):
            turn_count = int(rng.integers(1, 4))
            values = np.clip(np.expm1(centers[i] + rng.normal(0, true_sigma, size=turn_count)), 0, 1000)
            trajectories.append(
                AgenticTrajectory(
                    first_gen_len=1,
                    turns=tuple(
                        ToolTurn(tool_tokens=int(round(v)), tool_latency=0.0, next_gen_len=1) for v in values
                    ),
                )
            )
        fit = _fit_axis(
            trajectories,
            prompt_lens.tolist(),
            lambda t: [float(turn.tool_tokens) for turn in t.turns],
            log_mode="log1p",
            axis_name="tool_tokens",
        )
        assert fit.regression_a == pytest.approx(true_a, abs=0.3)
        assert fit.regression_b == pytest.approx(true_b, abs=0.3)

    def test_a_zero_turn_trajectory_does_not_break_the_turn_count_axis(self):
        """turn_count=0 must log1p-transform to 0, not crash via a plain log(0)."""
        trajectories = [
            AgenticTrajectory(first_gen_len=10),
            AgenticTrajectory(first_gen_len=11, turns=(ToolTurn(tool_tokens=5, tool_latency=0.1, next_gen_len=3),)),
        ] * 5
        prompt_lens = [100, 100] * 5
        fit = _fit_axis(
            trajectories, prompt_lens, lambda t: [float(len(t.turns))], log_mode="log1p", axis_name="turn_count"
        )
        assert math.isfinite(fit.regression_a)
        assert math.isfinite(fit.regression_b)
        assert math.isfinite(fit.regression_sigma)

    def test_a_zero_tool_tokens_value_does_not_break_the_axis(self):
        """A single zero-valued element inside an otherwise non-empty list must not crash."""
        trajectories = [
            AgenticTrajectory(
                first_gen_len=10,
                turns=(
                    ToolTurn(tool_tokens=0, tool_latency=0.0, next_gen_len=3),
                    ToolTurn(tool_tokens=8, tool_latency=0.2, next_gen_len=4),
                ),
            )
            for _ in range(5)
        ]
        prompt_lens = [100 + i for i in range(5)]
        fit = _fit_axis(
            trajectories,
            prompt_lens,
            lambda t: [float(turn.tool_tokens) for turn in t.turns],
            log_mode="log1p",
            axis_name="tool_tokens",
        )
        assert math.isfinite(fit.regression_sigma)

    def test_a_zero_variance_axis_degenerates_to_a_point_mass_not_a_crash(self):
        """Every real trajectory has turn_count=3 exactly: cap=3, p_cap=1.0, pooled residuals
        are fully EMPTY (every value is capped) -- this is new relative to fit.py's own
        degenerate case (a non-empty constant array of zero residuals), which this is NOT:
        see AgenticWorkloadFit's placeholder-residual-family guard.
        """
        trajectories = [
            AgenticTrajectory(
                first_gen_len=1,
                turns=(
                    ToolTurn(tool_tokens=0, tool_latency=0.0, next_gen_len=1),
                    ToolTurn(tool_tokens=0, tool_latency=0.0, next_gen_len=1),
                    ToolTurn(tool_tokens=0, tool_latency=0.0, next_gen_len=1),
                ),
            )
            for _ in range(10)
        ]
        prompt_lens = [100 + i for i in range(10)]
        fit = _fit_axis(
            trajectories, prompt_lens, lambda t: [float(len(t.turns))], log_mode="log1p", axis_name="turn_count"
        )
        assert fit.p_cap == pytest.approx(1.0)
        assert fit.residual_family.params == (0.0, 0.0)
        sampled = _sample_axis(fit, prompt_len=150, n=100, rng=np.random.default_rng(0))
        assert np.all(sampled == 3.0)


class TestCapInference:
    def test_recovers_a_known_injected_point_mass(self):
        rng = np.random.default_rng(3)
        n = 500
        prompt_lens = [100] * n
        trajectories = []
        for i in range(n):
            value = 50.0 if i < n * 0.10 else float(rng.integers(5, 20))
            trajectories.append(
                AgenticTrajectory(
                    first_gen_len=1, turns=(ToolTurn(tool_tokens=int(value), tool_latency=0.0, next_gen_len=1),)
                )
            )
        fit = _fit_axis(
            trajectories,
            prompt_lens,
            lambda t: [float(turn.tool_tokens) for turn in t.turns],
            log_mode="log1p",
            axis_name="tool_tokens",
        )
        assert fit.cap == pytest.approx(50.0)
        assert fit.p_cap == pytest.approx(0.10, abs=0.02)

    def test_continuous_no_tie_data_yields_a_near_negligible_p_cap(self):
        """A continuous quantity (tool_latency) essentially never ties at its own sample max."""
        rng = np.random.default_rng(4)
        n = 1000
        prompt_lens = [100] * n
        trajectories = [
            AgenticTrajectory(
                first_gen_len=1,
                turns=(ToolTurn(tool_tokens=1, tool_latency=max(0.0, float(rng.normal(2.0, 0.5))), next_gen_len=1),),
            )
            for _ in range(n)
        ]
        fit = _fit_axis(
            trajectories,
            prompt_lens,
            lambda t: [turn.tool_latency for turn in t.turns],
            log_mode="log1p",
            axis_name="tool_latency",
        )
        assert fit.p_cap == pytest.approx(1.0 / n, abs=1e-9)


class TestSampleAxisRespectsCapOnlyViaTheCaller:
    def test_the_bernoulli_hit_branch_equals_cap_exactly(self):
        axis = _AxisFit(
            log_mode="log1p",
            cap=50.0,
            p_cap=0.9,
            regression_a=2.0,
            regression_b=0.3,
            regression_sigma=0.1,
            residual_family=ContinuousFit(family="normal", params=(0.0, 0.2), anchor=0.0, reflected=False),
        )
        values = _sample_axis(axis, prompt_len=150, n=2000, rng=np.random.default_rng(0))
        assert np.mean(values == 50.0) == pytest.approx(0.9, abs=0.05)


class TestFitValidation:
    def test_rejects_an_empty_groups_list(self):
        with pytest.raises(ValueError, match="at least one"):
            AgenticWorkloadFit.fit([], **ALL_MODES)

    def test_rejects_ragged_group_sizes(self):
        groups = [
            AgenticGroup(group_id=0, prompt_len=100, trajectories=(AgenticTrajectory(first_gen_len=1),)),
            AgenticGroup(
                group_id=1,
                prompt_len=200,
                trajectories=(AgenticTrajectory(first_gen_len=1), AgenticTrajectory(first_gen_len=2)),
            ),
        ]
        with pytest.raises(ValueError, match="same number of trajectories"):
            AgenticWorkloadFit.fit(groups, **ALL_MODES)

    def test_rejects_an_unknown_axis_mode(self):
        with pytest.raises(ValueError, match="turn_count_mode"):
            AgenticWorkloadFit.fit(_groups(), **{**ALL_MODES, "turn_count_mode": "bogus"})

    def test_prompt_fit_mode_needs_at_least_two_real_groups(self):
        with pytest.raises(ValueError, match="at least 2 real groups"):
            AgenticWorkloadFit.fit(_groups(n=1), **{**ALL_MODES, "prompt_mode": "fit"})

    def test_tool_tokens_fit_mode_needs_at_least_two_trajectories_with_a_turn(self):
        groups = [
            AgenticGroup(group_id=0, prompt_len=100, trajectories=(AgenticTrajectory(first_gen_len=1),)),
            AgenticGroup(group_id=1, prompt_len=200, trajectories=(AgenticTrajectory(first_gen_len=2),)),
        ]
        with pytest.raises(ValueError, match="tool_tokens_mode='fit' needs at least 2"):
            AgenticWorkloadFit.fit(groups, **{**ALL_MODES, "tool_tokens_mode": "fit"})

    def test_tool_tokens_exact_with_turn_count_fit_needs_at_least_one_real_turn(self):
        groups = [
            AgenticGroup(group_id=0, prompt_len=100, trajectories=(AgenticTrajectory(first_gen_len=1),)),
            AgenticGroup(group_id=1, prompt_len=200, trajectories=(AgenticTrajectory(first_gen_len=2),)),
        ]
        with pytest.raises(ValueError, match="tool_tokens_mode='exact'"):
            AgenticWorkloadFit.fit(groups, **{**ALL_MODES, "turn_count_mode": "fit"})


class TestFitSampleCombinations:
    @pytest.mark.parametrize(
        "modes",
        [
            ALL_MODES,
            {
                "prompt_mode": "fit",
                "turn_count_mode": "fit",
                "next_gen_len_mode": "fit",
                "tool_tokens_mode": "fit",
                "tool_latency_mode": "fit",
            },
            {
                "prompt_mode": "exact",
                "turn_count_mode": "fit",
                "next_gen_len_mode": "exact",
                "tool_tokens_mode": "fit",
                "tool_latency_mode": "exact",
            },
            {
                "prompt_mode": "fit",
                "turn_count_mode": "exact",
                "next_gen_len_mode": "fit",
                "tool_tokens_mode": "exact",
                "tool_latency_mode": "fit",
            },
        ],
        ids=["all_exact", "all_fit", "mixed_a", "mixed_b"],
    )
    def test_produces_the_requested_shape(self, modes):
        groups = _groups(n=30, group_size=3, seed=2)
        fit = AgenticWorkloadFit.fit(groups, **modes)
        sampled = fit.sample(n_groups=40, seed=7)
        assert len(sampled) == 40
        assert all(len(g.trajectories) == 3 for g in sampled)
        assert all(g.prompt_len >= 1 for g in sampled)
        for g in sampled:
            for t in g.trajectories:
                assert t.first_gen_len >= 1
                for turn in t.turns:
                    assert turn.tool_tokens >= 0
                    assert turn.tool_latency >= 0.0
                    assert turn.next_gen_len >= 1


class TestExactPromptInvariant:
    """The single most important correctness property, mirroring fit.py's own."""

    @pytest.mark.parametrize("turn_count_mode", ["exact", "fit"])
    def test_every_sampled_prompt_len_is_a_real_recorded_value(self, turn_count_mode):
        groups = _groups(n=20, group_size=2, seed=3)
        real_prompt_lens = {g.prompt_len for g in groups}
        fit = AgenticWorkloadFit.fit(
            groups,
            prompt_mode="exact",
            turn_count_mode=turn_count_mode,
            next_gen_len_mode="fit",
            tool_tokens_mode="fit",
            tool_latency_mode="fit",
        )
        sampled = fit.sample(n_groups=100, seed=5)
        assert {g.prompt_len for g in sampled} <= real_prompt_lens


class TestAllExactIsABootstrapOfWholeGroups:
    def test_sampled_groups_reuse_a_whole_real_group(self):
        groups = _groups(n=20, group_size=2, seed=4)
        real_rows = {(g.prompt_len, g.trajectories) for g in groups}
        fit = AgenticWorkloadFit.fit(groups, **ALL_MODES)
        sampled = fit.sample(n_groups=30, seed=1)
        assert all((g.prompt_len, g.trajectories) in real_rows for g in sampled)


class TestZeroTurnTrajectoryHandledEndToEnd:
    def test_a_zero_turn_trajectory_survives_the_all_exact_bootstrap(self):
        groups = [
            AgenticGroup(
                group_id=0,
                prompt_len=100,
                trajectories=(
                    AgenticTrajectory(first_gen_len=10),
                    AgenticTrajectory(
                        first_gen_len=11, turns=(ToolTurn(tool_tokens=5, tool_latency=0.5, next_gen_len=4),)
                    ),
                ),
            )
        ]
        fit = AgenticWorkloadFit.fit(groups, **ALL_MODES)
        sampled = fit.sample(n_groups=5, seed=0)
        assert all(g.trajectories == groups[0].trajectories for g in sampled)
        assert any(len(t.turns) == 0 for g in sampled for t in g.trajectories)

    def test_fit_mode_axes_do_not_crash_when_some_real_trajectories_have_zero_turns(self):
        groups = []
        for i in range(20):
            turn_count = i % 3  # 0, 1, or 2 turns, varying across the trace.
            trajectories = (
                AgenticTrajectory(
                    first_gen_len=10 + i,
                    turns=tuple(
                        ToolTurn(tool_tokens=5 + j, tool_latency=0.1 * (j + 1), next_gen_len=4 + j)
                        for j in range(turn_count)
                    ),
                ),
            )
            groups.append(AgenticGroup(group_id=i, prompt_len=100 + i, trajectories=trajectories))

        fit = AgenticWorkloadFit.fit(
            groups,
            prompt_mode="fit",
            turn_count_mode="fit",
            next_gen_len_mode="fit",
            tool_tokens_mode="fit",
            tool_latency_mode="fit",
        )
        sampled = fit.sample(n_groups=100, seed=2)
        assert len(sampled) == 100
        for g in sampled:
            for t in g.trajectories:
                assert t.first_gen_len >= 1
                for turn in t.turns:
                    assert turn.tool_tokens >= 0
                    assert turn.tool_latency >= 0.0
                    assert turn.next_gen_len >= 1


class TestSaveLoadRoundTrip:
    def test_sampling_after_reload_matches_the_original(self, tmp_path):
        groups = _groups(n=20, group_size=2, seed=6)
        fit = AgenticWorkloadFit.fit(
            groups,
            prompt_mode="fit",
            turn_count_mode="fit",
            next_gen_len_mode="fit",
            tool_tokens_mode="fit",
            tool_latency_mode="fit",
        )
        path = fit.save(tmp_path / "agentic_fit.json")
        reloaded = AgenticWorkloadFit.load(path)
        assert fit.sample(n_groups=25, seed=5) == reloaded.sample(n_groups=25, seed=5)
