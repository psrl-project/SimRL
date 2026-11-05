"""Tests for fitting a sampleable workload model from a small real group trace."""

from __future__ import annotations

import math

import numpy as np
import pytest

from srl.workload.fit import WorkloadFit
from srl.workload.fit_core import (
    capped_fraction,
    fit_continuous_family,
    sample_continuous_family,
)
from srl.workload.trace import RequestGroup


def _real_groups(n: int = 20, group_size: int = 4, seed: int = 0) -> list[RequestGroup]:
    """A small hand-built real trace with a genuine prompt-to-length correlation."""
    rng = np.random.default_rng(seed)
    groups = []
    for i in range(n):
        prompt_len = int(max(1, round(rng.lognormal(mean=math.log(150), sigma=0.3))))
        center = 5.0 + 0.4 * math.log(prompt_len) + rng.normal(0, 0.1)
        lens = np.clip(np.round(np.exp(center + rng.normal(0, 0.3, size=group_size))), 1, 2000).astype(int)
        groups.append(RequestGroup(group_id=i, prompt_len=prompt_len, output_lens=tuple(int(x) for x in lens)))
    return groups


class TestFitContinuousFamily:
    def test_right_skewed_positive_data_picks_lognormal_without_a_shift(self):
        """Prompt-length-shaped input: already positive, so the shift must be a no-op."""
        rng = np.random.default_rng(0)
        values = rng.lognormal(mean=4.0, sigma=1.0, size=300)
        fit = fit_continuous_family(values)
        assert fit.family == "lognormal"
        assert fit.reflected is False
        assert fit.anchor == 0.0

    def test_left_skewed_data_picks_reflected_lognormal(self):
        rng = np.random.default_rng(0)
        values = -rng.lognormal(mean=4.0, sigma=1.0, size=300)  # negate: flips the skew sign
        fit = fit_continuous_family(values)
        assert fit.family == "lognormal"
        assert fit.reflected is True

    def test_symmetric_data_picks_normal(self):
        rng = np.random.default_rng(0)
        values = rng.normal(loc=0.0, scale=1.0, size=300)
        fit = fit_continuous_family(values)
        assert fit.family == "normal"

    def test_signed_right_skewed_data_is_shifted_before_fitting(self):
        """Residual-shaped input: right-skewed but includes negative values."""
        rng = np.random.default_rng(0)
        values = rng.lognormal(mean=1.0, sigma=0.5, size=300) - 10.0
        fit = fit_continuous_family(values)
        assert fit.family == "lognormal"
        assert fit.reflected is False
        assert fit.anchor < 0.0  # a real shift was applied, unlike the already-positive case
        samples = sample_continuous_family(fit, 20_000, np.random.default_rng(1))
        assert np.mean(samples) == pytest.approx(np.mean(values), rel=0.1)

    def test_a_constant_array_degenerates_to_a_zero_variance_normal(self):
        """group_size=1 makes every residual exactly 0; skew(constant) is nan, not an error."""
        fit = fit_continuous_family(np.zeros(20))
        assert fit.family == "normal"
        assert fit.params == (0.0, 0.0)
        samples = sample_continuous_family(fit, 5, np.random.default_rng(0))
        assert np.all(samples == 0.0)


class TestCappedFraction:
    def test_recovers_a_known_truncation_fraction(self):
        lengths = [100] * 90 + [2000] * 10  # exactly 10% at the cap
        assert capped_fraction(lengths, max_output_tokens=2000) == pytest.approx(0.10)

    def test_a_value_exactly_at_the_cap_counts_as_capped(self):
        assert capped_fraction([2000], max_output_tokens=2000) == pytest.approx(1.0)

    def test_values_above_the_cap_count_as_capped_too(self):
        assert capped_fraction([100, 100, 2500], max_output_tokens=2000) == pytest.approx(1 / 3)


class TestFitValidation:
    def test_rejects_an_empty_groups_list(self):
        with pytest.raises(ValueError, match="at least one"):
            WorkloadFit.fit([], prompt_mode="exact", group_mode="exact", max_output_tokens=2000)

    def test_rejects_ragged_group_sizes(self):
        groups = [
            RequestGroup(group_id=0, prompt_len=100, output_lens=(10, 20)),
            RequestGroup(group_id=1, prompt_len=200, output_lens=(10, 20, 30)),
        ]
        with pytest.raises(ValueError, match="same number of responses"):
            WorkloadFit.fit(groups, prompt_mode="exact", group_mode="exact", max_output_tokens=2000)

    def test_rejects_an_unknown_prompt_mode(self):
        with pytest.raises(ValueError, match="prompt_mode"):
            WorkloadFit.fit(_real_groups(), prompt_mode="bogus", group_mode="exact", max_output_tokens=2000)

    def test_rejects_an_unknown_group_mode(self):
        with pytest.raises(ValueError, match="group_mode"):
            WorkloadFit.fit(_real_groups(), prompt_mode="exact", group_mode="bogus", max_output_tokens=2000)

    def test_rejects_a_non_positive_max_output_tokens(self):
        with pytest.raises(ValueError, match="max_output_tokens"):
            WorkloadFit.fit(_real_groups(), prompt_mode="exact", group_mode="exact", max_output_tokens=0)

    def test_fit_mode_needs_at_least_two_real_groups(self):
        with pytest.raises(ValueError, match="at least 2 real groups"):
            WorkloadFit.fit(_real_groups(n=1), prompt_mode="fit", group_mode="exact", max_output_tokens=2000)

    def test_group_mode_fit_needs_at_least_one_non_capped_response(self):
        groups = [RequestGroup(group_id=0, prompt_len=100, output_lens=(50, 50))]
        with pytest.raises(ValueError, match="non-capped"):
            WorkloadFit.fit(groups, prompt_mode="exact", group_mode="fit", max_output_tokens=50)


class TestFitSampleAllCombinations:
    @pytest.mark.parametrize("prompt_mode", ["exact", "fit"])
    @pytest.mark.parametrize("group_mode", ["exact", "fit"])
    def test_produces_the_requested_shape(self, prompt_mode, group_mode):
        groups = _real_groups()
        fit = WorkloadFit.fit(groups, prompt_mode=prompt_mode, group_mode=group_mode, max_output_tokens=2000)
        sampled = fit.sample(n_groups=50, seed=7)
        assert len(sampled) == 50
        assert all(len(g.output_lens) == 4 for g in sampled)
        assert all(1 <= v <= 2000 for g in sampled for v in g.output_lens)
        assert all(g.prompt_len >= 1 for g in sampled)


class TestExactPromptInvariant:
    """The single most important correctness property in this module: see fit.py's docstring."""

    @pytest.mark.parametrize("group_mode", ["exact", "fit"])
    def test_every_sampled_prompt_len_is_a_real_recorded_value(self, group_mode):
        groups = _real_groups()
        real_prompt_lens = {g.prompt_len for g in groups}
        fit = WorkloadFit.fit(groups, prompt_mode="exact", group_mode=group_mode, max_output_tokens=2000)
        sampled = fit.sample(n_groups=200, seed=3)
        assert {g.prompt_len for g in sampled} <= real_prompt_lens


class TestExactExactIsABootstrapOfWholeRows:
    def test_sampled_groups_reuse_a_whole_real_row(self):
        groups = _real_groups()
        real_rows = {(g.prompt_len, g.output_lens) for g in groups}
        fit = WorkloadFit.fit(groups, prompt_mode="exact", group_mode="exact", max_output_tokens=2000)
        sampled = fit.sample(n_groups=30, seed=1)
        assert all((g.prompt_len, g.output_lens) in real_rows for g in sampled)


class TestPromptToCenterRegression:
    def test_recovers_the_known_slope_and_intercept(self):
        rng = np.random.default_rng(0)
        n = 200
        prompt_lens = np.round(rng.lognormal(mean=math.log(150), sigma=0.4, size=n)).astype(int)
        true_a, true_b = 5.0, 0.5
        centers = true_a + true_b * np.log(prompt_lens) + rng.normal(0, 0.05, size=n)
        groups = []
        for i in range(n):
            lens = np.clip(np.round(np.exp(centers[i] + rng.normal(0, 0.2, size=4))), 1, 5000).astype(int)
            groups.append(
                RequestGroup(group_id=i, prompt_len=int(prompt_lens[i]), output_lens=tuple(int(x) for x in lens))
            )
        fit = WorkloadFit.fit(groups, prompt_mode="fit", group_mode="exact", max_output_tokens=5000)
        assert fit.regression_a == pytest.approx(true_a, abs=0.3)
        assert fit.regression_b == pytest.approx(true_b, abs=0.3)


class TestStatisticalSanityOfFitFit:
    def test_large_sample_mean_roughly_matches_the_source(self):
        groups = _real_groups(n=60, group_size=8, seed=11)
        real_mean = np.mean([v for g in groups for v in g.output_lens])
        fit = WorkloadFit.fit(groups, prompt_mode="fit", group_mode="fit", max_output_tokens=2000)
        sampled = fit.sample(n_groups=2000, seed=99)
        sampled_mean = np.mean([v for g in sampled for v in g.output_lens])
        assert sampled_mean == pytest.approx(real_mean, rel=0.25)


class TestGroupSizeOneDegeneratesCleanly:
    def test_group_mode_fit_with_group_size_one_does_not_crash(self):
        groups = [RequestGroup(group_id=i, prompt_len=100 + i, output_lens=(200 + i,)) for i in range(10)]
        fit = WorkloadFit.fit(groups, prompt_mode="exact", group_mode="fit", max_output_tokens=10_000)
        sampled = fit.sample(n_groups=20, seed=0)
        assert all(len(g.output_lens) == 1 and g.output_lens[0] >= 1 for g in sampled)


class TestSaveLoadRoundTrip:
    def test_sampling_after_reload_matches_the_original(self, tmp_path):
        groups = _real_groups()
        fit = WorkloadFit.fit(groups, prompt_mode="fit", group_mode="fit", max_output_tokens=2000)
        path = fit.save(tmp_path / "fit.json")
        reloaded = WorkloadFit.load(path)
        assert fit.sample(n_groups=25, seed=5) == reloaded.sample(n_groups=25, seed=5)
