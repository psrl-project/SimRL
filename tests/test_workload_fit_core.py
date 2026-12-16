"""The public continuous-fit core shared by both workload fits."""

from __future__ import annotations

import numpy as np
import pytest

from srl.workload.fit_core import (
    ContinuousFit,
    capped_fraction,
    fit_continuous_family,
    round_length,
    sample_continuous_family,
)


def test_lognormal_fit_round_trips_its_transform():
    values = np.exp(np.random.default_rng(0).normal(5.0, 0.3, size=500))
    fit = fit_continuous_family(values)
    assert fit.family == "lognormal"
    assert isinstance(fit, ContinuousFit)
    samples = sample_continuous_family(fit, 1000, np.random.default_rng(1))
    assert samples.shape == (1000,)
    assert samples.min() > 0


def test_capped_fraction_counts_values_at_the_cap():
    assert capped_fraction([100, 200, 300], max_output_tokens=200) == 2 / 3


def test_round_length_floors_at_one_and_caps():
    assert round_length(0.2) == 1
    assert round_length(999.0, cap=100) == 100


def test_reflected_lognormal_fit_inverts_its_transform():
    rng = np.random.default_rng(2)
    values = -np.exp(rng.normal(5.0, 0.3, size=500))
    fit = fit_continuous_family(values)
    assert fit.family == "lognormal"
    assert fit.reflected is True
    samples = sample_continuous_family(fit, 20_000, np.random.default_rng(3))
    assert samples.mean() == pytest.approx(values.mean(), rel=0.05)
