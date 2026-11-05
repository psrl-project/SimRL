"""Continuous-family fitting shared by the single-turn and agentic workload fits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np

AxisMode: TypeAlias = Literal["exact", "fit"]

_SKEW_THRESHOLD = 0.5  # Bulmer's rule of thumb magnitude for "skewed."


@dataclass(frozen=True)
class ContinuousFit:
    """One fitted 1-D continuous family: lognormal (possibly reflected) or normal.

    A lognormal cannot fit data that includes non-positive values, so whenever
    `family == "lognormal"`, the data was first mapped onto a strictly positive series
    `y` by one affine transform, and the lognormal was fit to `y`, not to the original
    values:

        y = anchor - values   if reflected else   values - anchor

    `anchor` and `reflected` together record that transform so
    `sample_continuous_family` can invert it exactly. For a `family == "normal"` fit,
    `anchor` is unused (always 0.0) and `reflected` is always False: no transform was
    needed.
    """

    family: Literal["lognormal", "normal"]
    params: tuple[float, float]
    anchor: float
    reflected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "params": [float(p) for p in self.params],
            "anchor": float(self.anchor),
            "reflected": bool(self.reflected),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ContinuousFit":
        return cls(
            family=value["family"],
            params=(float(value["params"][0]), float(value["params"][1])),
            anchor=float(value["anchor"]),
            reflected=bool(value["reflected"]),
        )


def fit_continuous_family(values: np.ndarray) -> ContinuousFit:
    """
    Select and fit one of {lognormal, reflected lognormal, normal} by skewness.

    `values` may be signed (pooled log-residuals, centered near zero) or strictly positive
    (prompt lengths). See `ContinuousFit` for how a signed series is made positive before a
    lognormal fit. A near-zero-variance `values` (e.g. every residual is exactly 0, which
    happens when `group_size == 1`) makes `scipy.stats.skew` return `nan`, so both
    comparisons below are False and this falls through to the normal branch, which fits
    `(mu, sigma=0)` and samples the constant exactly.

    Args:
        values (np.ndarray): A 1-D sample with at least one element.

    Returns:
        ContinuousFit: the selected family and its parameters.
    """
    # Deferred because only workload fitting needs scipy, and every other workload
    # source should not pay its import.
    from scipy import stats  # noqa: PLC0415

    values = np.asarray(values, dtype=np.float64)
    skewness = float(stats.skew(values))
    if skewness < -_SKEW_THRESHOLD:
        anchor = float(np.max(values)) + 1.0
        y = anchor - values
        shape, _loc, scale = stats.lognorm.fit(y, floc=0)
        return ContinuousFit(
            family="lognormal",
            params=(float(shape), float(scale)),
            anchor=anchor,
            reflected=True,
        )
    if skewness > _SKEW_THRESHOLD:
        anchor = min(0.0, float(np.min(values)) - 1.0)
        y = values - anchor
        shape, _loc, scale = stats.lognorm.fit(y, floc=0)
        return ContinuousFit(
            family="lognormal",
            params=(float(shape), float(scale)),
            anchor=anchor,
            reflected=False,
        )
    mu, sigma = stats.norm.fit(values)
    return ContinuousFit(
        family="normal", params=(float(mu), float(sigma)), anchor=0.0, reflected=False
    )


def sample_continuous_family(
    fit: ContinuousFit, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw `n` samples from a `ContinuousFit`, inverting its fit-time transform."""
    # Deferred: see fit_continuous_family.
    from scipy import stats  # noqa: PLC0415

    if fit.family == "normal":
        mu, sigma = fit.params
        return stats.norm.rvs(loc=mu, scale=sigma, size=n, random_state=rng)
    shape, scale = fit.params
    y = stats.lognorm.rvs(shape, loc=0, scale=scale, size=n, random_state=rng)
    return (fit.anchor - y) if fit.reflected else (y + fit.anchor)


def capped_fraction(lengths: list[int], max_output_tokens: int) -> float:
    """Fraction of `lengths` at or above `max_output_tokens` (`p_cap`)."""
    lengths = list(lengths)
    if not lengths:
        raise ValueError("capped_fraction needs at least one length.")
    return sum(1 for value in lengths if value >= max_output_tokens) / len(lengths)


def round_length(value: float, *, cap: int | None = None) -> int:
    """Round a continuous length to a valid positive integer token count."""
    rounded = max(1, int(round(value)))
    if cap is not None:
        rounded = min(cap, rounded)
    return rounded
