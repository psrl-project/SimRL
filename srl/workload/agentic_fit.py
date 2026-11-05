"""Fit a sampleable agentic workload model from a small real trace, for larger synthetic sampling.

Parallel to `fit.py`, not a modification of it: `srl/workload/agentic.py`'s own module docstring
already frames this module's relationship to it the same way `agentic.py` itself relates to
`grouped.py`/`trace.py` -- "Parallel to `grouped.py`/`trace.py`, not a modification of either."
`fit.py`'s own docstring explicitly anticipated this file: "An agentic trace... has more
candidate axes -- turn count, per-turn generation length, tool-injected tokens, tool latency --
and the same exact/fit-per-axis pattern could extend to them later."

Collecting a real agentic trace at simulation scale defeats the simulator's purpose for exactly
the same reason it does for the non-agentic case (see `fit.py`'s own docstring): if you can run
the full scale for real, you don't need to simulate it.

Five independent axes, each toggleable between "exact" and "fit" (`AxisMode`, imported from
`.fit`), any combination valid:

* `prompt`: the marginal distribution of `prompt_len` across groups -- identical in spirit to
  `fit.py`'s own prompt axis.
* `turn_count`: how many tool turns a trajectory has. Always exactly one value per trajectory.
* `next_gen_len`: how long each generation turn is. `first_gen_len` (on `AgenticTrajectory`, not
  `ToolTurn`) is "turn 0"'s generation length and is folded into the SAME pool as every turn's
  own `next_gen_len`, since both measure the same thing at different positions in a trajectory.
  A trajectory with `turn_count` turns contributes `turn_count + 1` values to this axis.
* `tool_tokens`: tokens a tool call injects, per turn. A trajectory contributes exactly
  `turn_count` values (zero for a trajectory with no turns -- it has nothing to contribute).
* `tool_latency`: simulated tool-call wall-clock seconds, per turn. Same shape as `tool_tokens`.

`group_size` is read from the real seed trace and carried through unchanged, exactly as in
`fit.py`; it is not an axis.

All four of {`turn_count`, `next_gen_len`, `tool_tokens`, `tool_latency`} reduce to ONE shared
mechanism (`_AxisFit`/`_fit_axis`/`_sample_axis`), parameterized only by how to extract a
trajectory's own raw per-unit value list for that axis, and by which log-domain transform
applies. `next_gen_len` always uses plain `log`/`exp`, exactly like `fit.py`'s own
`_group_center` (a generation turn always produces at least one token, so its domain never
touches 0). `turn_count`, `tool_tokens`, and `tool_latency` use `log1p`/`expm1` instead: all
three can legitimately be exactly 0 in real data (an ordinary single-turn trajectory has
`turns == ()`; `srl/workload/agentic_trace.py` floors a negative `tool_tokens`/`tool_latency` to
exactly 0 rather than discarding it), and a plain `log(0)` is undefined.

Every cap (the Bernoulli point mass `fit` mode samples against) is INFERRED from the small real
seed sample itself -- `cap = max(the sample's own raw values)` -- never read from trace metadata.
Unlike a joint trace's header, an agentic trace carries no recorded generation cap anywhere (no
`_meta` field, nothing `parse_batch_rollout` extracts). A small seed sample that never happened
to record its true real-world cap will therefore under- or over-estimate it accordingly. This is
a known limitation of fitting from a small sample, not a bug, and there is no workaround for it
here: the honest answer is to disclose it, not paper over it.

The "exact" mode donor mechanism: each synthetic trajectory gets exactly ONE donor real
`AgenticTrajectory`, used as the source for every axis set to "exact" for that trajectory. When
`prompt_mode="exact"`, the donor falls out of the group bootstrap for free (the real trajectory
already at this slot's position in the bootstrapped real group). When `prompt_mode="fit"`, the
donor is a uniformly random real trajectory from the flattened pool of every real trajectory
across every real group. An "exact" axis then resamples WITH REPLACEMENT from the donor's own
real per-unit value list for that axis -- not a recentered reconstruction, a direct resample --
which is also what naturally handles a length mismatch between a `turn_count_mode="fit"`-sampled
turn count and the donor's own real one. When every one of the five axes is "exact," sampling
is instead a literal, unmodified bootstrap of a whole real group (`_sample_all_exact`), so
"exact" stays bit-exact rather than merely a resample-with-replacement reconstruction of itself.

KNOWN LIMITATION, confirmed accepted rather than worked around: an "exact" content axis does
NOT recenter its donor's absolute values onto a freshly-sampled prompt length when
`prompt_mode="fit"`. The non-agentic `fit.py`'s `group_mode="exact"` recenters in this situation
because it has one shared regression (gated on `prompt_mode`) available regardless of
`group_mode`. Here, each content axis's regression is gated on THAT AXIS's own mode -- there is
no regression to recenter against unless the axis is itself "fit," which would contradict
marking it "exact." Concretely: pairing `prompt_mode="fit"` (sampling an extrapolated prompt
length) with e.g. `next_gen_len_mode="exact"` produces generation lengths at the donor's own
real scale, uncorrelated with how far the sampled prompt extrapolated beyond the seed data's
range. Set that axis to "fit" too if this correlation matters for a given use case.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np

from .agentic import AgenticGroup, AgenticTrajectory, ToolTurn, _trajectory_to_dict
from .fit import (
    AxisMode,
    _capped_fraction,
    _ContinuousFit,
    _fit_continuous_family,
    _round_len,
    _sample_continuous_family,
)

_KIND = "agentic_workload_fit"
_ARTIFACT_VERSION = "1.0"

_LogMode: TypeAlias = Literal["log", "log1p"]

# "log" for a quantity whose domain starts at 1 (next_gen_len: a generation turn always
# produces at least one token). "log1p" for a quantity whose domain legitimately includes 0
# (turn_count, tool_tokens, tool_latency) -- see the module docstring.
_LOG_TRANSFORMS: dict[_LogMode, tuple[Callable[[float], float], Callable[[float], float]]] = {
    "log": (math.log, math.exp),
    "log1p": (math.log1p, math.expm1),
}


def _turn_count_values(trajectory: AgenticTrajectory) -> list[float]:
    """This trajectory's one raw value for the turn_count axis."""
    return [float(len(trajectory.turns))]


def _next_gen_len_values(trajectory: AgenticTrajectory) -> list[float]:
    """This trajectory's raw values for the next_gen_len axis: first_gen_len, then each turn's."""
    return [float(trajectory.first_gen_len)] + [float(turn.next_gen_len) for turn in trajectory.turns]


def _tool_tokens_values(trajectory: AgenticTrajectory) -> list[float]:
    """This trajectory's raw values for the tool_tokens axis. Empty for a zero-turn trajectory."""
    return [float(turn.tool_tokens) for turn in trajectory.turns]


def _tool_latency_values(trajectory: AgenticTrajectory) -> list[float]:
    """This trajectory's raw values for the tool_latency axis. Empty for a zero-turn trajectory."""
    return [turn.tool_latency for turn in trajectory.turns]


@dataclass(frozen=True)
class _AxisFit:
    """One fitted shared trajectory-level axis: turn_count, next_gen_len, tool_tokens, or tool_latency.

    `log_mode` records which of `_LOG_TRANSFORMS` `cap`, the regression, and `residual_family`
    were fit in. `regression_a`/`regression_b`/`regression_sigma` mirror `WorkloadFit`'s own
    `regression_a`/`regression_b`/`regression_sigma` exactly: an OLS fit of this axis's own
    per-trajectory log-domain center against `log(prompt_len)`. `cap`/`p_cap`/`residual_family`
    mirror `WorkloadFit`'s own `max_output_tokens`-driven fields, except `cap` is INFERRED
    (`max` of this axis's own real raw values) rather than a trusted external value.
    """

    log_mode: _LogMode
    cap: float
    p_cap: float
    regression_a: float
    regression_b: float
    regression_sigma: float
    residual_family: _ContinuousFit

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_mode": self.log_mode,
            "cap": float(self.cap),
            "p_cap": float(self.p_cap),
            "regression_a": float(self.regression_a),
            "regression_b": float(self.regression_b),
            "regression_sigma": float(self.regression_sigma),
            "residual_family": self.residual_family.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "_AxisFit":
        return cls(
            log_mode=value["log_mode"],
            cap=float(value["cap"]),
            p_cap=float(value["p_cap"]),
            regression_a=float(value["regression_a"]),
            regression_b=float(value["regression_b"]),
            regression_sigma=float(value["regression_sigma"]),
            residual_family=_ContinuousFit.from_dict(value["residual_family"]),
        )


def _fit_axis(
    trajectories: list[AgenticTrajectory],
    prompt_lens: list[int],
    extract: Callable[[AgenticTrajectory], list[float]],
    *,
    log_mode: _LogMode,
    axis_name: str,
) -> _AxisFit:
    """
    Fit one shared trajectory-level axis: turn_count, next_gen_len, tool_tokens, or tool_latency.

    The same mechanism for all four, parameterized only by `extract` (how to read a
    trajectory's own raw per-unit value list for this axis) and `log_mode`. A trajectory whose
    `extract(...)` is empty (e.g. tool_tokens on a zero-turn trajectory) has no defined center
    and is excluded from both the regression and the residual pool -- this is what makes the
    ">= 2 real trajectories WITH AT LEAST ONE TURN" requirement for tool_tokens/tool_latency and
    the plain ">= 2 real trajectories" requirement for turn_count/next_gen_len fall out of the
    SAME generic check below, rather than needing separate axis-specific validation.

    Args:
        trajectories: Every real trajectory across every real group, flattened.
        prompt_lens: `trajectories[i]`'s own group's `prompt_len`, same length and order.
        extract: Maps one trajectory to its raw (non-log) per-unit value list for this axis.
        log_mode: "log" or "log1p" -- see `_LOG_TRANSFORMS`.
        axis_name: Named in the error message when too few trajectories qualify.

    Returns:
        _AxisFit: ready for `_sample_axis`.

    Raises:
        ValueError: Fewer than 2 trajectories have a non-empty `extract(...)` result.
    """
    log_fn, _exp_fn = _LOG_TRANSFORMS[log_mode]
    per_trajectory = [(prompt_len, extract(t)) for prompt_len, t in zip(prompt_lens, trajectories)]
    qualifying = [(prompt_len, values) for prompt_len, values in per_trajectory if values]
    if len(qualifying) < 2:
        raise ValueError(
            f"{axis_name}_mode='fit' needs at least 2 real trajectories with a defined "
            f"{axis_name} center, got {len(qualifying)}."
        )

    log_prompt = np.array([math.log(prompt_len) for prompt_len, _ in qualifying], dtype=np.float64)
    centers = np.array(
        [float(np.mean([log_fn(v) for v in values])) for _, values in qualifying], dtype=np.float64
    )
    slope, intercept = np.polyfit(log_prompt, centers, deg=1)
    predicted = intercept + slope * log_prompt
    regression_sigma = float(np.sqrt(np.mean((centers - predicted) ** 2)))

    raw_values = [v for _, values in qualifying for v in values]
    cap = float(max(raw_values))
    p_cap = _capped_fraction(raw_values, cap)
    pooled_residuals = [
        log_fn(v) - center for (_, values), center in zip(qualifying, centers) for v in values if v < cap
    ]
    if pooled_residuals:
        residual_family = _fit_continuous_family(np.asarray(pooled_residuals, dtype=np.float64))
    else:
        # Every pooled raw value for this axis is identical (cap == every value), so every
        # within-trajectory residual is 0 and p_cap == 1.0 by construction: the Bernoulli(p_cap)
        # branch in `_sample_axis` always fires (numpy's Generator.random() is strictly < 1.0,
        # verified empirically), so this family is provably never sampled from. A placeholder
        # avoids calling `_fit_continuous_family` on an empty array, which does not raise but
        # silently returns normal(nan, nan) (verified against the installed scipy) -- a NaN
        # artifact that would otherwise persist into this fit's saved JSON for no reason.
        residual_family = _ContinuousFit(family="normal", params=(0.0, 0.0), anchor=0.0, reflected=False)

    return _AxisFit(
        log_mode=log_mode,
        cap=cap,
        p_cap=p_cap,
        regression_a=float(intercept),
        regression_b=float(slope),
        regression_sigma=regression_sigma,
        residual_family=residual_family,
    )


def _sample_axis(axis: _AxisFit, prompt_len: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Draw `n` raw (original-domain, not yet rounded) values for one fitted axis.

    Mirrors `WorkloadFit._sample_center` + `_sample_group_fit`, generalized from a fixed
    `group_size` draws to a variable `n`, and from a fixed `max_output_tokens`/plain-log
    transform to a per-axis inferred `cap`/`log_mode`. The Bernoulli-hit branch returns
    `axis.cap` exactly; the family branch is deliberately NOT pre-clipped at `cap` here -- the
    caller applies the final rounding AND the safety clip together via
    `_round_len`/`_round_count`/`_clip_value`'s own `cap=`, exactly as
    `WorkloadFit._sample_group_fit` itself defers to `_round_len(..., cap=self.max_output_tokens)`
    rather than clipping internally first. Callers MUST pass `cap=` through, or sampled values
    can exceed it (verified empirically against an unclipped call).

    Args:
        axis: The fitted axis.
        prompt_len: This trajectory's own group's prompt length.
        n: How many values to draw. 0 is valid and returns an empty array.
        rng: Shared RNG.

    Returns:
        np.ndarray: `n` raw float values in the axis's original (non-log) domain.
    """
    _log_fn, exp_fn = _LOG_TRANSFORMS[axis.log_mode]
    noise = float(rng.normal(0.0, axis.regression_sigma))
    center = axis.regression_a + axis.regression_b * math.log(prompt_len) + noise
    hits = rng.random(n) < axis.p_cap
    residuals = _sample_continuous_family(axis.residual_family, n, rng)
    return np.array([axis.cap if hit else exp_fn(center + r) for hit, r in zip(hits, residuals)])


def _round_count(value: float, *, cap: int | None = None) -> int:
    """
    Round a continuous value to a valid non-negative integer count (turn_count, tool_tokens).

    Floored at 0, not 1: unlike a generation length (`_round_len`, imported from `.fit`, floored
    at 1), a turn count or a per-turn tool-tokens value is a legitimate, common real value at
    exactly 0 -- a trajectory that never calls a tool (`AgenticTrajectory.turns == ()`), or a
    tool turn whose injected-token count was floored to 0 by `agentic_trace.py`'s
    context-truncation handling. Reusing `_round_len`'s floor of 1 here would make both
    unreachable by sampling even though real data routinely contains them.
    """
    rounded = max(0, int(round(value)))
    if cap is not None:
        rounded = min(cap, rounded)
    return rounded


def _clip_value(value: float, *, cap: float | None = None) -> float:
    """
    Clip a continuous measurement (tool_latency) to a valid non-negative float.

    Mirrors `_round_len`/`_round_count`'s floor-and-cap shape for a quantity that must stay a
    float rather than be rounded to an integer.
    """
    clipped = max(0.0, value)
    if cap is not None:
        clipped = min(cap, clipped)
    return clipped


def _flatten_trajectories(groups: list[AgenticGroup]) -> list[AgenticTrajectory]:
    """Every real trajectory across every real group, in group order."""
    return [t for g in groups for t in g.trajectories]


def _flatten_prompt_lens(groups: list[AgenticGroup]) -> list[int]:
    """`_flatten_trajectories(groups)[i]`'s own group's `prompt_len`, same length and order."""
    return [g.prompt_len for g in groups for _ in g.trajectories]


def _pooled_axis_values(
    trajectories: list[AgenticTrajectory], extract: Callable[[AgenticTrajectory], list[float]]
) -> list[float]:
    """Every value for one axis, pooled across every real trajectory that has at least one."""
    return [v for t in trajectories for v in extract(t)]


def _exact_axis_values(
    donor: AgenticTrajectory,
    n: int,
    extract: Callable[[AgenticTrajectory], list[float]],
    fallback_pool: list[float],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Resample `n` values with replacement from `donor`'s own real per-unit value list.

    Falls back to `fallback_pool` (every real trajectory's pooled values for this same axis)
    when the donor itself has none to offer but `n > 0` values are still needed -- reachable
    when `turn_count_mode='fit'` resolves a turn count that a donor drawn independently of it
    does not itself have matching turns for (see `AgenticWorkloadFit.fit`'s validation of this
    combination, which guarantees `fallback_pool` is non-empty whenever this path can be hit).

    Args:
        donor: This trajectory's one chosen donor.
        n: How many values are needed. 0 is valid regardless of pool contents (verified: numpy
            does not require a non-empty pool when no draws are requested).
        extract: Maps a trajectory to its raw per-unit value list for this axis.
        fallback_pool: Every real trajectory's pooled values for this axis.
        rng: Shared RNG.

    Returns:
        np.ndarray: `n` raw float values, resampled with replacement.
    """
    donor_values = extract(donor)
    pool = np.asarray(donor_values if donor_values else fallback_pool, dtype=np.float64)
    return pool[rng.integers(0, len(pool), size=n)]


def _validate_agentic_groups(groups: list[AgenticGroup]) -> int:
    """Check non-empty, uniform group_size (trajectories per group); return it."""
    if not groups:
        raise ValueError("AgenticWorkloadFit needs at least one real group.")
    group_size = len(groups[0].trajectories)
    if group_size == 0:
        raise ValueError("Every group must hold at least one trajectory.")
    if any(len(g.trajectories) != group_size for g in groups):
        offending = next(len(g.trajectories) for g in groups if len(g.trajectories) != group_size)
        raise ValueError(
            f"Every group must hold the same number of trajectories, expected {group_size}, "
            f"got {offending}."
        )
    return group_size


def _trajectory_from_dict(value: dict[str, Any]) -> AgenticTrajectory:
    return AgenticTrajectory(
        first_gen_len=int(value["first_gen_len"]),
        turns=tuple(
            ToolTurn(
                tool_tokens=int(turn["tool_tokens"]),
                tool_latency=float(turn["tool_latency"]),
                next_gen_len=int(turn["next_gen_len"]),
            )
            for turn in value["turns"]
        ),
    )


def _group_from_dict(value: dict[str, Any]) -> AgenticGroup:
    return AgenticGroup(
        group_id=int(value["group_id"]),
        prompt_len=int(value["prompt_len"]),
        trajectories=tuple(_trajectory_from_dict(t) for t in value["trajectories"]),
    )


@dataclass(frozen=True)
class AgenticWorkloadFit:
    """A fitted model that samples a larger synthetic `AgenticGroup` trace from a small real one.

    Build with `AgenticWorkloadFit.fit(...)`, sample with `.sample(n_groups, seed)`. The result
    plugs into `AgenticWorkload.from_groups(...)`. See the module docstring for the five axes,
    the shared fit/sample mechanism, the "exact" donor mechanism, and the two disclosed
    limitations (inferred caps, no recentering for exact axes).
    """

    prompt_mode: AxisMode
    turn_count_mode: AxisMode
    next_gen_len_mode: AxisMode
    tool_tokens_mode: AxisMode
    tool_latency_mode: AxisMode
    group_size: int
    real_groups: tuple[AgenticGroup, ...]
    prompt_family: _ContinuousFit | None
    turn_count_fit: _AxisFit | None
    next_gen_len_fit: _AxisFit | None
    tool_tokens_fit: _AxisFit | None
    tool_latency_fit: _AxisFit | None

    def __post_init__(self) -> None:
        for name, mode in (
            ("prompt_mode", self.prompt_mode),
            ("turn_count_mode", self.turn_count_mode),
            ("next_gen_len_mode", self.next_gen_len_mode),
            ("tool_tokens_mode", self.tool_tokens_mode),
            ("tool_latency_mode", self.tool_latency_mode),
        ):
            if mode not in ("exact", "fit"):
                raise ValueError(f"Unknown {name} {mode!r}, expected 'exact' or 'fit'.")
        _validate_agentic_groups(list(self.real_groups))
        if self.prompt_mode == "fit" and self.prompt_family is None:
            raise ValueError("prompt_mode='fit' requires prompt_family.")
        if self.turn_count_mode == "fit" and self.turn_count_fit is None:
            raise ValueError("turn_count_mode='fit' requires turn_count_fit.")
        if self.next_gen_len_mode == "fit" and self.next_gen_len_fit is None:
            raise ValueError("next_gen_len_mode='fit' requires next_gen_len_fit.")
        if self.tool_tokens_mode == "fit" and self.tool_tokens_fit is None:
            raise ValueError("tool_tokens_mode='fit' requires tool_tokens_fit.")
        if self.tool_latency_mode == "fit" and self.tool_latency_fit is None:
            raise ValueError("tool_latency_mode='fit' requires tool_latency_fit.")

    @classmethod
    def fit(
        cls,
        groups: list[AgenticGroup],
        *,
        prompt_mode: AxisMode,
        turn_count_mode: AxisMode,
        next_gen_len_mode: AxisMode,
        tool_tokens_mode: AxisMode,
        tool_latency_mode: AxisMode,
    ) -> "AgenticWorkloadFit":
        """
        Fit a sampleable model from a small real agentic trace.

        Args:
            groups: The real seed trace's groups. At least one; `prompt_mode="fit"` needs at
                least two.
            prompt_mode: "exact" bootstraps whole real `(prompt_len, group)` rows. "fit" samples
                fresh prompt lengths from a fitted continuous family.
            turn_count_mode: "exact" copies a donor trajectory's own turn count. "fit" draws
                from a distribution fit across every real trajectory's turn count, correlated
                to `log(prompt_len)` via a regression.
            next_gen_len_mode: "exact" resamples from a donor's own `first_gen_len` plus every
                turn's `next_gen_len` (one pooled axis). "fit" draws from a distribution fit
                across every real trajectory's pooled generation lengths.
            tool_tokens_mode: "exact" resamples from a donor's own per-turn `tool_tokens`
                (empty for a zero-turn donor, in which case this falls back to every real
                trajectory's pooled values). "fit" draws from a distribution fit across every
                real trajectory that has at least one turn.
            tool_latency_mode: Same as `tool_tokens_mode`, for `tool_latency`.

        Returns:
            AgenticWorkloadFit: ready for `.sample(n_groups, seed)`.

        Raises:
            ValueError: `groups` is empty or ragged; any mode is not "exact"/"fit";
                `prompt_mode="fit"` was given fewer than 2 groups; `turn_count_mode="fit"` or
                `next_gen_len_mode="fit"` was given fewer than 2 real trajectories;
                `tool_tokens_mode="fit"` or `tool_latency_mode="fit"` was given fewer than 2
                real trajectories with at least one turn; or `turn_count_mode="fit"` is combined
                with `tool_tokens_mode="exact"`/`tool_latency_mode="exact"` while no real
                trajectory anywhere has a turn (the donor-coverage fallback would be empty).
        """
        modes = {
            "prompt_mode": prompt_mode,
            "turn_count_mode": turn_count_mode,
            "next_gen_len_mode": next_gen_len_mode,
            "tool_tokens_mode": tool_tokens_mode,
            "tool_latency_mode": tool_latency_mode,
        }
        for name, mode in modes.items():
            if mode not in ("exact", "fit"):
                raise ValueError(f"Unknown {name} {mode!r}, expected 'exact' or 'fit'.")
        group_size = _validate_agentic_groups(groups)

        prompt_family: _ContinuousFit | None = None
        if prompt_mode == "fit":
            if len(groups) < 2:
                raise ValueError(
                    "prompt_mode='fit' needs at least 2 real groups to fit a prompt length "
                    f"distribution, got {len(groups)}."
                )
            prompt_lengths = np.asarray([g.prompt_len for g in groups], dtype=np.float64)
            prompt_family = _fit_continuous_family(prompt_lengths)

        flat_trajectories = _flatten_trajectories(groups)
        flat_prompt_lens = _flatten_prompt_lens(groups)

        if turn_count_mode == "fit" and (tool_tokens_mode == "exact" or tool_latency_mode == "exact"):
            if not any(t.turns for t in flat_trajectories):
                blocking = "tool_tokens_mode='exact'" if tool_tokens_mode == "exact" else "tool_latency_mode='exact'"
                raise ValueError(
                    f"{blocking} needs at least one real trajectory with at least one turn to "
                    "resample from when turn_count_mode='fit' can produce a turn count a donor "
                    "drawn independently of it does not itself have matching turns for, but "
                    "every real trajectory has zero turns."
                )

        turn_count_fit = (
            _fit_axis(
                flat_trajectories, flat_prompt_lens, _turn_count_values, log_mode="log1p", axis_name="turn_count"
            )
            if turn_count_mode == "fit"
            else None
        )
        next_gen_len_fit = (
            _fit_axis(
                flat_trajectories, flat_prompt_lens, _next_gen_len_values, log_mode="log", axis_name="next_gen_len"
            )
            if next_gen_len_mode == "fit"
            else None
        )
        tool_tokens_fit = (
            _fit_axis(
                flat_trajectories, flat_prompt_lens, _tool_tokens_values, log_mode="log1p", axis_name="tool_tokens"
            )
            if tool_tokens_mode == "fit"
            else None
        )
        tool_latency_fit = (
            _fit_axis(
                flat_trajectories, flat_prompt_lens, _tool_latency_values, log_mode="log1p", axis_name="tool_latency"
            )
            if tool_latency_mode == "fit"
            else None
        )

        return cls(
            prompt_mode=prompt_mode,
            turn_count_mode=turn_count_mode,
            next_gen_len_mode=next_gen_len_mode,
            tool_tokens_mode=tool_tokens_mode,
            tool_latency_mode=tool_latency_mode,
            group_size=group_size,
            real_groups=tuple(groups),
            prompt_family=prompt_family,
            turn_count_fit=turn_count_fit,
            next_gen_len_fit=next_gen_len_fit,
            tool_tokens_fit=tool_tokens_fit,
            tool_latency_fit=tool_latency_fit,
        )

    def sample(self, n_groups: int, seed: int) -> list[AgenticGroup]:
        """
        Sample a synthetic trace of `n_groups` groups.

        Args:
            n_groups: Number of synthetic groups to produce. At least 1.
            seed: RNG seed. The same seed always reproduces the same output.

        Returns:
            list[AgenticGroup]: Synthetic groups, `group_id` 0..n_groups-1 in sampled order,
            each holding `self.group_size` trajectories.
        """
        if n_groups < 1:
            raise ValueError(f"n_groups must be at least 1, got {n_groups!r}.")
        rng = np.random.default_rng(seed)
        if self._all_exact():
            return self._sample_all_exact(n_groups, rng)
        return self._sample_general(n_groups, rng)

    def _all_exact(self) -> bool:
        """Whether every one of the five axes is "exact" (the bit-exact bootstrap combo)."""
        return (
            self.prompt_mode,
            self.turn_count_mode,
            self.next_gen_len_mode,
            self.tool_tokens_mode,
            self.tool_latency_mode,
        ) == ("exact", "exact", "exact", "exact", "exact")

    def _sample_all_exact(self, n_groups: int, rng: np.random.Generator) -> list[AgenticGroup]:
        """Bootstrap whole real groups, unmodified -- mirrors `WorkloadFit._sample_exact_exact`.

        A literal passthrough rather than a round trip through donor resampling (which could
        repeat or skip real values even when drawing exactly as many as the donor has), so
        "exact" is bit-exact, not merely distributionally close.
        """
        indices = rng.integers(0, len(self.real_groups), size=n_groups)
        return [
            AgenticGroup(
                group_id=i,
                prompt_len=self.real_groups[idx].prompt_len,
                trajectories=self.real_groups[idx].trajectories,
            )
            for i, idx in enumerate(indices)
        ]

    def _sample_general(self, n_groups: int, rng: np.random.Generator) -> list[AgenticGroup]:
        """Every combination other than all-exact: each axis resolves independently per trajectory."""
        flat_trajectories = _flatten_trajectories(list(self.real_groups))
        next_gen_len_fallback = _pooled_axis_values(flat_trajectories, _next_gen_len_values)
        tool_tokens_fallback = _pooled_axis_values(flat_trajectories, _tool_tokens_values)
        tool_latency_fallback = _pooled_axis_values(flat_trajectories, _tool_latency_values)

        prompt_lengths: np.ndarray | None = None
        if self.prompt_mode == "fit":
            prompt_lengths = _sample_continuous_family(self.prompt_family, n_groups, rng)

        groups = []
        for i in range(n_groups):
            if self.prompt_mode == "exact":
                anchor = self.real_groups[rng.integers(0, len(self.real_groups))]
                prompt_len = anchor.prompt_len
                slot_donors: list[AgenticTrajectory] | None = list(anchor.trajectories)
            else:
                prompt_len = _round_len(float(prompt_lengths[i]))
                slot_donors = None

            trajectories = []
            for slot in range(self.group_size):
                donor = (
                    slot_donors[slot]
                    if slot_donors is not None
                    else flat_trajectories[rng.integers(0, len(flat_trajectories))]
                )
                trajectories.append(
                    self._sample_trajectory(
                        prompt_len,
                        donor,
                        rng,
                        next_gen_len_fallback,
                        tool_tokens_fallback,
                        tool_latency_fallback,
                    )
                )
            groups.append(AgenticGroup(group_id=i, prompt_len=prompt_len, trajectories=tuple(trajectories)))
        return groups

    def _sample_trajectory(
        self,
        prompt_len: int,
        donor: AgenticTrajectory,
        rng: np.random.Generator,
        next_gen_len_fallback: list[float],
        tool_tokens_fallback: list[float],
        tool_latency_fallback: list[float],
    ) -> AgenticTrajectory:
        """Resolve one synthetic trajectory's four trajectory-level axes, in dependency order.

        turn_count must resolve first: next_gen_len/tool_tokens/tool_latency all need it to know
        how many values to draw.
        """
        if self.turn_count_mode == "exact":
            turn_count = len(donor.turns)
        else:
            raw_turn_count = _sample_axis(self.turn_count_fit, prompt_len, 1, rng)[0]
            turn_count = _round_count(raw_turn_count, cap=int(self.turn_count_fit.cap))

        n_gen = turn_count + 1
        if self.next_gen_len_mode == "exact":
            raw_gen = _exact_axis_values(donor, n_gen, _next_gen_len_values, next_gen_len_fallback, rng)
            cap_gen = None
        else:
            raw_gen = _sample_axis(self.next_gen_len_fit, prompt_len, n_gen, rng)
            cap_gen = int(self.next_gen_len_fit.cap)
        gen_values = [_round_len(v, cap=cap_gen) for v in raw_gen]
        first_gen_len, next_gen_lens = gen_values[0], gen_values[1:]

        if self.tool_tokens_mode == "exact":
            raw_tt = _exact_axis_values(donor, turn_count, _tool_tokens_values, tool_tokens_fallback, rng)
            cap_tt = None
        else:
            raw_tt = _sample_axis(self.tool_tokens_fit, prompt_len, turn_count, rng)
            cap_tt = int(self.tool_tokens_fit.cap)
        tool_tokens_values = [_round_count(v, cap=cap_tt) for v in raw_tt]

        if self.tool_latency_mode == "exact":
            raw_tl = _exact_axis_values(donor, turn_count, _tool_latency_values, tool_latency_fallback, rng)
            cap_tl = None
        else:
            raw_tl = _sample_axis(self.tool_latency_fit, prompt_len, turn_count, rng)
            cap_tl = self.tool_latency_fit.cap
        tool_latency_values = [_clip_value(v, cap=cap_tl) for v in raw_tl]

        turns = tuple(
            ToolTurn(tool_tokens=tt, tool_latency=tl, next_gen_len=ngl)
            for tt, tl, ngl in zip(tool_tokens_values, tool_latency_values, next_gen_lens)
        )
        return AgenticTrajectory(first_gen_len=first_gen_len, turns=turns)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-compatible containers (mirrors `WorkloadFit.to_dict`)."""
        return {
            "kind": _KIND,
            "artifact_version": _ARTIFACT_VERSION,
            "prompt_mode": self.prompt_mode,
            "turn_count_mode": self.turn_count_mode,
            "next_gen_len_mode": self.next_gen_len_mode,
            "tool_tokens_mode": self.tool_tokens_mode,
            "tool_latency_mode": self.tool_latency_mode,
            "group_size": self.group_size,
            "real_groups": [
                {
                    "group_id": g.group_id,
                    "prompt_len": g.prompt_len,
                    "trajectories": [_trajectory_to_dict(t) for t in g.trajectories],
                }
                for g in self.real_groups
            ],
            "prompt_family": self.prompt_family.to_dict() if self.prompt_family is not None else None,
            "turn_count_fit": self.turn_count_fit.to_dict() if self.turn_count_fit is not None else None,
            "next_gen_len_fit": self.next_gen_len_fit.to_dict() if self.next_gen_len_fit is not None else None,
            "tool_tokens_fit": self.tool_tokens_fit.to_dict() if self.tool_tokens_fit is not None else None,
            "tool_latency_fit": self.tool_latency_fit.to_dict() if self.tool_latency_fit is not None else None,
        }

    def save(self, path: str | Path) -> Path:
        """Atomically save as formatted JSON (mirrors `WorkloadFit.save`)."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AgenticWorkloadFit":
        """Reconstruct from `to_dict`'s output, validating the envelope."""
        kind = str(value.get("kind", ""))
        if kind != _KIND:
            raise ValueError(f"Not a {_KIND!r} artifact: kind={kind!r}.")
        version = str(value.get("artifact_version", ""))
        if version != _ARTIFACT_VERSION:
            raise ValueError(
                f"Unsupported {_KIND} artifact_version {version!r}, expected {_ARTIFACT_VERSION!r}."
            )
        prompt_family = value.get("prompt_family")
        turn_count_fit = value.get("turn_count_fit")
        next_gen_len_fit = value.get("next_gen_len_fit")
        tool_tokens_fit = value.get("tool_tokens_fit")
        tool_latency_fit = value.get("tool_latency_fit")
        return cls(
            prompt_mode=value["prompt_mode"],
            turn_count_mode=value["turn_count_mode"],
            next_gen_len_mode=value["next_gen_len_mode"],
            tool_tokens_mode=value["tool_tokens_mode"],
            tool_latency_mode=value["tool_latency_mode"],
            group_size=int(value["group_size"]),
            real_groups=tuple(_group_from_dict(g) for g in value["real_groups"]),
            prompt_family=_ContinuousFit.from_dict(prompt_family) if prompt_family is not None else None,
            turn_count_fit=_AxisFit.from_dict(turn_count_fit) if turn_count_fit is not None else None,
            next_gen_len_fit=_AxisFit.from_dict(next_gen_len_fit) if next_gen_len_fit is not None else None,
            tool_tokens_fit=_AxisFit.from_dict(tool_tokens_fit) if tool_tokens_fit is not None else None,
            tool_latency_fit=_AxisFit.from_dict(tool_latency_fit) if tool_latency_fit is not None else None,
        )

    @classmethod
    def load(cls, path: str | Path) -> "AgenticWorkloadFit":
        """Load and validate an `AgenticWorkloadFit` artifact (mirrors `WorkloadFit.load`)."""
        with Path(path).open(encoding="utf-8") as handle:
            value = json.load(handle)
        return cls.from_dict(value)
