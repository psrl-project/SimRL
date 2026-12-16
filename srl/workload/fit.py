"""Fit a sampleable workload model from a small real trace, for larger synthetic sampling.

Collecting a real group trace at the scale a simulation needs defeats the simulator's purpose:
if you can run the full scale for real, you don't need to simulate it. This module is a third
way to build a `GroupedWorkload` (`srl/workload/grouped.py`), alongside hand-tuned parametric
sampling (`distributions.py`) and trace replay (`trace.py`): fit a statistical model from a
SMALL real `RequestGroup` trace, then sample a LARGER synthetic one from that model.

Two independent axes, each toggleable between "exact" and "fit" (`AxisMode`):

* the PROMPT axis: the marginal distribution of `prompt_len` across groups.
* the GROUP-INTERNAL axis: given a group, the distribution of its `group_size` output lengths
  around that group's own log-space center.

Global constraint, non-negotiable: a prompt's length and its group's responses are never
resampled as two independent marginals. A previous mechanism (`fit-prompt`/`fit-output`, removed
in commit 5b7d9930) did exactly that, and silently discarded the correlation that DAPO's
group-relative advantage requires. "exact" mode on the prompt axis always bootstraps a whole real
`(prompt_len, group)` row together; "fit" mode, even though it samples fresh prompt lengths,
explicitly fits and replays the prompt-to-center correlation via a regression (see
`WorkloadFit.fit`) rather than ignoring it.

`group_size` is read from the real seed trace and carried through unchanged; it is not an axis,
and this module never changes it.

Forward-compatibility note (not built here): the per-axis exact/fit toggle and the generic
`fit_continuous_family`/`sample_continuous_family`/`capped_fraction` helpers (in `srl/workload/fit_core.py`)
take plain arrays and make no assumption that there are only two axes. An agentic trace
(`srl/workload/agentic/source.py`) has more candidate axes -- turn count, per-turn generation length,
tool-injected tokens, tool latency -- and the same exact/fit-per-axis pattern could extend to
them later. That extension is out of scope here; nothing below references
`AgenticGroup`/`AgenticTrajectory`.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .fit_core import (
    AxisMode,
    ContinuousFit,
    capped_fraction,
    fit_continuous_family,
    round_length,
    sample_continuous_family,
)
from .trace import RequestGroup, group_from_dict, group_to_dict

_KIND = "workload_fit"
_ARTIFACT_VERSION = "1.0"


def _group_center(output_lens: tuple[int, ...]) -> float:
    """`c_i = mean(log(output_lens))`: one real group's own log-space center."""
    return float(np.mean(np.log(np.asarray(output_lens, dtype=np.float64))))


def _validate_groups(groups: list[RequestGroup]) -> int:
    """Check non-empty, uniform group_size; return that group_size."""
    if not groups:
        raise ValueError("WorkloadFit needs at least one real group.")
    group_size = len(groups[0].output_lens)
    if group_size == 0:
        raise ValueError("Every group must hold at least one response.")
    if any(len(g.output_lens) != group_size for g in groups):
        offending = next(len(g.output_lens) for g in groups if len(g.output_lens) != group_size)
        raise ValueError(
            f"Every group must hold the same number of responses, expected {group_size}, "
            f"got {offending}."
        )
    return group_size


@dataclass(frozen=True)
class WorkloadFit:
    """A fitted model that samples a larger synthetic `RequestGroup` trace from a small real one.

    Build with `WorkloadFit.fit(...)`, sample with `.sample(n_groups, seed)`. The result plugs
    into `GroupedWorkload.from_groups(...)`.
    """

    prompt_mode: AxisMode
    group_mode: AxisMode
    group_size: int
    max_output_tokens: int
    real_groups: tuple[RequestGroup, ...]
    prompt_family: ContinuousFit | None
    regression_a: float | None
    regression_b: float | None
    regression_sigma: float | None
    p_cap: float | None
    residual_family: ContinuousFit | None

    def __post_init__(self) -> None:
        if self.prompt_mode not in ("exact", "fit"):
            raise ValueError(f"Unknown prompt_mode {self.prompt_mode!r}, expected 'exact' or 'fit'.")
        if self.group_mode not in ("exact", "fit"):
            raise ValueError(f"Unknown group_mode {self.group_mode!r}, expected 'exact' or 'fit'.")
        if self.max_output_tokens < 1:
            raise ValueError(f"max_output_tokens must be positive, got {self.max_output_tokens!r}.")
        _validate_groups(list(self.real_groups))
        if self.prompt_mode == "fit" and (
            self.prompt_family is None
            or self.regression_a is None
            or self.regression_b is None
            or self.regression_sigma is None
        ):
            raise ValueError("prompt_mode='fit' requires prompt_family and regression_a/b/sigma.")
        if self.group_mode == "fit" and (self.p_cap is None or self.residual_family is None):
            raise ValueError("group_mode='fit' requires p_cap and residual_family.")

    @classmethod
    def fit(
        cls,
        groups: list[RequestGroup],
        *,
        prompt_mode: AxisMode,
        group_mode: AxisMode,
        max_output_tokens: int,
    ) -> "WorkloadFit":
        """
        Fit a sampleable model from a small real group trace.

        Args:
            groups: The real seed trace's groups. At least one; `prompt_mode="fit"` needs at
                least two (an OLS line needs two points).
            prompt_mode: "exact" bootstraps whole real (prompt_len, group) rows. "fit" samples
                fresh prompt lengths from a fitted continuous family, correlated to each
                group's own log-length center via a fitted regression, so sampled prompts can
                extrapolate beyond the range `groups` happened to cover.
            group_mode: "exact" reuses a real group's own residual shape (its own, if the
                prompt axis picked it as an anchor; otherwise a uniformly random real group,
                independent of the sampled prompt). "fit" draws from a pooled residual
                distribution fit across every real group's non-capped responses, plus a
                Bernoulli point mass at the cap.
            max_output_tokens: The real trace's own generation cap, read from its `_meta`
                header's `max_output_tokens` (NOT derived from the data). Used both to
                separate capped responses from the residual fit, and as a safety clip on
                every sampled output length.

        Returns:
            WorkloadFit: ready for `.sample(n_groups, seed)`.

        Raises:
            ValueError: `groups` is empty or ragged, `max_output_tokens` is not positive,
                `prompt_mode`/`group_mode` is not "exact" or "fit", `prompt_mode="fit"` was
                given fewer than two groups, or `group_mode="fit"` left no non-capped response.
        """
        if prompt_mode not in ("exact", "fit"):
            raise ValueError(f"Unknown prompt_mode {prompt_mode!r}, expected 'exact' or 'fit'.")
        if group_mode not in ("exact", "fit"):
            raise ValueError(f"Unknown group_mode {group_mode!r}, expected 'exact' or 'fit'.")
        if max_output_tokens < 1:
            raise ValueError(f"max_output_tokens must be positive, got {max_output_tokens!r}.")
        group_size = _validate_groups(groups)

        prompt_family: ContinuousFit | None = None
        regression_a = regression_b = regression_sigma = None
        if prompt_mode == "fit":
            if len(groups) < 2:
                raise ValueError(
                    "prompt_mode='fit' needs at least 2 real groups to fit a prompt length "
                    f"distribution and a prompt-to-center regression, got {len(groups)}."
                )
            prompt_lengths = np.asarray([g.prompt_len for g in groups], dtype=np.float64)
            prompt_family = fit_continuous_family(prompt_lengths)
            log_prompt = np.log(prompt_lengths)
            centers = np.asarray([_group_center(g.output_lens) for g in groups], dtype=np.float64)
            slope, intercept = np.polyfit(log_prompt, centers, deg=1)
            predicted = intercept + slope * log_prompt
            regression_a = float(intercept)
            regression_b = float(slope)
            regression_sigma = float(np.sqrt(np.mean((centers - predicted) ** 2)))

        p_cap: float | None = None
        residual_family: ContinuousFit | None = None
        if group_mode == "fit":
            all_lengths = [length for g in groups for length in g.output_lens]
            p_cap = capped_fraction(all_lengths, max_output_tokens)
            pooled_residuals = [
                math.log(length) - _group_center(g.output_lens)
                for g in groups
                for length in g.output_lens
                if length < max_output_tokens
            ]
            if not pooled_residuals:
                raise ValueError(
                    "group_mode='fit' needs at least one non-capped response to fit the "
                    f"residual distribution, but every response met max_output_tokens={max_output_tokens}."
                )
            residual_family = fit_continuous_family(np.asarray(pooled_residuals, dtype=np.float64))

        return cls(
            prompt_mode=prompt_mode,
            group_mode=group_mode,
            group_size=group_size,
            max_output_tokens=max_output_tokens,
            real_groups=tuple(groups),
            prompt_family=prompt_family,
            regression_a=regression_a,
            regression_b=regression_b,
            regression_sigma=regression_sigma,
            p_cap=p_cap,
            residual_family=residual_family,
        )

    def sample(self, n_groups: int, seed: int) -> list[RequestGroup]:
        """
        Sample a synthetic trace of `n_groups` groups.

        Args:
            n_groups: Number of synthetic groups to produce. At least 1.
            seed: RNG seed. The same seed always reproduces the same output.

        Returns:
            list[RequestGroup]: Synthetic groups, `group_id` 0..n_groups-1 in sampled order,
            each holding `self.group_size` responses.
        """
        if n_groups < 1:
            raise ValueError(f"n_groups must be at least 1, got {n_groups!r}.")
        rng = np.random.default_rng(seed)
        if self.prompt_mode == "exact" and self.group_mode == "exact":
            return self._sample_exact_exact(n_groups, rng)
        if self.prompt_mode == "exact" and self.group_mode == "fit":
            return self._sample_exact_fit(n_groups, rng)
        if self.prompt_mode == "fit" and self.group_mode == "exact":
            return self._sample_fit_exact(n_groups, rng)
        return self._sample_fit_fit(n_groups, rng)

    def _sample_exact_exact(self, n_groups: int, rng: np.random.Generator) -> list[RequestGroup]:
        """Combo 1: bootstrap whole real (prompt_len, output_lens) rows, unmodified.

        A literal passthrough rather than a round trip through center+residual
        reconstruction (numerically equivalent in exact arithmetic, since residuals are
        defined as log(v) - mean(log(*))), so "exact" is bit-exact, not merely float-close.
        """
        indices = rng.integers(0, len(self.real_groups), size=n_groups)
        return [
            RequestGroup(
                group_id=i,
                prompt_len=self.real_groups[idx].prompt_len,
                output_lens=self.real_groups[idx].output_lens,
            )
            for i, idx in enumerate(indices)
        ]

    def _sample_exact_fit(self, n_groups: int, rng: np.random.Generator) -> list[RequestGroup]:
        """Combo 2: bootstrap the prompt and its own real center; fit the shape around it."""
        indices = rng.integers(0, len(self.real_groups), size=n_groups)
        groups = []
        for i, idx in enumerate(indices):
            anchor = self.real_groups[idx]
            center = _group_center(anchor.output_lens)
            groups.append(
                RequestGroup(group_id=i, prompt_len=anchor.prompt_len, output_lens=self._sample_group_fit(center, rng))
            )
        return groups

    def _sample_fit_exact(self, n_groups: int, rng: np.random.Generator) -> list[RequestGroup]:
        """Combo 3: fit the prompt and its center; borrow a random real group's shape."""
        prompt_lengths = sample_continuous_family(self.prompt_family, n_groups, rng)
        donor_indices = rng.integers(0, len(self.real_groups), size=n_groups)
        groups = []
        for i in range(n_groups):
            prompt_len = round_length(prompt_lengths[i])
            center = self._sample_center(prompt_len, rng)
            donor = self.real_groups[donor_indices[i]]
            donor_center = _group_center(donor.output_lens)
            output_lens = tuple(
                round_length(math.exp(center + (math.log(v) - donor_center)), cap=self.max_output_tokens)
                for v in donor.output_lens
            )
            groups.append(RequestGroup(group_id=i, prompt_len=prompt_len, output_lens=output_lens))
        return groups

    def _sample_fit_fit(self, n_groups: int, rng: np.random.Generator) -> list[RequestGroup]:
        """Combo 4: fit the prompt, its center, and the group-internal shape."""
        prompt_lengths = sample_continuous_family(self.prompt_family, n_groups, rng)
        groups = []
        for i in range(n_groups):
            prompt_len = round_length(prompt_lengths[i])
            center = self._sample_center(prompt_len, rng)
            groups.append(
                RequestGroup(group_id=i, prompt_len=prompt_len, output_lens=self._sample_group_fit(center, rng))
            )
        return groups

    def _sample_center(self, prompt_len: int, rng: np.random.Generator) -> float:
        """Regression-predicted center plus injected residual noise (combos 3, 4)."""
        noise = float(rng.normal(0.0, self.regression_sigma))
        return self.regression_a + self.regression_b * math.log(prompt_len) + noise

    def _sample_group_fit(self, center: float, rng: np.random.Generator) -> tuple[int, ...]:
        """Bernoulli(p_cap) point mass plus the fitted residual family, per slot (combos 2, 4)."""
        hits = rng.random(self.group_size) < self.p_cap
        residuals = sample_continuous_family(self.residual_family, self.group_size, rng)
        return tuple(
            self.max_output_tokens if hit else round_length(math.exp(center + r), cap=self.max_output_tokens)
            for hit, r in zip(hits, residuals)
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-compatible containers (mirrors `CostArtifact.to_dict`)."""
        return {
            "kind": _KIND,
            "artifact_version": _ARTIFACT_VERSION,
            "prompt_mode": self.prompt_mode,
            "group_mode": self.group_mode,
            "group_size": self.group_size,
            "max_output_tokens": self.max_output_tokens,
            "real_groups": [group_to_dict(g) for g in self.real_groups],
            "prompt_family": self.prompt_family.to_dict() if self.prompt_family is not None else None,
            "regression_a": self.regression_a,
            "regression_b": self.regression_b,
            "regression_sigma": self.regression_sigma,
            "p_cap": self.p_cap,
            "residual_family": self.residual_family.to_dict() if self.residual_family is not None else None,
        }

    def save(self, path: str | Path) -> Path:
        """Atomically save as formatted JSON (mirrors `CostArtifact.save`)."""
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
    def from_dict(cls, value: dict[str, Any]) -> "WorkloadFit":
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
        residual_family = value.get("residual_family")
        return cls(
            prompt_mode=value["prompt_mode"],
            group_mode=value["group_mode"],
            group_size=int(value["group_size"]),
            max_output_tokens=int(value["max_output_tokens"]),
            real_groups=tuple(group_from_dict(g) for g in value["real_groups"]),
            prompt_family=ContinuousFit.from_dict(prompt_family) if prompt_family is not None else None,
            regression_a=value.get("regression_a"),
            regression_b=value.get("regression_b"),
            regression_sigma=value.get("regression_sigma"),
            p_cap=value.get("p_cap"),
            residual_family=ContinuousFit.from_dict(residual_family) if residual_family is not None else None,
        )

    @classmethod
    def load(cls, path: str | Path) -> "WorkloadFit":
        """Load and validate a `WorkloadFit` artifact (mirrors `CostArtifact.load`)."""
        with Path(path).open(encoding="utf-8") as handle:
            value = json.load(handle)
        return cls.from_dict(value)
