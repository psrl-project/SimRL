"""PSRL empirical rollout model: additive prefill and decode components.

Earlier versions combined a mixed step as
`prefill_attention + decode_attention + max(prefill_other, decode_other)`,
where `prefill_other` and `decode_other` were each `max(floor, linear)` branches
fit independently. That nested `max` has no basis in how vLLM's
continuous-batching scheduler runs a step, and it let a mismeasured minority
branch (prefill has five to sixty profiled rows against decode's tens of
thousands) override a well-measured one whenever its floor happened to be
larger -- which is exactly the shape an agentic workload's small resumed-turn
prefill takes.

Attempting one single 5-parameter model pooled across all three phases
(replacing `max` with one shared additive formula over every row) was tried
and rejected: prefill rows at a fixed token count span request counts from 1
to 64, and the quadratic prefill-attention feature (`sum_l2`, or
`2 * prefill_work`) scales roughly as `tokens^2 / requests` under balanced
chunk packing, so it varies by three orders of magnitude at constant
`n_tokens` while the *measured* latency barely moves. A single linear
coefficient fit jointly across that range and decode's utterly different
scale is numerically unstable: it blows up to absurd values chasing variance
that the quadratic feature cannot actually explain at this model's scale.
Fitting prefill and decode independently -- each a plain intercept, attention
slope, and token/request slope -- is well-conditioned on both sides (decode's
fitted intercept lands within 2% of the real engine's own measured n=1
inter-token latency) and is the structure kept here.

A mixed step's cost is the **sum** of the two phases' components, not their
max: one forward pass pays for both the prefilling chunk's GEMM/attention
work and the decoding batch's sampler/attention work in the same iteration,
and both reference simulators consulted while diagnosing this
(LLMServingSim, Frontier) price every component additively, never selecting
the larger of two unrelated branches.

```
prefill_component(workload) = prefill_other_b + prefill_other_k * n_tokens
                             + prefill_attn_k  * prefill_attention_feature(workload)
decode_component(workload)  = decode_other_b  + decode_other_k  * request_count
                             + decode_attn_k   * ctxsum

step = prefill_component  [phase in prefill, mixed]
     + decode_component   [phase in decode, mixed]
```

Each component is zero in the phase it does not apply to, so a pure prefill
or pure decode step reduces to exactly its own branch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from srl.cost.artifact import ArtifactEntry, CostArtifact, FitMetrics
from srl.profiler.schema import Parallelism, ProfileRecord, RolloutPayload

from ._fit import (
    RolloutSample,
    artifact_context,
    feature_ranges,
    robust_nonnegative_fit,
    rollout_groups,
    split_by_run,
)
from .base import AggregateCostModel, RolloutWorkload

_PREFILL_NAMES = ("prefill_other_b", "prefill_attn_k", "prefill_other_k")
_DECODE_NAMES = ("decode_other_b", "decode_attn_k", "decode_other_k")


class PSRLFitted(AggregateCostModel):
    """Price a step as the sum of its prefill and decode components."""

    model_type = "psrl"

    def __init__(
        self,
        *,
        prefill_other_b: float,
        prefill_attn_k: float,
        prefill_other_k: float,
        decode_other_b: float,
        decode_attn_k: float,
        decode_other_k: float,
    ):
        coefficients = {
            "prefill_other_b": prefill_other_b,
            "prefill_attn_k": prefill_attn_k,
            "prefill_other_k": prefill_other_k,
            "decode_other_b": decode_other_b,
            "decode_attn_k": decode_attn_k,
            "decode_other_k": decode_other_k,
        }
        if any(value < 0 for value in coefficients.values()):
            raise ValueError("PSRL coefficients must be non-negative.")
        for name, value in coefficients.items():
            setattr(self, name, value)

    def _prefill_component(self, workload: RolloutWorkload) -> float:
        return (
            self.prefill_other_b
            + self.prefill_other_k * workload.n_tokens
            + self.prefill_attn_k * self.prefill_attention_feature(workload)
        )

    def _decode_component(self, workload: RolloutWorkload) -> float:
        return (
            self.decode_other_b
            + self.decode_other_k * workload.request_count
            + self.decode_attn_k * workload.ctxsum
        )

    def predict(self, workload: RolloutWorkload):
        latency = 0.0
        if workload.phase in ("prefill", "mixed"):
            latency += self._prefill_component(workload)
        if workload.phase in ("decode", "mixed"):
            latency += self._decode_component(workload)
        if latency <= 0:
            raise ValueError("A rollout cost model must predict positive latency.")
        return latency

    def saturated(self, n_tokens, t2, ctxsum, n_reqs=0) -> bool:
        """Report `True` unconditionally: this model has no floor-clamped regime.

        The earlier `max(floor, linear)` form had a genuine regime switch,
        worth distinguishing in telemetry. Each component here is a plain
        sum of non-negative terms with no `max`, so every step already
        prices its full predicted cost; there is no separate regime to flag.
        """
        return True

    def decode_coeffs(self, n_d: int, ctxsum):
        alpha = self.decode_other_b + self.decode_other_k * n_d + self.decode_attn_k * ctxsum
        beta = self.decode_attn_k * n_d
        return 0.0, alpha, beta

    @classmethod
    def fit(
        cls,
        records: list[ProfileRecord],
        *,
        validation_fraction: float = 0.2,
    ) -> CostArtifact:
        """Fit the prefill and decode components independently per topology."""
        groups, materialized = rollout_groups(records)
        model, hardware, digest = artifact_context(materialized)
        entries: list[ArtifactEntry] = []
        for parallelism, samples in groups.items():
            phase_samples = {
                phase: [sample for sample in samples if sample.payload.phase == phase]
                for phase in ("prefill", "decode", "mixed")
            }
            if len(phase_samples["prefill"]) < 5 or len(phase_samples["decode"]) < 5:
                raise ValueError(
                    f"PSRL needs at least five prefill and five decode observations for {parallelism!r}."
                )
            prefill_train, prefill_validation = split_by_run(
                phase_samples["prefill"], validation_fraction=validation_fraction
            )
            decode_train, decode_validation = split_by_run(
                phase_samples["decode"], validation_fraction=validation_fraction
            )
            mixed_train, mixed_validation = (
                split_by_run(phase_samples["mixed"], validation_fraction=validation_fraction)
                if phase_samples["mixed"]
                else ([], [])
            )

            prefill_parameters, prefill_outliers, prefill_rank = _fit_prefill(prefill_train)
            decode_parameters, decode_outliers, decode_rank = _fit_decode(decode_train)
            fitted = cls(
                prefill_other_b=prefill_parameters[0],
                prefill_attn_k=prefill_parameters[1],
                prefill_other_k=prefill_parameters[2],
                decode_other_b=decode_parameters[0],
                decode_attn_k=decode_parameters[1],
                decode_other_k=decode_parameters[2],
            )

            train = prefill_train + decode_train + mixed_train
            validation = prefill_validation + decode_validation + mixed_validation
            train_y, train_predicted = _evaluate(fitted, train)
            validation_y, validation_predicted = _evaluate(fitted, validation)
            per_phase_mre = {
                phase: float(FitMetrics.from_predictions(*_evaluate(fitted, rows)).mre_percent)
                for phase, rows in phase_samples.items()
                if rows
            }
            entries.append(
                ArtifactEntry(
                    parallelism=parallelism,
                    selector={},
                    coefficients=dict(
                        zip(_PREFILL_NAMES, (float(v) for v in prefill_parameters))
                    )
                    | dict(zip(_DECODE_NAMES, (float(v) for v in decode_parameters))),
                    train_metrics=FitMetrics.from_predictions(
                        train_y,
                        train_predicted,
                        n_outliers=prefill_outliers + decode_outliers,
                        design_rank=min(prefill_rank, decode_rank),
                    ),
                    validation_metrics=FitMetrics.from_predictions(
                        validation_y,
                        validation_predicted,
                        design_rank=min(prefill_rank, decode_rank),
                    ),
                    feature_ranges=feature_ranges(samples),
                    diagnostics={
                        "fit_method": "phase-separate-additive-nonnegative-soft-l1",
                        "prefill_design_rank": prefill_rank,
                        "decode_design_rank": decode_rank,
                        "mixed_step_rule": "prefill-component-plus-decode-component",
                        "per_phase_mre_percent": per_phase_mre,
                        "per_phase_n_samples": {
                            phase: len(rows) for phase, rows in phase_samples.items() if rows
                        },
                    },
                )
            )
        return CostArtifact(
            kind="rollout",
            model_type=cls.model_type,
            model=model,
            hardware=hardware,
            profile_digest=digest,
            entries=tuple(entries),
        )

    @classmethod
    def from_artifact(
        cls,
        artifact_or_path: CostArtifact | str | Path,
        parallelism: Parallelism,
    ) -> PSRLFitted:
        """Load one exact PSRL topology from an artifact."""
        artifact = (
            artifact_or_path
            if isinstance(artifact_or_path, CostArtifact)
            else CostArtifact.load(artifact_or_path)
        )
        if artifact.kind != "rollout" or artifact.model_type != cls.model_type:
            raise ValueError(f"Artifact does not contain a {cls.model_type!r} rollout model.")
        return cls(**artifact.entry_for(parallelism).coefficients)


def _attention_feature(payload: RolloutPayload) -> float:
    """Return the prefill-attention feature a profiled row implies.

    Mirrors `RolloutCostModel.prefill_attention_feature` without building a
    full `RolloutWorkload`: a row that never separated the prefilling chunk
    from its cached prefix (`prefill_work == 0`, true of every prefix-free
    profile row today) falls back to `sum_l2`, which equals `2 * prefill_work`
    exactly when nothing was cached.
    """
    if payload.prefill_work > 0:
        return 2.0 * payload.prefill_work
    return payload.sum_l2


def _scaled_robust_fit(
    design: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit non-negative coefficients with per-column scaling for conditioning.

    `design`'s columns span many orders of magnitude (a bias column of ones
    against a quadratic attention feature that reaches 1e9). Scaling each
    column by its own max before the nonlinear fit, then dividing the result
    back out, keeps the optimizer numerically well-posed; `roofline.py` uses
    the same device.
    """
    scales = np.maximum(np.max(np.abs(design), axis=0), 1.0)
    scaled = design / scales
    initial = np.maximum(np.linalg.lstsq(scaled, y, rcond=None)[0], 0.0)

    def residual(parameters: np.ndarray) -> np.ndarray:
        return scaled @ parameters - y

    scaled_parameters, inlier_mask = robust_nonnegative_fit(
        residual,
        initial=initial,
        n_samples=len(y),
    )
    return scaled_parameters / scales, inlier_mask


def _fit_prefill(samples: list[RolloutSample]) -> tuple[np.ndarray, int, int]:
    """Fit `(prefill_other_b, prefill_attn_k, prefill_other_k)` from prefill rows alone."""
    y = np.asarray([sample.payload.latency_s for sample in samples], dtype=np.float64)
    feature = np.asarray(
        [_attention_feature(sample.payload) for sample in samples], dtype=np.float64
    )
    tokens = np.asarray([sample.payload.n_tokens for sample in samples], dtype=np.float64)
    design = np.column_stack((np.ones(len(samples)), feature, tokens))
    parameters, inlier_mask = _scaled_robust_fit(design, y)
    return parameters, int(np.sum(~inlier_mask)), int(np.linalg.matrix_rank(design))


def _fit_decode(samples: list[RolloutSample]) -> tuple[np.ndarray, int, int]:
    """Fit `(decode_other_b, decode_attn_k, decode_other_k)` from decode rows alone."""
    y = np.asarray([sample.payload.latency_s for sample in samples], dtype=np.float64)
    ctxsum = np.asarray([sample.payload.ctxsum for sample in samples], dtype=np.float64)
    requests = np.asarray([sample.payload.request_count for sample in samples], dtype=np.float64)
    design = np.column_stack((np.ones(len(samples)), ctxsum, requests))
    parameters, inlier_mask = _scaled_robust_fit(design, y)
    return parameters, int(np.sum(~inlier_mask)), int(np.linalg.matrix_rank(design))


def _evaluate(
    model: PSRLFitted,
    samples: list[RolloutSample],
) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray([sample.payload.latency_s for sample in samples], dtype=np.float64)
    predicted = np.asarray(
        [
            model.predict(
                RolloutWorkload(
                    phase=sample.payload.phase,
                    n_tokens=sample.payload.n_tokens,
                    sum_l2=sample.payload.sum_l2,
                    ctxsum=sample.payload.ctxsum,
                    request_count=sample.payload.request_count,
                    prefill_work=sample.payload.prefill_work,
                )
            )
            for sample in samples
        ],
        dtype=np.float64,
    )
    return actual, predicted
