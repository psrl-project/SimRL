"""
One host's or one framework's measured overhead that the kernel tables do not name.

A step trace shows kernels no inventory item covers: staging copies, gradient
accumulations in fp32, concatenations, and fused regions a compiled graph emits. They are real
per-token work, and they cannot be priced from a kernel table because the population depends on
how the framework stages its buffers. The original design called this a one-time trace
calibration per (model family, framework, dtype), and it is not a fit to end-to-end step times:
the coefficient is total kernel seconds in the unnamed population divided by the tokens the
traced step processed.

A file records one model's number for one framework build, with the evidence that produced it,
so it cannot migrate to another model silently. Absent a file, the caller's in-code behaviour is
unchanged.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FrameworkCalibration:
    """Seconds per million tokens spent in kernels the composition does not name.

    Args:
        framework (str): The framework build the trace describes, e.g. ``"megatron_bridge"``.
        model (str): The checkpoint or model family the trace ran, so a file cannot migrate.
        unmatched_s_per_mtoken (float): Kernel seconds in the unnamed population per million
            tokens of the traced step.
        evidence (str): Where the number came from, e.g. the run directory and step.

    Raises:
        ValueError: If a field is empty or the coefficient is not finite and non-negative.
    """

    framework: str
    model: str
    unmatched_s_per_mtoken: float
    evidence: str = ""

    def __post_init__(self) -> None:
        if not self.framework:
            raise ValueError("A framework calibration must name its framework.")
        if not self.model:
            raise ValueError("A framework calibration must name the model it was traced on.")
        value = self.unmatched_s_per_mtoken
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"unmatched_s_per_mtoken must be finite and non-negative, got {value!r}."
            )

    def unmatched_s(self, tokens: int) -> float:
        """Return the unnamed population's seconds for a step that processes `tokens`."""
        if tokens < 0:
            raise ValueError(f"tokens must be non-negative, got {tokens!r}.")
        return self.unmatched_s_per_mtoken * tokens / 1e6

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> FrameworkCalibration:
        """Parse one calibration document."""
        return cls(
            framework=str(value["framework"]),
            model=str(value["model"]),
            unmatched_s_per_mtoken=float(value["unmatched_s_per_mtoken"]),
            evidence=str(value.get("evidence", "")),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> FrameworkCalibration:
        """Read one calibration file, refusing a missing one rather than blending."""
        resolved = Path(path)
        if not resolved.is_file():
            raise ValueError(f"Framework calibration file {path!r} does not exist.")
        return cls.from_dict(json.loads(resolved.read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        """Return the document `from_dict` parses."""
        return {
            "framework": self.framework,
            "model": self.model,
            "unmatched_s_per_mtoken": self.unmatched_s_per_mtoken,
            "evidence": self.evidence,
        }
