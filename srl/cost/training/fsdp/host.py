"""
Host-side calibration for the composed FSDP model: the terms that are not GPU work.

Two costs in a training step are properties of the machine rather than of the GPU: the GDN
path's dispatch idle and the offloaded optimizer's CPU step. The kernel and collective tables
transfer between nodes (verified on two H20 hosts: the same GDN layer and NCCL probe agree),
but these two do not: the same 4x4096 cell measures 26.9 s on one host and 48.3 s on another
while its collective occupancy and kernel time are unchanged.

A calibration file therefore records one host's measured coefficients and the evidence that
produced them. `name: composed` reads it through `training_cost.host_calibration_path`; the
in-code constants remain the defaults for the host they were measured on. A missing or two-host
file is refused rather than blended, because the difference is a factor, not noise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ops import HOST_STALL_BY_GDN_IMPL, HostStall


@dataclass(frozen=True)
class HostCalibration:
    """One host's measured host-side coefficients.

    Args:
        host (str): The host the numbers describe, recorded so a file cannot migrate silently.
        gdn_stall (dict[str, HostStall]): Dispatch idle per GDN implementation.
        offload_s_per_parameter (float): Host seconds per sharded parameter for the
            `CPUOffloadPolicy` optimizer step.
        evidence (str): What the numbers came from, e.g. the campaign directory.
    """

    host: str
    gdn_stall: dict[str, HostStall]
    offload_s_per_parameter: float
    evidence: str = ""

    def __post_init__(self) -> None:
        if not self.host:
            raise ValueError("A host calibration must name its host.")
        unknown = sorted(set(self.gdn_stall) - set(HOST_STALL_BY_GDN_IMPL))
        if unknown:
            raise ValueError(
                f"Host calibration holds unknown GDN implementations {unknown}; known: "
                f"{sorted(HOST_STALL_BY_GDN_IMPL)}."
            )
        if self.offload_s_per_parameter < 0.0:
            raise ValueError("offload_s_per_parameter must be non-negative.")

    def stall_for(self, gdn_impl: str) -> HostStall:
        """Return this host's GDN stall for one implementation.

        Raises:
            ValueError: If the file does not hold that implementation. Falling back to the
                in-code map would silently price this host with another host's measurement,
                which is the factor-level difference the file exists to avoid.
        """
        try:
            return self.gdn_stall[gdn_impl]
        except KeyError as error:
            raise ValueError(
                f"Host calibration for {self.host!r} holds no {gdn_impl!r} GDN stall "
                f"(measured: {sorted(self.gdn_stall)}). Measure it on this host or select "
                "a GDN implementation the file covers."
            ) from error

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> HostCalibration:
        """Parse one calibration document, requiring every coefficient it prices."""
        if "offload_s_per_parameter" not in value:
            raise ValueError(
                "A host calibration must state offload_s_per_parameter; defaulting it to "
                "the in-code constant would blend two hosts' measurements."
            )
        stall = {
            str(impl): HostStall(
                per_pass_s=float(coefficients.get("per_pass_s", 0.0)),
                per_chunk_pass_s=float(coefficients.get("per_chunk_pass_s", 0.0)),
            )
            for impl, coefficients in dict(value.get("gdn_stall", {})).items()
        }
        return cls(
            host=str(value["host"]),
            gdn_stall=stall,
            offload_s_per_parameter=float(value["offload_s_per_parameter"]),
            evidence=str(value.get("evidence", "")),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> HostCalibration:
        """Read one calibration file."""
        resolved = Path(path)
        if not resolved.is_file():
            raise ValueError(f"Host calibration file {path!r} does not exist.")
        return cls.from_dict(json.loads(resolved.read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        """Return the document `from_dict` parses."""
        return {
            "host": self.host,
            "gdn_stall": {
                impl: {
                    "per_pass_s": stall.per_pass_s,
                    "per_chunk_pass_s": stall.per_chunk_pass_s,
                }
                for impl, stall in sorted(self.gdn_stall.items())
            },
            "offload_s_per_parameter": self.offload_s_per_parameter,
            "evidence": self.evidence,
        }
