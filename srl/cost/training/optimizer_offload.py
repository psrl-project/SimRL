"""Lower a measured optimizer placement into device, copy and CPU operations."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from statistics import median

from srl.cost.graph.node import KernelNode, Phase, Stream


def placement_digest(placement):
    return hashlib.sha256(json.dumps(placement, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class OptimizerPlacementCost:
    """Independent operation prices for one rank's physical optimizer shards."""

    placement: list
    prices: dict[str, float]

    @classmethod
    def calibrate(cls, placement, observations):
        if not observations:
            raise ValueError("Offload calibration needs completed optimizer steps.")
        keys = set(observations[0])
        if not keys or any(set(row) != keys for row in observations):
            raise ValueError("Optimizer calibration operations changed between steps.")
        prices = {k: median(row[k] for row in observations) for k in keys}
        return cls(placement, prices)

    def __post_init__(self):
        keys = set()
        for i, group in enumerate(self.placement):
            for b, bucket in enumerate(group["buckets"]):
                if not bucket or any(p[0] <= 0 for p in bucket):
                    raise ValueError("A CPU optimizer bucket needs actual tensor shards.")
                keys.update(f"{i}/{kind}/{b}" for kind in ("d2h", "cpu", "h2d"))
            if group["gpu_params"]:
                keys.add(f"{i}/gpu/0")
        if not keys or set(self.prices) != keys or any(not math.isfinite(t) or t <= 0 for t in self.prices.values()):
            raise ValueError("Offload prices must cover each operation with a positive duration.")

    def lower(self, rank, after):
        """Link each copy and partial update to its producer and first consumer."""
        nodes = []
        ready = tuple(after)
        for i, group in enumerate(self.placement):
            compute = Stream("compute", rank)
            upload = Stream("h2d", rank) if group["overlap"] else compute
            download = Stream("d2h", rank) if group["overlap"] else compute

            def issue(kind, index, stream, deps):
                key = f"{i}/{kind}/{index}"
                name = f"rank/{rank}/optimizer/{key}"
                nodes.append(KernelNode(name=name, stream=stream, phase=Phase.OPTIMIZER,
                                        family=f"optimizer_{kind}", duration_s=self.prices[key],
                                        depends_on=tuple(dict.fromkeys(deps))))
                return name

            downloads = [issue("d2h", b, download, ready) for b in range(len(group["buckets"]))]
            gpu = [issue("gpu", 0, compute, ready)] if group["gpu_params"] else []
            returned = []
            for b, d2h in enumerate(downloads):
                update = issue("cpu", b, Stream("host", rank), (d2h,))
                returned.append(issue("h2d", b, upload, (update, *gpu)))
            ready = tuple([*gpu, *returned])
        nodes.append(KernelNode(name=f"rank/{rank}/optimizer/weights_ready", stream=Stream("compute", rank),
                                phase=Phase.OPTIMIZER, family="weights_ready", duration_s=0, depends_on=ready))
        return nodes
