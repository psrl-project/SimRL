"""Checkpoint scopes for the backward pass of a pipeline stage."""

from dataclasses import dataclass, replace

from srl.cost.graph import KernelNode


@dataclass(frozen=True)
class CheckpointPolicy:
    granularity: str
    method: str | None = None
    num_layers: int | None = None
    modules: tuple[str, ...] = ()

    def __post_init__(self):
        if self.granularity == "full":
            if self.method not in ("uniform", "block") or not self.num_layers or self.num_layers < 1 or self.modules:
                raise ValueError("Full checkpointing requires a positive layer count and a partition method.")
        elif self.granularity == "selective":
            if self.modules != ("core_attn",) or self.method is not None or self.num_layers is not None:
                raise ValueError("Selective lowering currently supports the core attention checkpoint.")
        elif self.granularity != "none" or self.modules or self.method is not None or self.num_layers is not None:
            raise ValueError("Invalid checkpoint region configuration.")

    @classmethod
    def from_config(cls, cfg):
        """Use the actual configuration resolved by Megatron."""
        mode = cfg.recompute_granularity or "none"
        return cls(mode, cfg.recompute_method, cfg.recompute_num_layers,
                   tuple(cfg.recompute_modules or ()) if mode == "selective" else ())

    def backward(self, stage_layers: int, replay: list[KernelNode], backward: list[KernelNode]):
        """Interleave replay with the backward computations that consume it."""
        if self.granularity == "none":
            return list(backward)
        logits = [n for n in backward if n.family == "logits"]
        body = [n for n in backward if n.family != "logits"]
        if self.granularity == "full" and self.method == "uniform":
            partitions = [(s, min(s + self.num_layers, stage_layers), True)
                          for s in range(0, stage_layers, self.num_layers)]
        else:
            partitions = [(s, s + 1, self.granularity == "selective" or s < self.num_layers)
                          for s in range(stage_layers)]
        nodes = list(logits)
        for start, end, repeated in reversed(partitions):
            # Only operations executed inside the checkpoint may be replayed.
            selected = [n for n in replay if self.granularity != "selective" or n.family == "attn_fwd"]
            for n in (*selected, *body) if repeated else body:
                name = f"{n.name}/layers/{start}-{end}"
                copies, remainder = divmod(n.multiplier * (end - start), stage_layers)
                if not remainder and copies:
                    kwargs = {"multiplier": copies}
                else:
                    kwargs = {"scale": n.scale * (end - start) / stage_layers}
                nodes.append(replace(n, name=name, origins=(name,), **kwargs))
        return nodes
