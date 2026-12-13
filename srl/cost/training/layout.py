"""Training inputs known at collation time, before a model runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class MicrobatchLayout:
    """Unpadded sample lengths, executed attention lengths and allocated token rows."""

    lengths: tuple[int, ...]
    attention_lengths: tuple[int, ...]
    token_rows: int

    def __post_init__(self):
        if not self.lengths or len(self.lengths) != len(self.attention_lengths):
            raise ValueError("Each training sample needs a matching attention segment.")
        if any(n <= 0 or n > p for n, p in zip(self.lengths, self.attention_lengths, strict=True)):
            raise ValueError("An attention segment cannot truncate a sample.")
        if sum(self.attention_lengths) > self.token_rows:
            raise ValueError("The attention segments exceed the allocated token rows.")

    @classmethod
    def from_packed(cls, lengths: Sequence[int], boundaries: Sequence[int], token_rows: int):
        """Read the attention launch boundaries supplied by the collator."""
        if len(boundaries) == 0 or boundaries[0] != 0:
            raise ValueError("Packed attention offsets must start at zero.")
        return cls(tuple(lengths), tuple(b - a for a, b in zip(boundaries, boundaries[1:])), token_rows)


@dataclass(frozen=True)
class RankLayout:
    """Microbatches at one physical model-parallel rank before sequence sharding."""

    rank: int
    tp_rank: int
    pp_rank: int
    packing: str
    microbatches: tuple[MicrobatchLayout, ...]

    def __post_init__(self):
        if min(self.rank, self.tp_rank, self.pp_rank) < 0 or not self.microbatches:
            raise ValueError("A rank layout needs nonnegative coordinates and microbatches.")
        if self.packing not in ("thd", "bshd"):
            raise ValueError(f"Unknown training layout {self.packing!r}.")
        if self.packing == "bshd" and any(
            len(set(m.attention_lengths)) != 1 or sum(m.attention_lengths) != m.token_rows
            for m in self.microbatches
        ):
            raise ValueError("A padded microbatch needs a rectangular physical shape.")

    @classmethod
    def from_dict(cls, record):
        """Read rank coordinates and shapes written at collation time."""
        batches = tuple(
            MicrobatchLayout(tuple(m["lengths"]), tuple(m["attention_lengths"]), m["token_rows"])
            for m in record["microbatches"]
        )
        return cls(record["rank"], record["tp_rank"], record["pp_rank"], record["packing"], batches)
