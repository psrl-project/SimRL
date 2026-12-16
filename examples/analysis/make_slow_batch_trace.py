"""A trace whose *whole batches* are slow, all of them on the warmup stamp.

`wait` stops sampling while any unfinished prompt has reached the threshold, but
it never re-examines a prompt that has already finished. So the one shape that
beats it is several batches that finish while training is stalled: the stall
holds the *first* of them at the ceiling, and the rest, already complete, drain
one batch per version behind it.

The warmup burst is what puts several batches on a single version, and the batch
right after the head is what lets training advance while they are still
generating. The rest of the trace is fast, so nothing else contributes.

This is a constructed workload, not a measured one. The real DAPO trace
disperses lengths *inside* a group -- nearly every group holds one near-cap
response -- which is why it never produces this shape.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from srl.workload.trace import RequestGroup, write_group_trace

N_GROUPS, GROUP_SIZE, CAP = 512, 8, 38912
BATCH_GROUPS = 16
"""Prompt groups per training batch in the sweep's regime. The head and the slow
block are sized in batches because the mechanism is about batches sharing a
version, not about individual groups."""
SLOW_BATCHES = 2
"""Two, and no more: the batch right after the block has to be fast, or training
cannot advance past the stall and the slow work drains before it can age."""
SLOW_LEN = (25_000, 31_000)
FAST_LEN = (300, 700)


def main():
    rng = random.Random(20261102)
    slow = range(BATCH_GROUPS, BATCH_GROUPS * (1 + SLOW_BATCHES))
    groups = []
    for gid in range(N_GROUPS):
        low, high = SLOW_LEN if gid in slow else FAST_LEN
        lenses = [rng.randint(low, high) for _ in range(GROUP_SIZE)]
        groups.append(
            RequestGroup(
                group_id=gid,
                prompt_len=rng.randint(90, 220),
                output_lens=tuple(lenses),
            )
        )
    out = write_group_trace(
        groups,
        sys.argv[1],
        metadata={
            "max_output_tokens": CAP,
            "kind": "joint_group_trace",
            "provenance": "constructed-slow-batch",
            "note": "one fast batch then whole slow batches, so several finish "
            "while training is stalled on the first. Not measured data.",
            "n": GROUP_SIZE,
            "tp": 1,
            "seed": 20261102,
        },
    )
    print(out)


if __name__ == "__main__":
    main()
