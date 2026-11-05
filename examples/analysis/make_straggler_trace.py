"""A stress trace with dispersion *between* groups, not inside them.

The real DAPO trace is dispersed inside a group: nearly every group holds one
near-cap response, so every group is slow and all groups are slow together.
`weight_fifo`'s eviction needs the opposite shape -- most cohorts finishing
quickly while a few groups outlive the staleness window -- so it needs a trace
built for it. This is a constructed workload, not a measured one.
"""
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from srl.workload.trace import RequestGroup, write_group_trace

N_GROUPS, GROUP_SIZE, CAP = 512, 8, 38912
STRAGGLER_EVERY = int(os.environ.get("STRAGGLER_EVERY", 4))
"""One group in this many carries a straggler. 4 puts several in every
training cohort, 16 puts exactly one in each at BATCH_SIZE=16."""
FAST_LEN = (300, 700)        # the rest finish in well under one training step


def main():
    rng = random.Random(20261102)
    groups = []
    for gid in range(N_GROUPS):
        lens = [rng.randint(*FAST_LEN) for _ in range(GROUP_SIZE)]
        if gid % STRAGGLER_EVERY == 0:
            lens[rng.randrange(GROUP_SIZE)] = CAP
        groups.append(RequestGroup(group_id=gid, prompt_len=rng.randint(90, 220),
                                   output_lens=tuple(lens)))
    out = write_group_trace(
        groups, sys.argv[1],
        metadata={"max_output_tokens": CAP, "kind": "joint_group_trace",
                  "provenance": "constructed-straggler-stress",
                  "note": "one group in four holds a single capped response; "
                          "the other responses are short. Not measured data.",
                  "n": GROUP_SIZE, "tp": 1, "seed": 20261102})
    print(out)


if __name__ == "__main__":
    main()
