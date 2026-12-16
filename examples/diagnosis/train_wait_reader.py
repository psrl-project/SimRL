"""Example reader: what each training step was waiting on, and where those groups were scheduled.

For every training step that sat idle, this lists the groups of the batch it consumed that were still
generating when the idle window opened. For each one it gives when the group was admitted, which
instances ran it, and when it finally finished. The group with the latest finish is
the one that ended the wait.

It reads only the `request` and `train` streams, so it works on a run that wrote no `instance_detail`
and under any staleness policy.

To use it, copy this file into `workflow/analysis/experiments/readers/`. Nothing else needs to change.
"""

from __future__ import annotations

from typing import Any

from srl.diagnosis.readers import Reader, ReaderContext, register_reader

_EPS = 1e-6
_TOP = 5


@register_reader("train_wait")
class TrainWait(Reader):
    """Per idle training step, the groups it was still waiting on when it went idle."""

    keys = ("train_wait",)
    requires = ("request", "train")

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        consumed: dict[int, dict[int, dict[str, Any]]] = {}
        for rec in ctx.store.iter("request"):
            if rec["event"] != "consume":
                continue
            group = consumed.setdefault(rec["consume_version"], {}).setdefault(
                rec["group_id"],
                {"admit": rec["admit_time"], "done": 0.0, "instances": set()},
            )
            group["done"] = max(group["done"], rec["complete_time"])
            group["instances"].add(rec["instance_id"])

        steps = []
        previous_end = 0.0
        for train in sorted(ctx.store.iter("train"), key=lambda rec: rec["version"]):
            opened, closed = previous_end, train["start"]
            previous_end = train["end"]
            if closed - opened <= _EPS:
                continue
            # A train record's version is the policy it produces, so its batch is tagged one below.
            batch = consumed.get(train["version"] - 1, {})
            open_groups = sorted(
                (
                    {
                        "group_id": gid,
                        "admitted_at": info["admit"],
                        "finished_at": info["done"],
                        "instances": sorted(info["instances"]),
                        "kept_the_step_waiting_s": min(info["done"], closed) - opened,
                    }
                    for gid, info in batch.items()
                    if info["done"] > opened + _EPS
                ),
                key=lambda row: -row["finished_at"],
            )
            steps.append(
                {
                    "version": train["version"],
                    "idle_s": closed - opened,
                    "groups_in_batch": len(batch),
                    "groups_still_open_when_idle_began": len(open_groups),
                    "latest": open_groups[:_TOP],
                }
            )
        return {"train_wait": steps}
