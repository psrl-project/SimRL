"""Example reader: how much earlier a step could have started if its slowest request ran alone.

For every idle training step this takes the request that ended the wait and prices it as if nothing
else shared its instance, from its own admission. That gives its speed-of-light finish. The step could
not start before its next slowest request finished either, so the earliest start with the slow request
sped up is the later of the two.

The prices come from the cost model the engine used, so this needs the full reconstruction of the run,
which needs `instance_detail` to have been written. A run without it skips this reader with that reason.

To use it, copy this file into `workflow/analysis/experiments/readers/`. Nothing else needs to change.
"""

from __future__ import annotations

from typing import Any

from srl.diagnosis import solo_lifetime
from srl.diagnosis.critical_path import group_by_group_id
from srl.diagnosis.readers import Reader, ReaderContext, register_reader

_EPS = 1e-6


@register_reader("solo_finish")
class SoloFinish(Reader):
    """Per idle training step, the binding request's observed finish against its speed-of-light finish."""

    keys = ("solo_finish",)
    requires = ("request", "train", "instance_detail")

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        by_group = group_by_group_id(ctx.timelines)
        rows = []
        for step in ctx.steps_:
            if step.binding_rid is None or step.idle <= _EPS:
                continue
            slowest = ctx.timelines[step.binding_rid]
            alone = slowest.admit_time + solo_lifetime(slowest, ctx.pricer, ctx.tp_by_instance, False)
            others = [
                line.complete_time
                for gid in step.group_ids
                for line in by_group.get(gid, ())
                if line.rid != step.binding_rid
            ]
            earliest = max([alone, *others])
            rows.append(
                {
                    "version": step.version,
                    "binding_rid": step.binding_rid,
                    "admitted_at": slowest.admit_time,
                    "finished_at": slowest.complete_time,
                    "finished_alone_at": alone,
                    "lost_to_sharing_s": slowest.complete_time - alone,
                    "step_started_at": step.start,
                    "could_have_started_at": min(step.start, earliest),
                    "recoverable_s": max(0.0, step.start - earliest),
                    "idle_s": step.idle,
                }
            )
        return {"solo_finish": rows}
