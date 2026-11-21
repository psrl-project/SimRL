"""Example probe: how much finished work is waiting to be used each time the policy updates.

The built-in `buffer` stream only exists under the PSRL policy. This probe counts the same kind of
backlog for any policy, at the moments that matter: just after a batch is consumed and just after the
new weights are published. It writes `probe/ready_backlog`.

To use it, copy this file into `workflow/analysis/experiments/probes/` and name it when re-running a row with
`rerun.run(row, root, trace_dir, probes=["ready_backlog"])`. Nothing else needs to change.
"""

from __future__ import annotations

from srl.telemetry.probe import Probe, RunSnapshot, register_probe


@register_probe("ready_backlog")
class ReadyBacklog(Probe):
    """Finished-but-unused groups and requests still in flight, sampled at consume and publish."""

    events = ("consume_batch", "publish_weights")

    def sample(self, event: str, snapshot: RunSnapshot, emit) -> None:
        pending = snapshot.pending()
        emit(
            train_version=snapshot.train_version,
            groups_waiting_for_siblings=len(pending),
            requests_waiting_for_siblings=sum(len(group) for group in pending.values()),
            groups_ready=len({req.group_id for req in snapshot.ready()}),
            requests_in_flight=len(snapshot.inflight()),
        )
