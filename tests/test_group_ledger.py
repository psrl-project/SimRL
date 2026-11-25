"""Group snapshots must reflect every ledger mutation and nothing else."""

from __future__ import annotations

from srl.component.rollout.engine import Request
from srl.policy.ledger import GroupLedger


def _group(group_id: int, size: int, version: int) -> list[Request]:
    return [
        Request(
            rid=group_id * size + index,
            prompt_len=10,
            target_len=10,
            v_traj=version,
            group_id=group_id,
            group_index=index,
        )
        for index in range(size)
    ]


def test_views_reflects_every_mutation() -> None:
    ledger = GroupLedger()
    group = _group(0, 2, 3)
    ledger.begin(group, version=3, now=1.0)

    first = ledger.views()
    assert len(first) == 1
    assert first[0].status == "running"
    assert first[0].members == (0, 1)
    assert first[0].admit_version == 3
    assert ledger.views() is first

    group[0].add_tokens(3, 5)
    group[0].complete_time = 2.0
    ledger.complete(group[0])
    second = ledger.views()
    assert second is not first
    assert second[0].status == "partial"
    assert second[0].start_version == 3

    group[1].add_tokens(4, 5)
    group[1].complete_time = 3.0
    ledger.complete(group[1])
    third = ledger.views()
    assert third[0].status == "done"
    assert third[0].complete_time == 3.0

    ledger.drop(0)
    assert ledger.views() == ()

    ledger.begin(_group(1, 2, 4), version=4, now=5.0)
    after_begin = ledger.views()
    assert [view.group_id for view in after_begin] == [1]
    assert after_begin[0].admit_version == 4
