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


def _oracle(ledger: GroupLedger) -> tuple:
    """Rebuild every view from the entries with no cache, so a stale snapshot cannot hide."""
    return tuple(ledger.peek(group_id) for group_id in ledger._groups)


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
    assert first == _oracle(ledger), "The cached views differ from the uncached oracle after begin."

    group[0].add_tokens(3, 5)
    group[0].complete_time = 2.0
    ledger.complete(group[0])
    second = ledger.views()
    assert second is not first
    assert second[0].status == "partial"
    assert second[0].start_version == 3
    assert second == _oracle(ledger), "The cached views differ from the uncached oracle after a partial complete."

    group[1].add_tokens(4, 5)
    group[1].complete_time = 3.0
    ledger.complete(group[1])
    third = ledger.views()
    assert third[0].status == "done"
    assert third[0].complete_time == 3.0
    assert third == _oracle(ledger), "The cached views differ from the uncached oracle after the last complete."

    ledger.drop(0)
    assert ledger.views() == ()
    assert ledger.views() == _oracle(ledger), "The cached views differ from the uncached oracle after drop."

    ledger.begin(_group(1, 2, 4), version=4, now=5.0)
    after_begin = ledger.views()
    assert [view.group_id for view in after_begin] == [1]
    assert after_begin[0].admit_version == 4
    assert after_begin == _oracle(ledger), "The cached views differ from the uncached oracle after a second begin."


def test_views_ignore_request_changes_the_ledger_was_not_told_about() -> None:
    """A view carries only ledger-owned state, so a bare `Request` mutation must not change it."""
    ledger = GroupLedger()
    group = _group(0, 2, 3)
    ledger.begin(group, version=3, now=1.0)
    before = ledger.views()

    group[0].add_tokens(7, 5)
    group[0].complete_time = 2.0
    group[1].v_traj = 9

    assert ledger.views() is before, "A request change rebuilt the cached views."
    assert ledger.views() == _oracle(ledger), "The cached views differ from the uncached oracle."
    assert before[0].status == "running"
    assert before[0].start_version == 3
    assert before[0].complete_time is None
