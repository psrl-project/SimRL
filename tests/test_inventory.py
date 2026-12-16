"""`Inventory` in isolation: the six transitions and the contract they keep.

Testable without a simulator at all, which is the point of the split. The
container moves need no policy, no router, no telemetry and no clock -- if any
of these tests needed one, the boundary would be in the wrong place.
"""

from __future__ import annotations

import pytest

from srl.component.agent import Trajectory
from srl.component.rollout.engine import ReqStatus, Request
from srl.simulator.inventory import Inventory


def _group(group_id: int, size: int = 2, base_rid: int | None = None) -> list[Request]:
    base = group_id * 100 if base_rid is None else base_rid
    return [
        Request(rid=base + i, group_id=group_id, group_index=i, prompt_len=8, target_len=16, v_traj=0)
        for i in range(size)
    ]


def _staged(inv: Inventory, group: list[Request]) -> list[Request]:
    inv.stage(group, [Trajectory(request=req) for req in group])
    return group


def _admitted(inv: Inventory, group: list[Request]) -> list[Request]:
    _staged(inv, group)
    return inv.admit(group[0].group_id)


def _ready(inv: Inventory, group: list[Request]) -> list[Request]:
    _admitted(inv, group)
    whole = None
    for req in group:
        whole = inv.retire(req) or whole
    assert whole is not None
    inv.release(whole)
    return whole


class TestStageAndAdmit:
    def test_staging_registers_the_group_and_its_trajectories(self):
        inv = Inventory(group_size=2)
        group = _staged(inv, _group(0))
        assert inv.staged == {0: group}
        assert set(inv.trajectories) == {0, 1}
        assert not inv.is_admitted(0), "staging is not admission"
        assert inv.inflight == []

    def test_admitting_moves_the_whole_group_and_returns_it(self):
        inv = Inventory(group_size=2)
        group = _group(0)
        returned = _admitted(inv, group)
        assert returned == group, "the caller prices the whole group, not the triggering member"
        assert inv.staged == {}
        assert inv.inflight == group
        assert inv.is_admitted(0)
        assert inv.n_admitted == 2

    def test_admitted_ids_are_not_pruned_by_a_later_drop(self):
        """A late discard still has to tell whether the group it is dropping had
        been admitted, so this set is a record, not a container."""
        inv = Inventory(group_size=2)
        group = _admitted(inv, _group(0))
        inv.drop(group, {})
        assert inv.is_admitted(0)


class TestRetireAndRelease:
    def test_a_partial_group_waits_rather_than_becoming_ready(self):
        inv = Inventory(group_size=2)
        group = _admitted(inv, _group(0))
        assert inv.retire(group[0]) is None, "a group is the unit of consumption"
        assert inv.pending[0] == [group[0]]
        assert inv.ready == []

    def test_the_last_member_yields_the_whole_group_sorted(self):
        inv = Inventory(group_size=2)
        group = _admitted(inv, _group(0))
        assert inv.retire(group[1]) is None
        whole = inv.retire(group[0])
        assert whole is not None
        assert [r.group_index for r in whole] == [0, 1], "sorted by group_index, not arrival"
        assert inv.pending == {}, "a complete group leaves pending, so it cannot release twice"
        assert inv.inflight == []

    def test_release_fills_both_views(self):
        inv = Inventory(group_size=2)
        group = _ready(inv, _group(0))
        assert inv.ready == group
        assert inv.ready_groups == [group]


class TestConsume:
    def test_consuming_clears_both_views_and_stamps_the_version(self):
        inv = Inventory(group_size=2)
        group = _ready(inv, _group(0))
        ids = inv.consume(group, version=7)
        assert ids == {0}
        assert inv.ready == []
        assert inv.ready_groups == []
        assert inv.consumed == group
        assert inv.n_consumed == 2
        assert all(req.consume_version == 7 for req in group)

    def test_consuming_one_group_leaves_the_others_selectable(self):
        inv = Inventory(group_size=2)
        a = _ready(inv, _group(0))
        b = _ready(inv, _group(1))
        inv.consume(a, version=1)
        assert inv.ready == b
        assert inv.ready_groups == [b]


class TestDrop:
    def test_dropping_from_inflight_reports_what_needs_cancelling(self):
        """The return value is the set whose KV the caller still has to release.
        `Inventory` knows nothing about instances, which is why it reports
        rather than acts."""
        inv = Inventory(group_size=2)
        group = _admitted(inv, _group(0))
        was_inflight = inv.drop(group, {0: "l2_cancel"})
        assert was_inflight == group
        assert inv.inflight == []
        assert inv.dropped == group

    def test_dropping_from_ready_reports_nothing_to_cancel(self):
        inv = Inventory(group_size=2)
        group = _ready(inv, _group(0))
        assert inv.drop(group, {0: "l3_stale"}) == [], "a ready response holds no KV"
        assert inv.ready == []
        assert inv.ready_groups == []

    def test_dropping_marks_status_and_records_a_parallel_reason(self):
        inv = Inventory(group_size=2)
        group = _admitted(inv, _group(0))
        inv.drop(group, {0: "span_cap"})
        assert all(req.status is ReqStatus.DROPPED for req in group)
        assert [reason for _req, reason in inv.dropped_reasons] == ["span_cap", "span_cap"]
        assert [req for req, _ in inv.dropped_reasons] == inv.dropped

    def test_a_missing_reason_falls_back_rather_than_desyncing_the_lists(self):
        inv = Inventory(group_size=2)
        group = _admitted(inv, _group(0))
        inv.drop(group, {})
        assert len(inv.dropped) == len(inv.dropped_reasons)
        assert {reason for _r, reason in inv.dropped_reasons} == {"l2_cancel"}

    def test_dropping_a_staged_group_removes_it_from_staging(self):
        inv = Inventory(group_size=2)
        group = _staged(inv, _group(0))
        inv.drop(group, {})
        assert inv.staged == {}
        assert inv.trajectories == {}


class TestCheck:
    def test_a_clean_inventory_passes_at_every_stage(self):
        inv = Inventory(group_size=2)
        a = _group(0)
        inv.check(parked=set())
        _staged(inv, a)
        inv.check(parked=set())
        inv.admit(0)
        inv.check(parked=set())
        inv.retire(a[0])
        inv.check(parked=set())
        whole = inv.retire(a[1])
        inv.release(whole)
        inv.check(parked=set())
        inv.consume(whole, version=1)
        inv.check(parked=set())

    def test_a_response_in_two_containers_is_caught(self):
        inv = Inventory(group_size=2)
        group = _ready(inv, _group(0))
        inv.dropped.append(group[0])  # the shape of a `drop` that forgot `ready`
        inv.dropped_reasons.append((group[0], "x"))
        with pytest.raises(AssertionError, match="in both `ready` and `dropped`"):
            inv.check(parked=set())

    def test_the_two_ready_views_drifting_apart_is_caught(self):
        inv = Inventory(group_size=2)
        group = _ready(inv, _group(0))
        inv.ready.remove(group[0])  # left in `ready_groups`
        with pytest.raises(AssertionError, match="ready_groups` disagree"):
            inv.check(parked=set())

    def test_a_parked_rid_outside_inflight_is_caught(self):
        inv = Inventory(group_size=2)
        _admitted(inv, _group(0))
        with pytest.raises(AssertionError, match="not in\n?.*`inflight`|is not in `inflight`"):
            inv.check(parked={999})

    def test_a_parked_rid_inside_inflight_is_allowed(self):
        """The one asymmetry: a turn parked for a tool call keeps its inflight
        slot, so the proxy's keys are a subset rather than a seventh container."""
        inv = Inventory(group_size=2)
        group = _admitted(inv, _group(0))
        inv.check(parked={group[0].rid})

    def test_the_parallel_reason_list_desyncing_is_caught(self):
        inv = Inventory(group_size=2)
        group = _admitted(inv, _group(0))
        inv.drop(group, {0: "l2_cancel"})
        # A reason dropped on the floor. Appending to `dropped` instead would
        # trip the two-containers assertion first, which is why this reaches
        # for the reason list directly.
        inv.dropped_reasons.pop()
        with pytest.raises(AssertionError, match="parallel by position"):
            inv.check(parked=set())


class TestNoCollaborators:
    def test_inventory_imports_nothing_from_the_driver(self):
        """The boundary, asserted. `Inventory` taking a simulator would make it
        the driver under another name, which is what the measurement behind
        this split was guarding against."""
        import srl.simulator.inventory as mod

        source = mod.__file__
        with open(source) as handle:
            code = [
                line for line in handle
                if line.startswith(("import ", "from ")) and "__future__" not in line
            ]
        assert code == [
            "from ..component.agent import Trajectory\n",
            "from ..component.rollout.engine import ReqStatus, Request\n",
        ], f"Inventory grew a dependency: {code}"
