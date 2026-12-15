"""Check that private launches fold without losing clocks or intermediate consumers."""

from copy import deepcopy

import pytest

from srl.cost.graph.cost_table import OperatorCostTable
from srl.cost.graph.semantic.bind import Binding
from srl.cost.rollout.program.coverage import MissingGraph, NeedCalibration
from srl.cost.rollout.program.guards import DispatchGuards
from srl.cost.rollout.program.layout import RankLayout, StepLayout
from srl.cost.rollout.program.lower.topology import ScheduleTemplates


def _projection(clear=True):
    labels = {
        "clear": [0, "FULL", "logits", "runner/aten::mm", [["gpu_memset", "Memset", None]], None, [0, 0]],
        "gemm": [0, "FULL", "logits", "runner/aten::mm", [["kernel", "gemm", [32]]], None, [0, int(clear)]],
    }
    if clear:
        graph = dict(
            nodes=[[[], [["clear", [1]]]], [[0], [["gemm", [1]]]]],
            ends=[[1]],
            launch_kinds=[[4, 2]],
            release_slots=[[[0, 0]], [[1, 1]]],
        )
    else:
        graph = dict(nodes=[[[], [["gemm", [2]]]]], ends=[[0]], launch_kinds=[[2]], release_slots=[[[0, 0]]])
    return graph, labels


def test_private_workspace_clear_preserves_all_release_times():
    cache = ScheduleTemplates()
    graph, labels = _projection()
    plan = cache.resolve(graph, labels)
    assert plan.order is cache.resolve(*_projection(clear=False)).order
    assert plan.groups == ((0, 1),)
    values = {("clear", (1,)): 2, ("gemm", (1,)): 9}
    for stamps in ([1, 1], [3, 25]):
        (price,) = plan.times(graph, values, [stamps])
        for ready in (0, 5, 24, 100):
            assert price.finish(ready) == max(max(ready, stamps[0]) + 2, stamps[1]) + 9
    with pytest.raises(KeyError):
        plan.run(graph, {("gemm", (1,)): 9}, [[1, 1]])


@pytest.mark.parametrize("change", ["stream", "exit", "ordinal", "owner", "other_user", "shared_release", "issue"])
def test_public_events_and_different_resources_cannot_fold(change):
    graph, labels = _projection()
    if change == "stream":
        labels["gemm"][6][0] = 1
    elif change == "exit":
        graph["ends"][0].append(0)
    elif change == "ordinal":
        labels["gemm"][6][1] = 2
    elif change == "owner":
        labels["clear"][3] = "runner/some_operation"
    elif change == "other_user":
        graph["nodes"].append(deepcopy(graph["nodes"][1]))
        graph["ends"][0].append(2)
        graph["release_slots"].append([[1, 1]])
    elif change == "shared_release":
        labels["peer"] = deepcopy(labels["gemm"])
        labels["peer"][6] = [1, 0]
        graph["nodes"].append([[], [["peer", [2]]]])
        graph["ends"][0].append(2)
        graph["release_slots"].append([[0, 0]])
    else:
        graph["launch_kinds"][0][0] = 1
    plan = ScheduleTemplates().resolve(graph, labels)
    assert all(len(group) == 1 for group in plan.groups)


def test_streamed_and_prepared_quotes_preserve_every_collective_participant():
    graph, labels = _projection()
    labels["peer"] = deepcopy(labels["gemm"])
    labels["peer"][0] = 1
    labels["peer"][6] = [0, 0]
    graph["nodes"].append([[1], [["gemm", [2]], ["peer", [1]]]])
    graph["ends"] = [[2], [2]]
    graph["launch_kinds"] = [[4, 2, 1], [1]]
    graph["release_slots"].append([[2, 2], [0, 0]])
    plan = ScheduleTemplates().resolve(graph, labels)
    values = {("clear", (1,)): 2, ("gemm", (1,)): 9, ("gemm", (2,)): 7, ("peer", (1,)): 3}
    offsets = [[3, 25, 29], [40]]
    prices = tuple(plan.times(graph, values, offsets))
    assert plan.groups == ((0, 1), (2,))
    table = OperatorCostTable([0, 1], 1, unit="us", topology=plan.identity)
    row = table.add(0, [[v.service for v in prices]], earliest=[[v.earliest for v in prices]])
    assert plan.run(graph, values, offsets) == row.finish_ms(plan.order) == [0.043, 0.043]
    with pytest.raises(ValueError):
        plan.order.finish_times([(2, 3)])
    del values["gemm", (2,)]
    with pytest.raises(KeyError):
        plan.run(graph, values, offsets)


def test_split_reduction_has_to_be_part_of_the_same_replay():
    graph, labels = _projection()
    for index, label in enumerate(labels.values()):
        label[2:5] = ["compute", "fx/0/part", [["kernel", ("splitK_gemm", "splitKreduce")[index], [32]]]]
    graph["launch_kinds"] = [[1, 1]]
    cache = ScheduleTemplates()
    assert len(cache.resolve(graph, labels).groups) == 2
    graph["release_slots"][1][0] = [0, 0]
    assert len(cache.resolve(graph, labels).groups) == 1
    labels["clear"][4][0][1] = "some_gemm"
    assert len(cache.resolve(graph, labels).groups) == 2


def test_symbols_cannot_round_a_shard_or_execute_a_callback():
    dims = Binding(dict(rows=30, tp=2, block=8))
    assert dims.resolve(("shard(rows,tp)", "exact_div(rows,5)", "ceil_div(rows,block)", "align(rows,block)")) == (
        15,
        6,
        4,
        32,
    )
    assert dims.expression("gather(shard(rows, tp), tp)") == 30
    for bad in ("shard(rows,block)", "align(rows,0)", "ceil_div(rows, 0)", "f(rows,tp)", "a.f(rows,1)"):
        with pytest.raises(ValueError):
            dims.expression(bad)


def test_dispatch_guards_enumerate_worker_decisions_without_tensor_data():
    policy = {"3": [["FULL", 4, 4, 1], ["PIECEWISE", 4, None, None]], "5": [["FULL", 8, 8, 1]]}
    guards = DispatchGuards([policy, policy], 2)
    assert guards.decode_buckets() == {3: ("FULL", 4), 5: ("FULL", 8)}
    decode = RankLayout("FULL", 4, ((20, 10, 1),) * 3)
    mixed = RankLayout("PIECEWISE", 4, ((20, 10, 1), (0, 2, 2)))
    for row in (decode, mixed):
        guards.check(StepLayout((row, row)))
    invalid = RankLayout("FULL", 4, mixed.rows)
    with pytest.raises(NeedCalibration):
        guards.check(StepLayout((invalid, invalid)))
    with pytest.raises(MissingGraph):
        DispatchGuards([policy, {}], 2).decode_buckets()
    observed = DispatchGuards(None, 2)
    observed.register(StepLayout((decode, decode)))
    assert observed.decode_buckets() == {3: ("FULL", 4)}
    with pytest.raises(MissingGraph):
        observed.resolve(mixed)


def test_joint_table_retains_missing_columns_and_rank_pairing():
    table = OperatorCostTable(["left", "right"], 2, unit="s")
    table.add(8, [[1, 3], [3, 1]])
    table.add(16, [[1, 2], [3, None]])
    assert table[16].missing == (1,)
    assert list(table.lookup(8).max(axis=1)) == [3, 3]
    with pytest.raises(ValueError, match="Unpriced"):
        table.lookup(16)
    with pytest.raises(ValueError, match="Duplicate"):
        table.add(8, [[3, 4], [3, 4]])
    with pytest.raises(ValueError, match="completion"):
        table.add(24, [[1, 2], [3, 4]], earliest=[[0, 1], [0, 1]])


def test_release_panel_needs_the_matching_contract_even_at_the_same_node_count():
    graph, labels = _projection(False)
    cache = ScheduleTemplates()
    order = cache.resolve(graph, labels).order
    labels["gemm"][6][0] = 1
    other = cache.resolve(graph, labels).order
    table = OperatorCostTable(["projection"], 1, unit="us", topology=order.identity)
    row = table.add(8, [[15]], earliest=[[40]])
    assert row.finish_ms(order) == [0.04]
    with pytest.raises(ValueError, match="different"):
        row.finish_ms(other)
