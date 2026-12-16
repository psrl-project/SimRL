"""Check that private launches fold without losing clocks or intermediate consumers."""

from copy import deepcopy

import pytest

from srl.cost.graph.cost_table import OperatorCostTable
from srl.cost.graph.semantic.bind import Binding
from srl.cost.rollout.program.coverage import MissingGraph, NeedCalibration
from srl.cost.rollout.program.guards import DispatchGuards
from srl.cost.rollout.program.layout import RankLayout, StepLayout
from srl.cost.rollout.program.lower.topology import ScheduleTemplates
from srl.cost.rollout.program.operator_prices import RolloutOperatorTable


def _run(plan, cells, prices, offsets):
    row = RolloutOperatorTable(plan.order).bind(plan, cells, prices, offsets)
    return row.finish_ms(plan.order)


def _packets(graph):
    return [cells for _, cells in graph["nodes"]]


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
        (price,) = plan.times(_packets(graph), values, [stamps])
        for ready in (0, 5, 24, 100):
            assert price.finish(ready) == max(max(ready, stamps[0]) + 2, stamps[1]) + 9
    with pytest.raises(KeyError):
        _run(plan, _packets(graph), {("gemm", (1,)): 9}, [[1, 1]])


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
    prices = tuple(plan.times(_packets(graph), values, offsets))
    assert plan.groups == ((0, 1), (2,))
    table = OperatorCostTable([0, 1], 1, unit="us", topology=plan.identity)
    row = table.add(0, [[v.service for v in prices]], earliest=[[v.earliest for v in prices]])
    assert _run(plan, _packets(graph), values, offsets) == row.finish_ms(plan.order) == [0.043, 0.043]
    with pytest.raises(ValueError):
        plan.order.finish_times([(2, 3)])
    del values["gemm", (2,)]
    with pytest.raises(KeyError):
        _run(plan, _packets(graph), values, offsets)


def test_split_reduction_has_to_be_part_of_the_same_replay():
    graph, labels = _projection()
    for index, label in enumerate(labels.values()):
        label[2:5] = ["compute", "fx/0/part", [["kernel", ("splitK_gemm", "splitKreduce")[index], [32]]]]
    graph["launch_kinds"] = [[1, 1]]
    cache = ScheduleTemplates()
    assert len(cache.resolve(graph, labels).groups) == 2
    graph["release_slots"][1][0] = [0, 0]
    fused = cache.resolve(graph, labels)
    assert len(fused.groups) == 1
    labels["clear"][4][0][1] = "some_gemm"
    assert cache.resolve(graph, labels).order is fused.order
    first = {("clear", (1,)): 2, ("gemm", (1,)): 7}
    second = {("clear", (1,)): 11, ("gemm", (1,)): 7}
    assert _run(fused, _packets(graph), first, None) == [0.009]
    assert _run(fused, _packets(graph), second, None) == [0.018]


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


def test_positioned_lookup_never_falls_back_to_an_unscoped_price():
    table = OperatorCostTable(["forward"], 1, unit="s")
    table.add(8, [[10]])
    table.add((8, 0), [[20]])
    assert table.lookup(8).item() == 10
    assert table.lookup(8, position=0).item() == 20
    with pytest.raises(KeyError):
        table.lookup(8, position=1)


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


@pytest.mark.parametrize("mode", ["NONE", "PIECEWISE", "FULL"])
def test_private_launch_count_changes_only_the_operator_price(mode):
    from srl.cost.rollout.program.lower.bank import BankBuilder, load_orders, load_rows

    builder = BankBuilder()
    labels = {}
    for count in (1, 3):
        nodes = []
        for i in range(count):
            pid = f"part{count}_{i}"
            labels[pid] = [0, mode, "attention", "fx/part", [["kernel", pid, [32]]], None, [0, i]]
            nodes.append([[i - 1] if i else [], [[pid, [count]]]])
        native = mode != "NONE"
        slots = [0] * count if native else list(range(count))
        graph = dict(
            nodes=nodes,
            ends=[[count - 1]],
            release_slots=[[[i, i]] for i in slots],
            launch_kinds=[[1] if native else [2] * count],
        )
        builder.add(str(count), graph, labels)
    bank = builder.record(labels=labels)
    assert set(bank["graphs"]) == {mode} and len(bank["graphs"][mode]) == 1
    registry = ScheduleTemplates()
    load_orders(registry, bank["graphs"])
    rows = load_rows(registry, bank)
    plan = rows["3"].binding.plan
    assert plan.order is rows["1"].binding.plan.order
    assert plan.groups == ((0, 1, 2),)
    cells = rows["3"].cells
    prices = {(f"part3_{i}", (3,)): i + 2 for i in range(3)}
    offsets = [[4]] if native else [[4, 30, 32]]
    assert _run(plan, cells, prices, offsets) == [0.013 if native else 0.037]
    del prices["part3_1", (3,)]
    with pytest.raises(KeyError):
        _run(plan, cells, prices, offsets)


def test_independent_stream_order_ignores_private_depth_and_preserves_price_bindings():
    from srl.cost.rollout.program.lower.bank import BankBuilder, load_orders, load_rows

    # A -> C and B -> D meet at E. A second launch in A lets D precede C in the capture.
    builder = BankBuilder()
    labels = {
        pid: [0, "FULL", "compute", "fx/" + pid[0], [], None, [int(pid in {"B", "D"}), int(pid == "A2")]]
        for pid in ("A", "A2", "B", "C", "D", "E")
    }
    for key, packets, parents in (
        ("short", ["A", "B", "C", "D", "E"], [[], [], [0], [1], [2, 3]]),
        ("split", ["A", "B", "A2", "D", "C", "E"], [[], [], [0], [1], [2], [3, 4]]),
    ):
        nodes = [[deps, [[pid, [1]]]] for pid, deps in zip(packets, parents, strict=True)]
        graph = dict(
            nodes=nodes,
            ends=[[len(nodes) - 1]],
            launch_kinds=[[1]],
            release_slots=[[[0, 0]] for _ in nodes],
        )
        builder.add(key, graph, labels)
    bank = builder.record(labels=labels)
    registry = ScheduleTemplates()
    load_orders(registry, bank["graphs"])
    rows = load_rows(registry, bank)
    assert rows["short"].binding.plan.order is rows["split"].binding.plan.order
    values = dict(A=10, A2=5, B=20, C=30, D=1, E=2)
    prices = {(pid, (1,)): v for pid, v in values.items()}
    for key, expected in (("short", 0.045), ("split", 0.050)):
        row = rows[key]
        assert _run(row.binding.plan, row.cells, prices, [[3]]) == pytest.approx([expected])


def test_same_mode_rejects_a_conflicting_public_dependency():
    from srl.cost.rollout.program.lower.bank import BankBuilder, load_orders, load_rows

    graph, labels = _projection()
    builder = BankBuilder()
    builder.add("private", graph, labels)
    shared = deepcopy(graph)
    shared["ends"][0].append(0)
    with pytest.raises(MissingGraph, match="Conflicting public dependencies"):
        builder.add("public", shared, labels)
    bank = builder.record(labels=labels, variants={"FULL/decode/8/5": [[[], "private"]]})
    assert set(bank["graphs"]["FULL"]) == {"0"}, "A conflict must not grow the rank library."
    registry = ScheduleTemplates()
    load_orders(registry, bank["graphs"])
    rows = load_rows(registry, bank)
    assert set(rows) == {"private"}, "A rejected dependency must not publish prices."
    bank["variants"] = {"NONE/decode/8/5": [[[], "private"]]}
    with pytest.raises(ValueError, match="dispatch mode"):
        load_rows(registry, bank)


@pytest.mark.parametrize("mode", ["FULL", "PIECEWISE", "NONE"])
def test_fx_attention_owns_the_slot_without_submission_timings(mode, tmp_path, monkeypatch):
    from srl.cost.rollout.program import calibration
    from srl.cost.rollout.program.lower.physical import axes

    x = (mode, "decode", 8, 8, 8, 320, 40)
    owner = "fx/0/attention"
    regions = {0: {owner: dict(operators=[("out", "vllm::unified_attention_with_output")], parents=[])}}

    def observe(root, consume, _):
        for names in (["flash_fwd"], ["opaque", "reduce", "finish"]):
            packets = [
                dict(
                    owner=owner,
                    lane=0,
                    channel=None,
                    parents=[i - 1] if i else [],
                    launches=[(i, "cudaLaunchKernel")] if mode == "NONE" else [(0, "cudaGraphLaunch")],
                    signatures=[["kernel", name, [1], [32]]],
                )
                for i, name in enumerate(names)
            ]
            consume(x, [packets], regions, None)
        return []

    monkeypatch.setattr(calibration, "observe", observe)
    bank = calibration.collect_graphs([tmp_path])
    assert set(bank["graphs"][mode]) == {"0"}, "There must be one graph for the local rank."
    assert len(bank["graphs"][mode]["0"]["parents"]) == 1, "A private reduction leaked into the graph."
    assert len(bank["rows"]) == 2, "Implementation prices must remain independent."
    for label in bank["labels"].values():
        assert axes(label[2], x) == (8, 8, "decode", 8, 320, 40), "An opaque launch lost its attention coordinates."


def test_replica_modes_are_composed_from_fixed_rank_graphs():
    from srl.cost.rollout.program.lower.bank import BankBuilder, load_orders, load_rows

    labels = {
        "a": [0, "FULL", "compute", "fx/first", [["kernel", "local", [32]]], None, [0, 0]],
        "b": [1, "NONE", "compute", "fx/first", [["kernel", "local", [32]]], None, [0, 0]],
    }
    for rank, pid in enumerate(("c", "d")):
        labels[pid] = [rank, ("FULL", "NONE")[rank], "comm", "fx/ep", [], [[0, 1], "dispatch/a2a"], [0, 0]]
    graph = dict(nodes=[[[], [["a", [1]]]], [[], [["b", [1]]]], [[0, 1], [["c", [1]], ["d", [1]]]]], ends=[[2], [2]])
    builder = BankBuilder()
    builder.add("mixed", graph, labels)
    bank = builder.record(labels=labels)
    assert set(bank["graphs"]) == {"FULL", "NONE"}, "A joint mode leaked into the graph library."
    registry = ScheduleTemplates()
    load_orders(registry, bank["graphs"])
    row = load_rows(registry, bank)["mixed"]
    bank["variants"] = {"MULTIPLE/mixed/8/2@NONE,prefill,7,1+FULL,decode,1,1": [[[], "mixed"]]}
    with pytest.raises(ValueError, match="rank dispatch modes"):
        load_rows(registry, bank)
    prices = {(pid, (1,)): t for pid, t in zip("abcd", [4, 8, 2, 2], strict=True)}
    assert _run(row.binding.plan, row.cells, prices, None) == [0.010, 0.010], "Lost the EP rendezvous."


def test_semantic_dependencies_survive_views_and_ignore_kernel_symbols():
    from srl.cost.rollout.program.lower.physical import implementation
    from srl.cost.rollout.program.lower.semantics import RankSemantics

    defs = {
        "fx/key": dict(operators=[("project", "linear")]),
        "fx/view": dict(operators=[("layout", "view")], parents=["fx/key"]),
        "fx/read": dict(operators=[("op", "custom_read")], parents=["fx/view"], states=[("op", [(3, "kv")], [])]),
    }
    program = RankSemantics(defs)
    packets = [
        dict(owner="fx/key", parents=[], signatures=[["kernel", "FlashAttention", [1], [32]]], channel=None),
        dict(owner="fx/read", parents=[], signatures=[["kernel", "opaque", [1], [32]]], channel=None),
    ]
    assert implementation(packets[0], defs)[0] == "compute", "A kernel symbol changed the FX family."
    assert implementation(packets[1], defs)[0] == "attention", "The declared KV read lost its pricing axes."
    program.bind(packets)
    assert packets[1]["parents"] == [0], "The compiler dependency was lost across a view."
    packets[0]["channel"] = [[0, 1], 0, "allreduce"]
    with pytest.raises(ValueError, match="Unmatched FX collective"):
        program.bind(packets)


def test_rejected_panel_never_registers_a_partial_mode():
    from srl.cost.rollout.program.lower.bank import BankBuilder, load_orders

    graph, labels = _projection()
    builder = BankBuilder()
    builder.add("a", graph, labels)
    registry = ScheduleTemplates()
    load_orders(registry, builder.record()["graphs"])
    original = registry.modes["FULL"][0]
    different = BankBuilder()
    for label in labels.values():
        label[1] = "NONE"
    different.add("b", graph, labels)
    new_mode = different.record()["graphs"]
    with pytest.raises(ValueError, match="structural witness"):
        load_orders(registry, new_mode, sealed=True)
    for label in labels.values():
        label[1] = "FULL"
    graph["ends"][0].append(0)
    different.add("c", graph, labels)
    with pytest.raises(MissingGraph) as rejected:
        load_orders(registry, different.record()["graphs"])
    assert rejected.value.tasks == [{"kind": "dependency", "rank": 0, "mode": "FULL"}]
    assert registry.modes == {"FULL": {0: original}}, "The rejected panel modified the available modes."
