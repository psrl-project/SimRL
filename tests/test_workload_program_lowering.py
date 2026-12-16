"""Shape changes, guarded physical lowering and isolated projection coverage."""

import pickle
from copy import deepcopy

import pytest
from rollout_program_fixtures import OWNER, compile_bank, fixture, graph_and_labels, independent_interval

from srl.cost.graph.evidence import digest, read, save
from srl.cost.graph.operators import OperatorGraph
from srl.cost.rollout.program.cli import main
from srl.cost.rollout.program.fit import assemble, extend
from srl.cost.rollout.program.layout import StepLayout
from srl.cost.rollout.program.lower.parametric import grid_rule, periodic_volume, support
from srl.cost.rollout.program.lower.topology import ScheduleTemplates
from srl.cost.rollout.program.runtime import ParameterizedRolloutProgram


def test_geometry_holdout_and_no_unbounded_extrapolation():
    def mixed(n):
        return StepLayout.from_step(dict(layout=[[8, 8, 1], [0, n, n]], dispatch=["NONE", n + 1]))

    points = tuple((n, (3 * n + 3) // 4) for n in range(9, 16) if n != 12)
    assert grid_rule(points)(12) == 9
    with pytest.raises(ValueError):
        grid_rule(points[:2] + ((11, 123),) + points[3:])
    samples = [mixed(i) for i in range(9, 16) if i != 12]
    assert support(mixed(12), samples)
    assert not support(mixed(2), samples)
    assert not support(mixed(12), samples[:-1])
    values = tuple((x, (x + 1) // 2 + (x + 3) // 4) for x in range(3, 23) if x != 12)
    assert periodic_volume(values, 12, (11, 13)) == 9


def test_projection_setup_and_changed_kernel_share_one_isolated_price():
    fx, panel, probes = independent_interval(clear=True)
    program = ParameterizedRolloutProgram(assemble(fx, [panel], projections=[probes]))
    item = dict(layout=[[0, 6, 6]], dispatch=["NONE", 6])
    bound = program.bind(StepLayout.from_step(item))
    graph, values = bound.core._priced_nodes(bound.x)
    assert graph["launch_kinds"] == [[4, 2, 2]]
    assert len(values) == 3
    assert sum(values.values()) == pytest.approx(15 + 12)
    assert bound.estimate("repeated") == pytest.approx([0.027])
    assert bound.evidence("repeated")["lowering"]["prices"] == {"projection": 2, "interpolated": 1}


@pytest.mark.parametrize("kind", [1, 2, 3])
def test_projection_setup_requires_a_matching_memset_launch(kind):
    fx, panel, probes = independent_interval(clear=True)
    program = ParameterizedRolloutProgram(assemble(fx, [panel], projections=[probes]))
    for graph in program.panels[0].rows.values():
        graph["launch_kinds"][0][0] = kind
    item = dict(layout=[[0, 6, 6]], dispatch=["NONE", 6])
    assert program.plan([item])["estimated_ms"] is None


def test_shape_and_request_identity_do_not_rebuild_the_schedule(monkeypatch):
    fx, panel, probes = independent_interval()
    program = ParameterizedRolloutProgram(assemble(fx, [panel], projections=[probes]))
    program.preload()

    def forbidden(*args, **kwargs):
        pytest.fail("A price interpolation attempted to lower a new execution order.")

    monkeypatch.setattr(ScheduleTemplates, "resolve", forbidden)
    monkeypatch.setattr(OperatorGraph, "build", forbidden)
    raw = [dict(layout=[[0, n, n]], request_ids=[i]) for i, n in enumerate((5, 6, 7, 6))]
    rows = program.plan(raw, inspect=True)["steps"]
    assert [r["method"] for r in rows] == ["exact", "generated", "exact", "generated"]
    assert [r["estimated_ms"] for r in rows] == pytest.approx([0.019, 0.022, 0.025, 0.022])
    assert len({r["graph"] for r in rows}) == 1
    assert len({r["price_row"] for r in rows}) == 3
    assert len({r["topology"] for r in rows}) == len(program.templates.orders) == 1
    assert program._interpolate.cache_info().misses == 1
    assert program._interpolate.cache_info().hits == 1
    assert program.plan([dict(layout=[[0, 19, 19]])])["estimated_ms"] is None


def test_redistributed_prompt_interval_is_opt_in_and_keeps_the_actual_attention_work():
    fx, panel, probes = independent_interval(companion=32)
    data = assemble(fx, [panel], projections=[probes])
    item = dict(layout=[[0, 35, 35], [0, 35, 35]], dispatch=["NONE", 70])
    assert ParameterizedRolloutProgram(data).plan([item])["estimated_ms"] is None
    model = ParameterizedRolloutProgram(data, allow_approximation=True)
    result = model.plan([item], inspect=True)
    row = result["steps"][0]
    assert row["method"] == "approximate" and row["estimated_ms"] == pytest.approx(0.214)
    assert row["lowering"]["attention_pairs"] == 35 * 36
    assert row["ranks"][0]["attention"] == [(0, 35), (0, 35)]
    assert len(row["lowering"]["support_pairs"]) == 6 and result["recommendations"]["distinct"] == 1
    for layout in ([[0, 17, 17], [0, 53, 53]], [[9, 44, 35], [0, 35, 35]], [[0, 35, 35], [40, 35, 35]]):
        assert model.plan([dict(item, layout=layout)])["estimated_ms"] is None


def test_topology_guards_ownership_stream_dependencies_and_submission():
    _, panel = fixture()
    graph, labels = graph_and_labels(panel)
    cache = ScheduleTemplates()
    original = cache.resolve(graph, labels)
    pid = graph["nodes"][0][1][0][0]
    graph["nodes"][0][1][0][1] = [128]
    labels[pid][4][0][1] = "another_kernel"
    assert cache.resolve(graph, labels) is original

    for index, value in enumerate(
        (1, "NONE", "attention", "fx/other", [["memcpy", "copy", [32]]], [[0, 1], "other"], [1, 0])
    ):
        changed = deepcopy(labels)
        changed[pid][index] = value
        assert cache.resolve(graph, changed) is not original
    for field, value in (("ends", [[5], [4]]), ("launch_kinds", [[2], [1, 2]])):
        assert cache.resolve(dict(graph, **{field: value}), labels) is not original
    changed = deepcopy(graph)
    changed["nodes"][2][0] = [1]
    assert cache.resolve(changed, labels) is not original
    changed = deepcopy(graph)
    changed["release_slots"][-1] = [[0, 0]]
    assert cache.resolve(changed, labels) is not original


def test_unseen_projection_goes_through_deduplicated_probe_and_frozen_extension():
    model, panel, probes = independent_interval()
    initial = assemble(model, [panel])
    raw = dict(layout=[[0, 6, 6]])
    gap = ParameterizedRolloutProgram(initial).plan([raw, raw])
    assert gap["completion"] == "Incomplete"
    assert gap["calibration"]["distinct"] == 3 and gap["calibration"]["requests"] == 6
    updated = extend(initial, projections=[probes])
    after = ParameterizedRolloutProgram(updated)
    assert not initial["body"]["projections"]
    prediction = after.plan([raw], inspect=True)["steps"][0]
    assert prediction["method"] == "generated"
    assert prediction["estimated_ms"] == pytest.approx(0.022)
    assert prediction["lowering"]["mapped_projection_packets"] == 1
    assert len(prediction["lowering"]["price_validation"]) == 2
    assert after.plan([dict(layout=[[0, 19, 19]])])["completion"] == "Incomplete"
    with pytest.raises(ValueError, match="Duplicated"):
        extend(updated, projections=[probes])


def test_unstable_price_never_turns_into_a_partial_total():
    model, panel, probes = independent_interval()
    body = panel["prices"]["body"]
    activation = list(body["prices"].values())[1]
    activation[2][1] = 1000.0
    panel["prices"]["sha256"] = digest(body)
    program = ParameterizedRolloutProgram(assemble(model, [panel], projections=[probes]))
    result = program.plan([dict(layout=[[0, 6, 6]])])
    assert result["completion"] == "Incomplete" and result["estimated_ms"] is None
    assert result["calibration"]["tasks"][0]["kind"] == "price"
    relaxed = ParameterizedRolloutProgram(assemble(model, [panel], projections=[probes]), allow_approximation=True)
    assert relaxed.plan([dict(layout=[[0, 6, 6]])])["estimated_ms"] is None


def test_sparse_prefill_keeps_prices_distinct_from_verified_lowering(tmp_path):
    model, panel, _ = independent_interval()
    raw = assemble(model, [panel])
    step = dict(layout=[[0, 10, 10]])
    assert ParameterizedRolloutProgram(raw).plan([step])["estimated_ms"] is None
    program = ParameterizedRolloutProgram(raw, allow_approximation=True)
    report = program.plan([step, step], inspect=True)
    assert report["completion"] == "Complete" and report["calibration"]["distinct"] == 0
    assert report["recommendations"]["distinct"] == 1 and report["recommendations"]["requests"] == 2
    first = report["steps"][0]
    assert first["method"] == "approximate" and first["priced_slots"] == first["nodes"] == 2
    arrivals = program.plan_admissions([10])
    assert not arrivals["calibration"]["admissions"]["waves"]
    assert arrivals["recommendations"]["admissions"]["waves"] == [[1]]
    assert first["lowering"]["dispatches"] == ["NONE/prefill/9/1", "NONE/prefill/8/1"]
    assert first["ranks"][0]["regions"][OWNER]["projections"]["y"][0] == 10
    assert report["estimated_ms"] == pytest.approx(2 * (13 + 18) * 10 / 9 / 1000)
    assert pickle.loads(pickle.dumps(program)).plan([step, step], inspect=True) == report
    for rows in ([[0, 12, 12]], [[2, 12, 10]], [[0, 6, 6]], [[0, 3, 3], [0, 7, 7]]):
        assert program.plan([dict(layout=rows)])["estimated_ms"] is None
    assert program.plan([dict(step, dispatch=["FULL", 10])])["estimated_ms"] is None
    assert program.plan([dict(layout=[[0, 9, 9]])])["steps"][0]["method"] == "exact"
    save(tmp_path / "artifact.json", raw)
    save(tmp_path / "steps.json", [step])
    main(
        [
            "plan",
            "--artifact",
            str(tmp_path / "artifact.json"),
            "--steps",
            str(tmp_path / "steps.json"),
            "--allow-approximation",
            "--out",
            str(tmp_path / "result.json"),
        ]
    )
    assert read(tmp_path / "result.json")["steps"][0]["method"] == "approximate"


def test_approximation_is_a_scoring_option_only_for_programs(tmp_path, monkeypatch):
    from srl.cost.rollout.program import cli, validation

    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, check: calls.append(cmd))
    monkeypatch.setattr(validation, "score", lambda model, source, **options: options)
    model, panel, _ = independent_interval()
    save(tmp_path / "prices.json", panel["prices"])
    save(tmp_path / "program.json", assemble(model, [panel]))
    options = ["--out", str(tmp_path / "audit"), "--allow-approximation"]
    with pytest.raises(SystemExit):
        cli.run_workload(["--artifact", str(tmp_path / "prices.json"), *options])
    assert not calls
    report = cli.run_workload(["--artifact", str(tmp_path / "program.json"), *options])
    assert report["allow_approximation"] and len(calls) == 1
    assert "--allow-approximation" not in calls[0]


@pytest.mark.parametrize("damage", ["implementation", "price", "coordinate", "cadence", "edge", "probe"])
def test_sparse_prefill_refuses_partial_or_conflicting_evidence(damage):
    model, panel, _ = independent_interval(raw=True)
    body = panel["prices"]["body"]
    bank = body["bank"]
    if damage == "edge":
        key = bank["variants"]["NONE/prefill/8/1"][0][1]
        graph = bank["graphs"].pop(key)
        graph["nodes"][1][0] = []
        changed = digest(graph)
        bank["graphs"][changed] = graph
        bank["variants"]["NONE/prefill/8/1"][0][1] = changed
        with pytest.raises(ValueError, match="Conflicting public dependencies"):
            compile_bank(bank)
        return
    body["bank"] = compile_bank(bank)
    panel["prices"]["sha256"] = digest(body)
    cost = ParameterizedRolloutProgram(assemble(model, [panel]), allow_approximation=True)
    source = cost.panels[0]
    key = source.bank["variants"]["NONE/prefill/8/1"][0][1]
    graph = source.rows[key]
    pid = graph["nodes"][0][1][0][0]
    if damage == "price":
        del source.body["prices"][pid]
    elif damage == "coordinate":
        source.body["prices"][pid] = [v for v in source.body["prices"][pid] if v[0][0] != 8]
    elif damage == "probe":
        cost.projections[0, (10, 16, 8, "bfloat16")] = {"launches": [[["kernel", "new_tile", [32]], 10]]}
    elif damage == "cadence":
        del source.body["submission"]["offsets_us"]["NONE/prefill/8/1"]
    else:
        label = deepcopy(source.labels[pid])
        label[4][0][1] = "different_tile"
        replacement = digest(label)[:24]
        source.labels[replacement] = label
        source.body["prices"][replacement] = source.body["prices"][pid]
        graph["nodes"][0][1][0][0] = replacement
    result = cost.plan([dict(layout=[[0, 10, 10]])])
    assert result["completion"] == "Incomplete" and result["estimated_ms"] is None
    assert result["calibration"]["distinct"] and not result["recommendations"]["distinct"]


def router_interval():
    model, panel, probes = independent_interval(raw=True)
    info = model.ranks[0][OWNER]
    interface = info["interface"]
    interface.update(linears=[], inputs=["x"], tensors={k: [["bfloat16", ["s7", "24"]]] for k in ("x", "y")})
    info.update(operators=[["y", "vllm::moe_forward"]], expert_modules=["router"], tensor_edges={"y": ["x"]})
    body = panel["prices"]["body"]
    bank = body["bank"]
    profile = {"0": {"layer.router": dict(counts=[1] * 12, top_k=2)}}
    bank["experts"] = dict(scenarios={}, profiles={"a": profile}, prices={})
    old = next(iter(bank["labels"]))
    prices = body["prices"].pop(old)
    label = bank["labels"].pop(old)
    rows = probes["body"]["tables"][0]["rows"]
    rows.clear()
    for n in range(3, 10):
        impl = ["kernel", "router_even" if n % 2 == 0 else "router_odd", [32]]
        rows.append(dict(shape=[n, 12, 24, "bfloat16"], launches=[[impl, n]], us=n + 4.0))
        if n == 6:
            continue
        dispatch = f"NONE/prefill/{n}/1"
        (variant,) = bank["variants"][dispatch]
        x, key = variant
        graph = bank["graphs"].pop(key)
        record = [*label[:4], [impl], *label[5:], "layer.router"]
        pid = digest(record)[:24]
        bank["labels"][pid] = record
        body["prices"].setdefault(pid, []).append(next(row for row in prices if row[0][0] == n))
        graph["nodes"][0][1][0][0] = pid
        variant[1] = digest(graph)
        bank["graphs"][variant[1]] = graph
        body["submission"]["offsets_us"][dispatch] = {variant[1]: [[0, 1.0]]}
        bank["experts"]["scenarios"][dispatch] = [[x, variant[1], "a"]]
    body["bank"] = compile_bank(bank)
    panel["prices"]["sha256"] = digest(body)
    probes["sha256"] = digest(probes["body"])
    return model, panel, probes


def test_opaque_router_uses_independent_projection_for_a_new_shape():
    model, panel, probes = router_interval()
    step = dict(layout=[[0, 6, 6]])
    before = assemble(model, [panel])
    missing = ParameterizedRolloutProgram(before).plan([step, step])
    assert missing["completion"] == "Incomplete"
    assert missing["calibration"]["distinct"] == 7
    assert all(t["shape"][1:] == [12, 24, "bfloat16"] for t in missing["calibration"]["tasks"])
    program = ParameterizedRolloutProgram(extend(before, projections=[probes]))
    done = program.plan([step])["steps"][0]
    assert done["lowering"]["prices"] == dict(interpolated=1, router_projection=1)
    assert done["estimated_ms"] == pytest.approx(0.022)


@pytest.mark.parametrize("damage", ["input", "implementation", "geometry", "layer", "multi_issue", "axis"])
def test_opaque_router_requires_unique_matrix_and_matched_neighbors(damage):
    model, panel, probes = router_interval()
    region = model.ranks[0][OWNER]
    rows = probes["body"]["tables"][0]["rows"]
    if damage == "input":
        region["tensor_edges"]["y"].append("w")
        region["interface"]["tensors"]["w"] = [["bfloat16", ["24", "24"]]]
    elif damage == "axis":
        body = panel["prices"]["body"]
        profiles = body["bank"]["experts"]["profiles"]
        profiles["b"] = deepcopy(profiles["a"])
        profiles["b"]["0"]["layer.router"]["counts"].pop()
        panel["prices"]["sha256"] = digest(body)
    elif damage == "layer":
        region["expert_modules"] = ["other"]
    elif damage == "geometry":
        rows[-1]["launches"][0][1] += 1
    elif damage == "implementation":
        rows[0]["launches"][0][0][1] = "other"
    else:
        rows[3]["launches"] *= 2
    probes["sha256"] = digest(probes["body"])
    program = ParameterizedRolloutProgram(assemble(model, [panel], projections=[probes]))
    result = program.plan([dict(layout=[[0, 6, 6]])])
    assert result["completion"] == "Incomplete"
    assert result["calibration"]["tasks"][0]["kind"] == "implementation"


def test_opt_in_width_interpolation_reuses_the_order_and_requires_all_prices(monkeypatch):
    from srl.cost.rollout.program.fit import describe

    fx, panel, _ = independent_interval(companion=6)
    body = panel["prices"]["body"]
    bank = body["bank"]
    old = bank["variants"]
    releases = body["submission"]["offsets_us"]
    bank["variants"] = {}
    panel.update(guards=[], widths=[4, 6])

    def prompt(width):
        return dict(layout=[[0, n, n] for n in [4, 4, 4] + [3] * (width - 3)], dispatch=["NONE", 3 * width + 3])

    for n in (4, 6):
        layout = StepLayout.from_step(prompt(n))
        previous = f"NONE/prefill/{layout.ranks[0].tokens}/2"
        key = old[previous][0][1]
        panel["guards"].append(describe(layout))
        bank["variants"][layout.dispatch] = [[list(layout.features[4:]), key]]
        releases[layout.dispatch] = releases[previous]
        for entries in body["prices"].values():
            for coord, _ in entries:
                if coord[0] == layout.ranks[0].padded:
                    coord[1] = n
    panel["prices"]["sha256"] = digest(body)
    artifact = assemble(fx, [panel])
    assert ParameterizedRolloutProgram(artifact).plan([prompt(5)])["estimated_ms"] is None
    model = ParameterizedRolloutProgram(artifact, allow_approximation=True)
    model.preload()

    def forbidden(*args, **kwargs):
        pytest.fail("A different request count must only change the price vector.")

    monkeypatch.setattr(OperatorGraph, "build", forbidden)
    monkeypatch.setattr(ScheduleTemplates, "resolve", forbidden)
    bound = model.bind(StepLayout.from_step(prompt(5)))
    assert bound.method == "approximate"
    assert bound.estimate("repeated") == pytest.approx([0.058])
    assert bound.evidence("repeated")["graph"] == next(iter(model.templates.orders))
    assert model.plan([prompt(7)])["estimated_ms"] is None
    panel_model = model.panels[0]
    panel_model.body["prices"].clear()
    model._interpolate.cache_clear()
    assert model.plan([prompt(5)])["estimated_ms"] is None
