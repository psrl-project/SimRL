"""Deployment identity, semantic binding and the no-partial-total contract."""

import pickle
from copy import deepcopy

import pytest

from srl.cost.graph import GraphEvaluator
from srl.cost.graph.evidence import digest, read, save
from srl.cost.graph.semantic.bind import Binding
from srl.cost.graph.semantic.fx_shapes import bind_interface, token_dimension
from srl.cost.rollout.program.calibration import joint_observations
from srl.cost.rollout.program.cli import main
from srl.cost.rollout.program.coverage import (
    CalibrationQueue,
    MissingGraph,
    MissingPrice,
    NeedCalibration,
    projection_requests,
)
from srl.cost.rollout.program.fit import assemble, describe, extend
from srl.cost.rollout.program.layout import RankLayout, StepLayout, admission_prefixes
from srl.cost.rollout.program.lower.parametric import grid_rule, periodic_volume, support
from srl.cost.rollout.program.lower.regions import verify_regions
from srl.cost.rollout.program.model import ModelProgram
from srl.cost.rollout.program.pricing import WorkloadPrices
from srl.cost.rollout.program.replay_pricing import independent_windows
from srl.cost.rollout.program.runtime import ParameterizedRolloutProgram
from srl.cost.rollout.program.step import RequestSpan, StepBatch
from srl.cost.rollout.program.submission import SubmissionHistory
from srl.cost.rollout.program.validation import score

OWNER = "fx/0/part"


def interface(width="8"):
    return dict(
        axis="s7",
        tensors={
            "x": [["bfloat16", ["s7", width]]],
            "w": [["bfloat16", ["16", "8"]]],
            "y": [["bfloat16", ["s7", "16"]]],
        },
        inputs=["x", "w"],
        outputs=["y"],
        linears=[["linear", "y", "x", "w"]],
        collectives=[["ar", "allreduce", "y", "tp"]],
    )


def layout(n=2, kv=13):
    return StepLayout.from_step(dict(layout=[[kv + i, 5 + i, 1] for i in range(n)], dispatch=["FULL", n]), 2)


def fixture():
    domain = {"tp": 2, "config": "model", "ranks": [{"rank": r} for r in range(2)]}
    part = dict(
        parents=[],
        states=[],
        operators=[["y", "linear"], ["ar", "all_reduce"]],
        interface=interface(),
        tensor_edges={},
        state_edges={},
    )
    program = ModelProgram([{OWNER: deepcopy(part)} for _ in range(2)])
    labels = {}
    prices = {}

    def cell(rank, kind, index, first, last):
        group = [[0, 1], "allreduce"] if kind == "comm" else None
        label = [rank, "FULL", kind, OWNER, [["kernel", kind, [32]]], group, [0, index]]
        tag = digest(label)[:24]
        labels[tag] = label
        if kind == "attention":
            prices[tag] = [[[2, 2, 29, 15, 1], first], [[2, 2, 61, 31, 1], last]]
        else:
            prices[tag] = [[[2, 1], first]]
        return [tag, [1]]

    graph = dict(
        nodes=[
            [[], [cell(0, "compute", 0, 9, 9)]],
            [[], [cell(1, "compute", 0, 11, 11)]],
            [[0], [cell(0, "attention", 1, 8, 12)]],
            [[1], [cell(1, "attention", 1, 5, 20)]],
            [[2, 3], [cell(0, "comm", 2, 4, 4), cell(1, "comm", 2, 5, 5)]],
            [[4], [cell(1, "compute", 3, 3, 3)]],
        ],
        launch_kinds=[[1], [1, 2]],
        release_slots=[[[0, 0]], [[0, 0]], [[0, 0]], [[0, 0]], [[0, 0], [0, 0]], [[1, 1]]],
        ends=[[4], [5]],
    )
    key = digest(graph)
    item = layout()
    variants = {item.dispatch: [[list(item.features[4:]), key]]}
    bank = dict(variants=variants, graphs={key: graph}, labels=labels, rejected=[])
    table = {item.dispatch: {key: [[0], [2, 20]]}}
    body = dict(
        domain=domain,
        bank=bank,
        prices=prices,
        submission=dict(offsets_us=table),
        calibration_prompts=["seen"],
        binding_version=2,
        dispatches={"decode/2/2": [["FULL", 2]]},
    )
    artifact = dict(body=body, schema="workload.prices.v1", sha256=digest(body))
    return program, dict(prices=artifact, guards=[describe(item)], widths=[2])


def graph_and_labels(item):
    bank = item["prices"]["body"]["bank"]
    return next(iter(bank["graphs"].values())), bank["labels"]


def capture(tmp, domain, layout, *, prompt="hidden"):
    save(
        tmp / "workload.json",
        dict(
            schema="workload.capture.v1",
            domain=domain,
            sampled=False,
            calls=[dict(api="chat", folder="0", requests=[dict(prompt_digest=prompt)])],
        ),
    )
    for r in range(2):
        step = dict(dispatch=[layout.ranks[r].mode, layout.ranks[r].padded], layout=layout.ranks[r].rows, sample=False)
        save(tmp / "0" / f"steps-rank{r}.json", {"0": step, "1": step})


def test_tensor_interfaces_use_local_sharding_and_disallow_python_execution():
    assert Binding({"t": 7}).resolve(("2*t", "(t+3)//4", "t%2", "32")) == (14, 2, 1, 32)
    for text in ("int(t)", "t.real", "unbound", "4//0", "-3", "2**9"):
        with pytest.raises(ValueError):
            Binding({"t": 1}).expression(text)
    r = bind_interface(interface(), 13)
    assert r.gemms == {"y": (13, 16, 8)}
    assert r.collectives == (("ar", "allreduce", "tp", 416),)
    with pytest.raises(ValueError, match="projection"):
        bind_interface(interface("10"), 13)
    with pytest.raises(ValueError, match="Static"):
        bind_interface(dict(interface(), axis="7"), 9)
    with pytest.raises(ValueError, match="dimensions"):
        token_dimension(
            [
                dict(op="placeholder", target=k, value={"shape": [d]})
                for k, d in (("input_ids", "s1"), ("positions", "s2"))
            ]
        )


def test_layout_preserves_prompt_boundaries_slots_padding_and_attention():
    batch = StepBatch(
        "engine",
        0,
        (
            RequestSpan("a", 0, "decode", 0, 11, 1, (2, 3)),
            RequestSpan("b", 0, "prefill", 5, 2, 7, (0, 1)),
        ),
    )
    x = StepLayout.from_batch(batch, prompt_lengths={"a": 9, "b": 10}, dispatch=["PIECEWISE", 8], tp=2)
    assert x.ranks[0].slots == (1, 7)
    assert x.features == ("PIECEWISE", "mixed", 8, 2, 6, 37, 12)
    assert x.ranks[0].binding().dims["logits"] == 1
    assert x.ranks[0].binding().dims["prefill_tokens"] == 5
    assert x.ranks[0].dispatch({"6": [["FULL", 8, 8, 1], ["PIECEWISE", 8, 8, None]]}) == ("PIECEWISE", 8)
    assert x.ranks[0].dispatch({}) == ("NONE", 6)
    assert layout(kv=100).signature == layout(kv=200).signature
    assert layout(kv=100).features != layout(kv=200).features
    with pytest.raises(ValueError, match="disagree"):
        StepLayout((x.ranks[0], layout().ranks[0]))
    with pytest.raises(ValueError, match="Invalid"):
        RankLayout("NONE", 1, ((0, 7, 2),))


def test_no_graph_no_price_no_total_no_target_witness(tmp_path):
    program, item = fixture()
    artifact = assemble(program, [item])
    model = ParameterizedRolloutProgram(artifact)
    good = layout()
    assert model.bind(good, width=4).method == "shared"
    capture(tmp_path, model.body["domain"], good)
    result = score(artifact, tmp_path)
    assert result["completion"] == "Complete" and result["predicted_gpu_ms"] > 0
    assert not list(tmp_path.rglob("times*.json"))
    with pytest.raises(ValueError, match="disjoint"):
        score(artifact, tmp_path, witness_root=tmp_path)
    capture(tmp_path, model.body["domain"], good, prompt="seen")
    with pytest.raises(ValueError, match="disjoint"):
        score(artifact, tmp_path)
    capture(tmp_path, model.body["domain"], layout(3))
    result = score(artifact, tmp_path)
    assert result["completion"] == "Incomplete" and result["predicted_gpu_ms"] is None
    assert result["calls"][0]["predicted_gpu_ms"] is None
    assert result["calibration"]["distinct"] == 1 and result["calibration"]["requests"] == 2
    graph, _ = graph_and_labels(item)
    comm = graph["nodes"][4][1][0][0]
    del item["prices"]["body"]["prices"][comm]
    item["prices"]["sha256"] = digest(item["prices"]["body"])
    capture(tmp_path, model.body["domain"], good)
    broken = score(assemble(program, [item]), tmp_path)
    assert broken["calibration"]["tasks"][0]["kind"] == "communication"
    assert broken["completion"] == "Incomplete" and broken["predicted_gpu_ms"] is None


def test_partial_dispatch_reports_only_the_covered_subtotal(tmp_path):
    program, item = fixture()
    prices = item["prices"]
    prices["body"]["submission"]["lifecycle"] = "paired"
    prices["sha256"] = digest(prices["body"])
    capture(tmp_path, prices["body"]["domain"], layout())
    report = score(assemble(program, [item]), tmp_path)
    assert report["completion"] == "Incomplete" and report["predicted_gpu_ms"] is None
    call = report["calls"][0]
    row = call["by_dispatch"][layout().dispatch]
    assert row["steps"] == 2 and row["covered"] == 1
    assert row["predicted_gpu_ms"] is None
    assert row["covered_gpu_ms"] == call["covered_gpu_ms"] > 0


def test_rollout_program_config_binds_both_schemas(tmp_path):
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    import srl.config
    from srl.cli.main import build_rollout_cost
    from srl.cost.rollout import RolloutProgram

    directory = Path(srl.config.__file__).parent / "defaults"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        cfg = compose(config_name="simulate", overrides=["rollout_cost=program", "rollout_cost.parallelism.tp=2"])
    with pytest.raises(ValueError, match="artifact_path"):
        build_rollout_cost(cfg.rollout_cost)
    model, panel = fixture()
    for artifact in (assemble(model, [panel]), panel["prices"]):
        path = tmp_path / "program.json.gz"
        save(path, artifact)
        cfg.rollout_cost.artifact_path = str(path)
        cost = build_rollout_cost(cfg.rollout_cost)
        assert isinstance(cost, RolloutProgram), "The program config must select a rollout program."
        assert cost.parallelism.tp == 2, "The program must use the selected deployment."


@pytest.mark.parametrize("filename", ["program.json", "program.json.gz"])
def test_simulator_and_cli_use_the_same_frozen_program(tmp_path, filename):
    from types import SimpleNamespace

    from srl.cost.rollout import ROLLOUT_MODEL_REGISTRY

    program, item = fixture()
    artifact = assemble(program, [item])
    file = tmp_path / filename
    save(file, artifact)
    backend = ROLLOUT_MODEL_REGISTRY["program"]
    model = backend.from_artifact(file, SimpleNamespace(tp=2, dp=1, pp=1, cp=1))
    assert isinstance(model, ParameterizedRolloutProgram)
    steps = [dict(layout=[[13, 5, 1], [14, 6, 1]], dispatch=["FULL", 2])]
    inputs, output = tmp_path / "steps.json", tmp_path / "plan.json"
    save(inputs, steps)
    main(["plan", "--artifact", str(file), "--steps", str(inputs), "--out", str(output)])
    result = read(output)
    assert result["completion"] == "Complete"
    assert result["estimated_ms"] == model.plan(steps, engine_state="fresh")["estimated_ms"]
    with pytest.raises(ValueError, match="different deployment"):
        backend.from_artifact(file, SimpleNamespace(tp=2, dp=2, pp=1, cp=1))
    artifact["body"]["domain"]["config"] = "other"
    save(file, artifact)
    with pytest.raises(ValueError, match="Corrupt"):
        backend.from_artifact(file)


@pytest.mark.parametrize("program", [False, True])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_frozen_model_restores_rank_prices_and_independent_history(tmp_path, program, checkpoint):
    from srl.cost.rollout import RolloutProgram

    model, panel = fixture()
    path = tmp_path / "model.json"
    save(path, assemble(model, [panel]) if program else panel["prices"])
    original = RolloutProgram.from_artifact(path)
    original.prefill_attention = "mean_extent"
    requests = {str(r): [[13, 5, 1], [14, 6, 1]] for r in range(2)}
    expected = original.distributed_step(requests)
    restored = pickle.loads(pickle.dumps(original)) if checkpoint else deepcopy(original)
    assert restored.parallelism.tp == 2 and restored.prefill_attention == "mean_extent"
    assert restored.history.seen == original.history.seen == {"FULL/decode/2/2"}
    assert restored.distributed_step(requests) == expected
    restored.history.seen.clear()
    assert original.history.seen


def test_failed_price_publication_keeps_previous_record(tmp_path):
    file = tmp_path / "prices.json"
    save(file, {"valid": True})
    with pytest.raises(TypeError):
        save(file, {"bad": object()})
    assert read(file) == {"valid": True}
    assert list(tmp_path.iterdir()) == [file]


def test_compiled_replay_retains_rank_join_release_and_rollback():
    program, item = fixture()
    model = ParameterizedRolloutProgram(assemble(program, [item]))
    for kv in (13, 14, 29, 40, 100):
        bound = model.bind(layout(kv=kv))
        explicit, _, _ = bound.execution_graph("repeated")
        reference = GraphEvaluator(lambda _: None).evaluate(explicit)
        assert not reference.unpriced
        expected = bound.core.estimate(bound.x, regime="repeated")
        assert max(expected) == pytest.approx(reference.total_s * 1000)
        assert bound.estimate("repeated") == pytest.approx(expected)
    assert model.replays[0].schedules
    history = SubmissionHistory()
    requests = [(1, 13, 5, 1), (2, 14, 6, 1)]
    value, new = model.scheduled_time(requests, history)
    assert value == pytest.approx(max(model.bind(layout()).estimate("startup")) * 1e-3)
    assert not history.seen and new.seen == {layout().dispatch}
    with pytest.raises(MissingGraph):
        model.predict_layout(layout(3), history=history)
    assert not history.seen


@pytest.mark.parametrize(
    "damage", ["participant", "launch", "edge", "owner", "exit", "duplicate", "cycle", "collective"]
)
def test_structural_validation_fails_closed(damage):
    program, item = fixture()
    graph, labels = graph_and_labels(item)
    assert verify_regions(graph, labels, program.ranks)["nodes"] == 6
    if damage == "participant":
        graph["nodes"][4][1].pop()
        graph["release_slots"][4].pop()
    elif damage == "launch":
        graph["release_slots"][1][0] = [2, 2]
    elif damage == "edge":
        graph["nodes"][2][0] = []
    elif damage == "owner":
        labels[graph["nodes"][0][1][0][0]][3] = "unknown"
    elif damage == "exit":
        graph["ends"][1] = [4]
    elif damage == "duplicate":
        labels[graph["nodes"][5][1][0][0]][6] = [0, 1]
    elif damage == "cycle":
        graph["nodes"][0][0] = [0]
    elif damage == "collective":
        program.ranks[0][OWNER]["interface"]["collectives"] = []
    with pytest.raises(ValueError):
        verify_regions(graph, labels, program.ranks)


def test_joint_service_is_measured_before_reduction_across_samples():
    graph = {"nodes": [[[], [["a", [1]], ["b", [1]]]]]}
    observations = []
    for a, b in ((110, 10), (10, 110)):
        data = {("a", (1,)): [a], ("b", (1,)): [b]}
        joint_observations(graph, data)
        observations.append(data)
    assert [x["a", (1,)][0] for x in observations] == [10, 10]
    assert observations[0] == observations[1]


def test_projection_queue_deployment_and_extension(tmp_path):
    program, item = fixture()
    artifact = assemble(program, [item])
    queue = CalibrationQueue(artifact["body"]["domain"])
    shape = (16, 64, 8, "float16")
    issue = NeedCalibration("price", projection_requests([(1, shape), (0, shape), (1, shape)]))
    assert queue.add(layout(2), issue) == queue.add(layout(4), issue)
    assert queue.report()["requests"] == 4 and queue.report()["distinct"] == 2
    assert extend(artifact)["sha256"] == artifact["sha256"]
    save(tmp_path / "model.json", artifact)
    save(tmp_path / "input.json", [dict(layout=[[17, 5, 1], [35, 6, 1]])])
    result = main(
        [
            "plan",
            "--artifact",
            str(tmp_path / "model.json"),
            "--steps",
            str(tmp_path / "input.json"),
            "--inspect",
            "--out",
            str(tmp_path / "out.json"),
        ]
    )
    assert result["completion"] == "Complete"
    assert read(tmp_path / "out.json")["steps"][0]["channels"][0]["bytes"] == 64
    with pytest.raises(ValueError, match="Duplicate"):
        assemble(program, [item, item])
    with pytest.raises(ValueError, match="different|incompatible"):
        extend(artifact, projections=[dict(schema="unknown", body={})])
    artifact["body"]["domain"]["tp"] = 4
    with pytest.raises(ValueError, match="Corrupt"):
        ParameterizedRolloutProgram(artifact)


def test_independent_replay_anchors_keep_other_families_fixed(tmp_path):
    program, item = fixture()
    domain = item["prices"]["body"]["domain"]
    capture(tmp_path, domain, layout(), prompt="replay")
    for rank in range(2):
        save(tmp_path / "0" / f"times-rank{rank}.json", {"0": 0.2, "1": 0.04})
    with pytest.raises(ValueError, match="Duplicate"):
        independent_windows([tmp_path, tmp_path], domain)
    windows = independent_windows([tmp_path], domain)
    assert windows["prompts"] == ["replay"]
    entries = windows["runs"][layout().dispatch]
    assert entries[0]["steps"] == 1
    roots = []
    for index in range(3):
        root = tmp_path / str(index + 1)
        capture(root, domain, layout(), prompt=f"independent-{index}")
        for rank in range(2):
            path = root / "0" / f"steps-rank{rank}.json"
            step = read(path)["1"]
            save(path, {str(i): step for i in range(9)})
            save(root / "0" / f"times-rank{rank}.json", {str(i): 0.04 for i in range(9)})
        roots.append(root)
    early = assemble(program, [item], measurements=independent_windows(roots[:1], domain))["body"]["panels"][0]
    assert not early["replay"]
    assert early["replay_validation"][layout().dispatch]["decision"] == "insufficient_processes"
    windows = independent_windows(roots, domain)
    a = ParameterizedRolloutProgram(assemble(program, [item], measurements=windows))
    assert a.body["panels"][0]["replay"]
    validation = a.body["panels"][0]["replay_validation"][layout().dispatch]
    assert validation["decision"] == "refit" and len(validation["held_out_relative"]) == 3
    b = ParameterizedRolloutProgram(assemble(program, [item]))
    for holder in (a, b):
        bound = holder.bind(layout())
        assert bound.estimate("repeated") == pytest.approx(bound.core.estimate(layout().features, regime="repeated"))
    assert max(a.bind(layout()).estimate("repeated")) == pytest.approx(0.04, abs=1e-6)
    assert a.bind(layout()).estimate("repeated") != b.bind(layout()).estimate("repeated")
    assert a.panels[0].body["prices"] == b.panels[0].body["prices"]
    assert a.panels[0].body["submission"] == b.panels[0].body["submission"]

    # A published price may predate validation metadata. Only fresh evidence can revise it.
    frozen = assemble(program, [item], measurements=independent_windows(roots[:1], domain))
    old_panel = frozen["body"]["panels"][0]
    old_panel["replay"] = a.body["panels"][0]["replay"]
    old_panel.pop("replay_validation")
    frozen["sha256"] = digest(frozen["body"])
    assert extend(frozen) == frozen
    assert extend(frozen, replays=roots[:1]) == frozen
    two = extend(frozen, replays=roots[1:2])
    assert two["body"]["panels"][0]["replay"] == old_panel["replay"]
    assert extend(two, replays=roots[2:])["body"]["panels"] == a.body["panels"]


def test_replay_validation_rejects_a_worse_independent_process():
    from srl.cost.rollout.program.replay_pricing import _validate_replay

    clocks = [lambda f: 1 + 3 * f, lambda f: 2 + 4 * f, lambda f: 2 + 6 * f]
    factor, report = _validate_replay(clocks, [4, 6, 10], 1.0)
    assert factor is None and report["decision"] == "keep_panel"
    assert report["prior_relative"] == pytest.approx([0, 0, 0.2])
    factor, report = _validate_replay(clocks, [7, 10, 14], 1.0)
    assert factor == pytest.approx(2.0, abs=1e-5)
    assert max(report["held_out_relative"]) < 1e-5
    factor, report = _validate_replay([lambda _: 2] * 3, [1, 2, 3], 1.0)
    assert factor is None and report["decision"] == "fixed_path"


def test_replay_validation_prioritizes_the_worst_independent_process():
    from statistics import mean

    from srl.cost.rollout.program.replay_pricing import _validate_replay

    # The frequent mode is exact at the original price, but the faster mode is overestimated.
    windows = [1.0, 0.92, 1.0, 0.92, 1.0, 1.0]
    factor, report = _validate_replay([lambda f: f] * len(windows), windows, 1.0)
    assert mean(report["prior_relative"]) < mean(report["held_out_relative"])
    assert max(report["held_out_relative"]) < 0.05 < max(report["prior_relative"])
    assert report["decision"] == "refit"
    assert factor == pytest.approx(2 * 0.92 / 1.92, abs=1e-5)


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


def independent_interval():
    domain = dict(tp=1, config="toy", cuda="a", torch="b", ranks=[dict(rank=0, gpu="GPU", uuid="one")])
    fx = ModelProgram(
        [
            {
                OWNER: dict(
                    parents=[],
                    states=[],
                    operators=[["y", "linear"]],
                    tensor_edges={},
                    state_edges={},
                    interface=dict(interface(), collectives=[]),
                )
            }
        ]
    )
    launch = ["kernel", "local_linear", [32]]
    second = ["kernel", "activation", [32]]
    labels = [[0, "NONE", "compute", OWNER, [op], None, [0, i]] for i, op in enumerate((launch, second))]
    table = {digest(label)[:24]: label for label in labels}
    matrix, activation = table.keys()
    prices = {matrix: [], activation: []}
    bank = dict(variants={}, graphs={}, labels=table)
    guards = []
    offsets = {}
    for n in (3, 4, 5, 7, 8, 9):
        step = StepLayout.from_step(dict(layout=[[0, n, n]], dispatch=["NONE", n]))
        guards.append(describe(step))
        graph = dict(
            nodes=[[[], [[matrix, [n]]]], [[0], [[activation, [2 * n]]]]],
            ends=[[1]],
            release_slots=[[[0, 0]], [[1, 1]]],
            launch_kinds=[[2, 2]],
        )
        key = digest(graph)
        bank["graphs"][key] = graph
        bank["variants"][step.dispatch] = [[list(step.features[4:]), key]]
        prices[matrix].append([[n, n], n + 4.0])
        prices[activation].append([[n, 2 * n], n * 2.0])
        offsets[step.dispatch] = {key: [[0, 1.0]]}
    body = dict(
        domain=domain,
        bank=bank,
        prices=prices,
        calibration_prompts=["cal"],
        submission=dict(offsets_us=offsets),
        binding_version=2,
    )
    panel = dict(
        guards=guards,
        policy=[{}],
        widths=[1],
        prices=dict(body=body, sha256=digest(body), schema="workload.prices.v1"),
    )
    rows = [dict(shape=[n, 16, 8, "bfloat16"], launches=[[launch, n]], us=n + 4.0) for n in (5, 6, 7)]
    data = dict(deployment=digest(domain), tables=[dict(**domain["ranks"][0], cuda="a", torch="b", rows=rows)])
    probes = dict(body=data, sha256=digest(data), schema="workload.projections.v1")
    return fx, panel, probes


def test_admissions_cover_ordered_prefixes_without_summing_alternatives(tmp_path):
    lengths = [9, 13, 7, 11]
    prefixes = admission_prefixes(lengths)
    assert len(prefixes) == 15
    assert prefixes[1, 1, 2] == [(10, 9, 1), (13, 13, 1), (0, 7, 7), (0, 11, 11)]
    assert prefixes[2, 2][0] == (9, 9, 1)
    model, panel, _ = independent_interval()
    artifact = assemble(model, [panel])
    save(tmp_path / "model.json", artifact)
    save(tmp_path / "input.json", dict(prompt_tokens=lengths))
    report = main([
        "plan", "--artifact", str(tmp_path / "model.json"), "--admissions", str(tmp_path / "input.json"),
        "--out", str(tmp_path / "out.json"),
    ])
    assert report["paths"] == 8 and report["estimated_ms"] is None
    assert report["completion"] == "Incomplete"
    stages = {tuple(r["waves"]): r for r in report["steps"]}
    assert stages[1, 3]["dispatch"] == "NONE/mixed/32/4"
    assert stages[1, 1]["dispatch"] == "NONE/mixed/14/2"
    assert stages[1, 1, 2]["dispatch"] == "NONE/mixed/20/4"
    assert stages[1, 1]["regime"] == "first_dispatch"
    assert stages[1, 1, 2]["regime"] == "first_dispatch"
    assert stages[3,]["regime"] == "startup"
    jobs = report["calibration"]["admissions"]
    assert [1, 1, 2] in jobs["waves"] and jobs["minimum_generation_steps"] == 4
    assert jobs["prompt_tokens"] == lengths
    assert set(jobs["dispatches"]) == {v["dispatch"] for v in stages.values() if "tasks" in v}
    selected = ParameterizedRolloutProgram(artifact).plan_admissions(lengths, waves=[[1, 3], [1, 1, 2]])
    assert len(selected["steps"]) == 4 and selected["paths"] == 2


def test_admissions_limit_and_isolated_projections():
    with pytest.raises(ValueError, match="prefix limit"):
        admission_prefixes([5] * 32)
    assert len(admission_prefixes([5] * 32, [[1, 3, 28]])) == 3
    for bad in ([], [[1, 1]], [[0, 3]], [[3, 0]], [[1, -1, 3]], [[True, 2]]):
        with pytest.raises(ValueError):
            admission_prefixes([3, 4, 5], bad)
    model, panel, probes = independent_interval()
    artifact = assemble(model, [panel])
    gap = ParameterizedRolloutProgram(artifact).plan_admissions([6])
    assert gap["completion"] == "Incomplete"
    assert not gap["calibration"]["admissions"]["waves"]
    assert {task["kind"] for task in gap["calibration"]["tasks"]} == {"projection"}
    done = ParameterizedRolloutProgram(extend(artifact, projections=[probes])).plan_admissions([6])
    assert done["completion"] == "Complete" and done["steps"][0]["estimated_ms"] == pytest.approx(0.022)


def test_decode_rounds_between_arrivals_preserve_history_and_probe_inputs():
    lengths = [9, 13, 7, 11]
    prefixes = admission_prefixes(lengths, max_decode_gap=1)
    assert len(prefixes) == 53
    assert prefixes[1, 0] == [(9, 9, 1)]
    assert prefixes[1, 0, 3] == [(10, 9, 1), (0, 13, 13), (0, 7, 7), (0, 11, 11)]
    assert prefixes[1, 1, 0, 2] == [(11, 9, 1), (14, 13, 1), (0, 7, 7), (0, 11, 11)]
    assert set(admission_prefixes(lengths)) < set(prefixes)
    with pytest.raises(ValueError, match="prefix limit"):
        admission_prefixes(lengths, max_decode_gap=1, max_prefixes=52)
    with pytest.raises(ValueError):
        admission_prefixes(lengths, max_decode_gap=-1)
    with pytest.raises(ValueError):
        admission_prefixes(lengths, [[1, 3]], max_decode_gap=1)
    model, panel, _ = independent_interval()
    program = ParameterizedRolloutProgram(assemble(model, [panel]))
    report = program.plan_admissions(lengths, max_decode_gap=1)
    assert report["paths"] == 27 and report["estimated_ms"] is None
    waves = [[1, 3], [1, 0, 0, 3]]
    selected = program.plan_admissions(lengths, waves=waves)
    stages = {tuple(r["waves"]): r for r in selected["steps"]}
    assert stages[1, 0]["regime"] == "first_dispatch"
    assert stages[1, 0, 0]["regime"] == "repeated"
    assert stages[1, 3]["regime"] == stages[1, 0, 0, 3]["regime"] == "first_dispatch"
    tasks = selected["calibration"]
    assert sorted(tasks["admissions"]["waves"]) == sorted(waves)
    assert tasks["admissions"]["minimum_generation_steps"] == 4
    inputs = [c["independent_inputs"] for c in tasks["contexts"] if c["dispatch"] == "NONE/mixed/32/4"]
    assert sorted(x["waves"] for x in inputs) == sorted(waves)


def test_separate_startup_probe_adds_only_missing_releases(tmp_path):
    model, panel, _ = independent_interval()
    body = panel["prices"]["body"]
    dispatch = "NONE/prefill/3/1"
    key = body["bank"]["variants"][dispatch][0][1]
    body["submission"].update(
        lifecycle="paired", prompts=["cal"], compilation=[],
        price_states={dispatch: {"repeated": "repeated"}},
        regimes_us={dispatch: {key: {"repeated": [[[0, 1]]]}}},
    )
    panel["prices"]["sha256"] = digest(body)
    initial = assemble(model, [panel])
    report = ParameterizedRolloutProgram(initial).plan_admissions([3])
    job = report["calibration"]["admissions"]
    assert not job["waves"] and job["startups"] == [dict(dispatch=dispatch, waves=[[1]])]
    for stage, delay in (("initial", 200), ("primed", 100)):
        root = tmp_path / stage
        calls = []
        for i in range(2):
            calls.append(dict(api="chat", cycle=i, folder=str(i), requests=[dict(prompt_digest="cold")]))
            save(root / str(i) / "steps-rank0.json", {"0": dict(layout=[[0, 3, 3]], dispatch=["NONE", 3])})
            save(root / str(i) / "submissions-rank0.json", {"0": [[2, 0], [2, delay]]})
            events = ["jit"] if stage == "initial" and i == 0 else []
            save(root / str(i) / "compilation-rank0.json", dict(monitored=True, events={"0": events}))
        save(root / "workload.json", dict(
            schema="workload.capture.v1", domain=body["domain"], calls=calls, sampled=False,
            submission_probe=True, submission_pass=stage,
        ))
    save(tmp_path / "original.json", initial)
    result = main([
        "extend", "--artifact", str(tmp_path / "original.json"), "--startups", str(tmp_path),
        "--out", str(tmp_path / "merged.json"),
    ])
    program = ParameterizedRolloutProgram(result)
    assert program.body["calibration_prompts"] == ["cal", "cold"]
    assert program.panels[0].body["prices"] == body["prices"]
    assert program.panels[0].body["submission"]["offsets_us"] == body["submission"]["offsets_us"]
    for state, delay in (("initial", 206), ("fresh", 106), ("warm", 13)):
        step = program.plan_admissions([3], engine_state=state)["steps"][0]
        assert step["estimated_ms"] == pytest.approx(delay / 1000)
        if state == "initial":
            assert step["submission"] == "jit_initial_startup"
    with pytest.raises(ValueError, match="already has"):
        extend(result, startups=[tmp_path])
    record = read(tmp_path / "primed/workload.json")
    save(tmp_path / "primed/workload.json", dict(record, calibration_waves=[[1]]))
    with pytest.raises(ValueError, match="paired passes"):
        extend(initial, startups=[tmp_path])
    save(tmp_path / "primed/workload.json", record)
    save(tmp_path / "primed/0/submissions-rank0.json", {"0": [[1, 0], [2, 50]]})
    with pytest.raises(ValueError, match="Launch mismatch"):
        extend(initial, startups=[tmp_path])
    assert ParameterizedRolloutProgram(initial).plan_admissions([3]) == report


def test_unresolved_first_wave_consumes_only_its_own_startup():
    model, panel, _ = independent_interval()
    panel.pop("policy")
    graph = ParameterizedRolloutProgram(assemble(model, [panel]))
    graph.dispatches["mixed", 2, 5].add(("NONE", 5))
    steps = graph.plan_admissions([6, 4])["steps"]
    assert next(r for r in steps if r["waves"] == [1, 1])["regime"] == "first_dispatch"
    assert graph.history.seen == set()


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
    model, panel, _ = independent_interval()
    cost = ParameterizedRolloutProgram(assemble(model, [panel]), allow_approximation=True)
    source = cost.panels[0]
    key = source.bank["variants"]["NONE/prefill/8/1"][0][1]
    graph = source.graphs[key]
    pid = graph["nodes"][0][1][0][0]
    if damage == "price":
        del source.body["prices"][pid]
    elif damage == "coordinate":
        source.body["prices"][pid] = [v for v in source.body["prices"][pid] if v[0][0] != 8]
    elif damage == "probe":
        cost.projections[0, (10, 16, 8, "bfloat16")] = {"launches": [[["kernel", "new_tile", [32]], 10]]}
    elif damage == "cadence":
        del source.body["submission"]["offsets_us"]["NONE/prefill/8/1"]
    elif damage == "edge":
        graph["nodes"][1][0] = []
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


def _program_fleet(cost, backend):
    from srl.component.rollout.backend import build_rollout_fleet
    from srl.simulator import SimConfig

    if backend == "cpp":
        pytest.importorskip("srl._engine_cpp")
    cfg = SimConfig(n_instances=2, token_budget=64, kv_blocks=32)
    engines, request, selected = build_rollout_fleet(cfg, cost, backend)
    assert selected == backend and all(e.tp == cost.parallelism.tp for e in engines)
    return engines, request


@pytest.mark.parametrize("backend", ["native", "cpp"])
def test_sparse_rollout_undo_keeps_approximations_local(backend):
    model, panel, _ = independent_interval()
    cost = ParameterizedRolloutProgram(assemble(model, [panel]), allow_approximation=True)
    (engine, sibling), request = _program_fleet(pickle.loads(pickle.dumps(cost)), backend)
    assert engine.add_request(request(rid=1, prompt_len=10, target_len=2, v_traj=0), t=0.0)
    value = engine.advance_one_event(0).t
    assert engine._step_history.approximated == {"NONE/prefill/10/1"}
    engine.undo_last_event()
    assert not engine._step_history.approximated and not sibling._step_history.approximated
    assert engine.advance_one_event(0).t == value
    engine.commit_last_event()
    assert engine._step_history.approximated and not sibling._step_history.approximated


@pytest.mark.parametrize("backend", ["native", "cpp"])
def test_no_history_mutation_on_unpriced_engine_event(backend):
    model, panel, probes = independent_interval()
    cost = ParameterizedRolloutProgram(assemble(model, [panel], projections=[probes]))
    (engine, _), request = _program_fleet(cost, backend)
    req = request(rid=1, prompt_len=6, target_len=2, v_traj=0)
    assert engine.add_request(req, t=0.0)
    event = engine.advance_one_event(0)
    assert event.t == pytest.approx(0.022e-3)
    engine.undo_last_event()
    assert engine.t_local == 0 and not engine._step_history.seen and not req.prefilled
    retry = engine.advance_one_event(0)
    assert (retry.t, retry.kind) == (event.t, event.kind)
    engine.commit_last_event()
    state = engine._step_history.seen.copy()
    with pytest.raises(MissingGraph):
        engine.advance_one_event(0)
    assert req.generated == 0 and engine._step_history.seen == state and not engine.has_speculation


def _prefill_prices(*, startup):
    _, panel, _ = independent_interval()
    artifact = panel["prices"]
    body = artifact["body"]
    body["dispatches"] = {"prefill/1/4": [["NONE", 4]]}
    key = "NONE/prefill/4/1"
    graph = next(iter(body["submission"]["offsets_us"][key]))
    regimes = {"repeated": [[[0.0, 1.0]]]}
    if startup:
        regimes["startup"] = [[[200.0, 201.0]]]
    body["submission"].update(lifecycle="paired", regimes_us={key: {graph: regimes}})
    artifact["sha256"] = digest(body)
    return WorkloadPrices(artifact)


@pytest.mark.parametrize("backend", ["native", "cpp"])
def test_price_panel_undo_and_sibling_instances_keep_startup(backend):
    cost = _prefill_prices(startup=True)
    engines, request = _program_fleet(cost, backend)
    for rid, engine in enumerate(engines, 1):
        assert engine.add_request(request(rid=rid, prompt_len=4, target_len=2, v_traj=0), t=0.0)
        event = engine.advance_one_event(0)
        assert event.t == pytest.approx(216e-6)
        engine.undo_last_event()
        retry = engine.advance_one_event(0)
        assert (retry.t, retry.kind) == (event.t, event.kind)
        engine.commit_last_event()
        assert engine._step_history.seen == {"NONE/prefill/4/1"}
        assert not cost.history.seen


def test_missing_startup_cannot_be_bypassed_by_another_price_query():
    cost = _prefill_prices(startup=False)
    for _ in range(2):
        with pytest.raises(MissingPrice, match="startup"):
            cost.distributed_step({"0": [[0, 4, 4]]})
        with pytest.raises(MissingPrice, match="startup"):
            cost.step_time(4, 16, 0, 1, 4, 8, 1)
    assert not cost.history.seen


def test_missing_context_recommends_waves_without_forging_kv_or_request_ids():
    rows = [[33, 32, 1], [26, 26, 1], [0, 42, 42], [0, 16, 16]]
    step = StepLayout.from_step(dict(layout=rows, request_ids=["a", "b", "c", "d"], dispatch=["NONE", 60]), 2)
    queue = CalibrationQueue({"tp": 2})
    for _ in range(2):
        queue.add(step, MissingGraph("physical implementation"))
    info = queue.report()
    assert info["distinct"] == 1 and len(info["contexts"]) == 1
    suggestion = info["contexts"][0]["independent_inputs"]
    assert suggestion["waves"] == [1, 1, 2]
    assert suggestion["prompt_tokens"] == [32, 26, 42, 16]
    assert suggestion["minimum_generation_steps"] == 3
    partial = StepLayout.from_step(dict(layout=[[5, 12, 3]], dispatch=["NONE", 3]), 2)
    queue.add(partial, MissingGraph("chunked"))
    assert queue.report()["contexts"][-1]["independent_inputs"] is None


def router_interval():
    model, panel, probes = independent_interval()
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
