"""Rollout program contracts, simulator integration and rollback."""

import pickle
from copy import deepcopy

import pytest
from rollout_program_fixtures import OWNER, capture, fixture, graph_and_labels, independent_interval, interface, layout

from srl.cost.graph import GraphEvaluator
from srl.cost.graph.evidence import digest, read, save
from srl.cost.graph.semantic.bind import Binding
from srl.cost.rollout.program.calibration import joint_observations
from srl.cost.rollout.program.cli import main
from srl.cost.rollout.program.coverage import (
    CalibrationQueue,
    MissingGraph,
    MissingPrice,
    NeedCalibration,
    projection_requests,
)
from srl.cost.rollout.program.fit import assemble, extend
from srl.cost.rollout.program.interfaces import bind_interface, token_dimension
from srl.cost.rollout.program.layout import RankLayout, StepLayout
from srl.cost.rollout.program.lower.regions import verify_regions
from srl.cost.rollout.program.pricing import WorkloadPrices
from srl.cost.rollout.program.runtime import ParameterizedRolloutProgram
from srl.cost.rollout.program.step import RequestSpan, StepBatch
from srl.cost.rollout.program.submission import SubmissionHistory
from srl.cost.rollout.program.validation import score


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
    assert x.features == ("PIECEWISE", "mixed", 8, 2, 6, 37, 12, 1)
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
    gaps = result["calls"][0]["by_dispatch"][layout(3).dispatch]
    assert gaps["missing_price_steps"] == 2 and "missing_graph_steps" not in gaps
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
    assert bound.replay is model.replay and model.replay is not None
    history = SubmissionHistory()
    requests = [(1, 13, 5, 1), (2, 14, 6, 1)]
    value, new = model.scheduled_time(requests, history)
    assert value == pytest.approx(max(model.bind(layout()).estimate("startup")) * 1e-3)
    assert not history.seen and new.seen == {layout().dispatch}
    with pytest.raises(NeedCalibration) as missing:
        model.predict_layout(layout(3), history=history)
    assert not isinstance(missing.value, MissingGraph), "An unsupported width must request prices only."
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
    with pytest.raises(NeedCalibration) as missing:
        engine.advance_one_event(0)
    assert [task["kind"] for task in missing.value.tasks] == ["price"]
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
