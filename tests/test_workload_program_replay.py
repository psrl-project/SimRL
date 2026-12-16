"""Independent native replay support and active-width rebinding."""

from copy import deepcopy

import pytest
from rollout_program_fixtures import OWNER, capture, compile_bank, fixture, graph_and_labels, layout

from srl.cost.graph.evidence import digest, read, save
from srl.cost.rollout.program.coverage import (
    MissingPrice,
    NeedCalibration,
    projection_requests,
)
from srl.cost.rollout.program.fit import assemble, describe, extend
from srl.cost.rollout.program.layout import StepLayout
from srl.cost.rollout.program.replay_pricing import independent_windows
from srl.cost.rollout.program.runtime import ParameterizedRolloutProgram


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


def _decode_group(n, *, context=16, padded=8):
    return StepLayout.from_step(dict(layout=[[context, 5, 1] for _ in range(n)], dispatch=["FULL", padded]), 2)


def _padded_program(*, switch=False, outlier=None, submission=True):
    program, item = fixture()
    template, labels = graph_and_labels(item)
    body = item["prices"]["body"]
    body["domain"]["ranks"] = [dict(rank=r, gpu="unit", uuid=str(r)) for r in range(2)]
    body["domain"].update(cuda="12", torch="2")
    body["bank"] = dict(labels=labels, variants={}, graphs={})
    body["submission"] = dict(offsets_us={})
    widths = [3, 4, 6, 8]
    if outlier == 2:
        widths.insert(0, 2)
    item.update(guards=[], widths=widths)
    for key, label in labels.items():
        if label[2] == "attention":
            body["prices"][key] = [
                [[8, n, "decode", n, n * size, size, 1], cost] for n in widths for size, cost in [(17, 10), (50, 40)]
            ]
        else:
            body["prices"][key] = [[[8, n, "decode", 1], body["prices"][key][0][1]] for n in widths]
    for n in widths:
        graph = deepcopy(template)
        desc = [
            1,
            "FULL",
            "logits",
            "runner/aten::mm",
            [["kernel", "other" if switch and n == 8 else "mm", [32]]],
            None,
            [0, 0],
        ]
        pid = digest(desc)[:24]
        labels[pid] = desc
        graph["nodes"][-1][1][0] = [pid, [n]]
        body["prices"].setdefault(pid, []).append([[8, n, "decode", n, n], 500 if n == outlier else 3])
        shape = _decode_group(n)
        item["guards"].append(describe(shape))
        key = digest(graph)
        body["bank"]["graphs"][key] = graph
        body["bank"]["variants"][shape.dispatch] = [[list(shape.features[4:]), key]]
        body["submission"]["offsets_us"][shape.dispatch] = {key: [[0], [2, 20]]}
    if not submission:
        del body["submission"]
    body["bank"] = compile_bank(body["bank"])
    item["prices"]["sha256"] = digest(body)
    return assemble(program, [item])


@pytest.mark.parametrize("native", [False, True])
def test_context_interpolation_is_scoped_to_the_measured_dispatch(native):
    if native:
        pytest.importorskip("srl._engine_cpp")
    artifact = _padded_program()
    panel = artifact["body"]["panels"][0]["prices"]
    body = panel["body"]
    for pid, label in body["bank"]["labels"].items():
        if label[2] == "attention":
            for sample in body["prices"][pid]:
                sample[1] = 10 if sample[0][1] == 6 else 100
            body["prices"][pid].extend(
                [[[8, 6, "mixed", 6, 192, 32, 1], 500], [[9, 6, "decode", 6, 192, 32, 1], 600]]
            )
    panel["sha256"] = digest(body)
    artifact["sha256"] = digest(artifact["body"])
    model = ParameterizedRolloutProgram(artifact)
    model.preload()
    step = model.bind(_decode_group(6, context=31))
    assert max(step.core.estimate(step.x, regime="repeated")) == pytest.approx(0.030)
    assert max(step.estimate("repeated", cpp_replay=native)) == pytest.approx(0.030)


def test_generated_price_evidence_is_per_width_and_shares_the_order(tmp_path):
    from srl.cost.rollout.program.validation import score

    artifact = _padded_program()
    capture(tmp_path, artifact["body"]["domain"], _decode_group(5))
    steps = {str(n): describe(_decode_group(n))["ranks"][0] for n in (5, 7)}
    for rank in range(2):
        save(tmp_path / "0" / f"steps-rank{rank}.json", steps)
    report = score(artifact, tmp_path)
    assert report["completion"] == "Complete"
    evidence = report["generated"]
    assert len(evidence) == 2
    assert set(evidence) == {row["price_row"] for row in evidence.values()}
    assert len({row["graph"] for row in evidence.values()}) == 1


def test_padded_replay_binds_output_width_and_reprices_kv_without_lowering(monkeypatch):
    from srl.cost.graph.operators import OperatorGraph
    from srl.cost.rollout.program.lower.topology import ScheduleTemplates

    model = ParameterizedRolloutProgram(_padded_program())
    model.preload()
    assert set(model.body["graphs"]) == {"FULL"}
    assert set(model.body["graphs"]["FULL"]) == {"0", "1"}, "Expected one FULL program per rank."

    def forbidden(*args, **kwargs):
        pytest.fail("An unobserved decode width attempted to rebuild the schedule.")

    monkeypatch.setattr(ScheduleTemplates, "resolve", forbidden)
    monkeypatch.setattr(OperatorGraph, "build", forbidden)
    first = model.bind(_decode_group(5))
    second = model.bind(_decode_group(5, context=49))
    assert first.core is second.core and first.replay is second.replay
    assert first.estimate("repeated") != second.estimate("repeated")
    assert model._interpolate.cache_info().misses == 1
    for step in (first, second):
        assert step.estimate("repeated") == pytest.approx(step.core.estimate(step.x, regime="repeated"))
        graph, _ = step.core._priced_nodes(step.x)
        assert graph["nodes"][-1][1][0][1] == [5]
        assert step.evidence("repeated")["topology"] == model.bind(_decode_group(8)).evidence("repeated")["topology"]
    with pytest.raises(MissingPrice):
        model.bind(_decode_group(2))
    with pytest.raises(MissingPrice):
        model.bind(_decode_group(5, padded=16))


@pytest.mark.parametrize("bad", [-5, float("nan"), float("inf")])
def test_replay_checks_raw_context_prices_only_in_the_selected_dispatch(bad):
    artifact = _padded_program(submission=False)
    panel = artifact["body"]["panels"][0]["prices"]
    body = panel["body"]
    pid = next(k for k, label in body["bank"]["labels"].items() if label[2] == "attention")
    sample = next(s for s in body["prices"][pid] if s[0][1] == 6 and s[0][-2] == 50)
    sample[1] = bad
    panel["sha256"] = digest(body)
    artifact["sha256"] = digest(artifact["body"])
    model = ParameterizedRolloutProgram(artifact)
    assert min(model.bind(_decode_group(4)).estimate("repeated")) > 0
    with pytest.raises(ValueError, match="Invalid operator price"):
        model.preload()


def test_holdout_uses_the_selected_panels_context():
    artifact = _padded_program()
    target = _decode_group(5)
    expected = ParameterizedRolloutProgram(artifact).bind(target).estimate("repeated")
    panels = artifact["body"]["panels"]
    other = deepcopy(panels[0])
    other["guards"][1] = describe(_decode_group(4, context=49))
    panels.append(other)
    artifact["sha256"] = digest(artifact["body"])
    assert ParameterizedRolloutProgram(artifact).bind(target).estimate("repeated") == pytest.approx(expected)


def test_replay_validates_only_the_local_interval():
    target = _decode_group(5)
    expected = ParameterizedRolloutProgram(_padded_program()).bind(target).estimate("repeated")
    remote = ParameterizedRolloutProgram(_padded_program(outlier=2))
    assert remote.bind(target).estimate("repeated") == pytest.approx(expected)
    with pytest.raises(NeedCalibration, match="Unstable"):
        ParameterizedRolloutProgram(_padded_program(outlier=4)).bind(target)


def test_padded_replay_needs_a_matching_output_probe_if_implementation_changed():
    artifact = _padded_program(switch=True)
    target = _decode_group(7)
    with pytest.raises(NeedCalibration) as err:
        ParameterizedRolloutProgram(artifact).bind(target)
    assert err.value.tasks[0]["owner"] == "runner/aten::mm"
    table = dict(rank=1, gpu="unit", uuid="1", cuda="12", torch="2", rows=[])
    body = dict(deployment=digest(artifact["body"]["domain"]), tables=[table])

    def probed():
        probe = dict(schema="workload.projections.v1", body=body, sha256=digest(body))
        return ParameterizedRolloutProgram(extend(artifact, projections=[probe]))

    for n in (3, 4, 6, 8, 7):
        if n == 7:
            with pytest.raises(NeedCalibration) as error:
                probed().bind(target)
            assert error.value.tasks == projection_requests([(1, (7, 32, 8, "bfloat16"))])
        signature = ["kernel", "other" if n == 8 else "mm", [32]]
        table["rows"].append(dict(shape=[n, 32, 8, "bfloat16"], us=4.5, launches=[[signature, n]]))
    step = probed().bind(target)
    assert step.evidence("repeated")["lowering"]["prices"]["output_projection"] == 1
    graph, values = step.core._priced_nodes(step.x)
    pid, grid = graph["nodes"][-1][1][0]
    assert values[pid, tuple(grid)] == 4.5
    table["rows"][0]["launches"][0][1] += 1
    with pytest.raises(NeedCalibration):
        probed().bind(target)


def test_padded_replay_requests_a_candidate_from_fx_but_does_not_assume_tied_weights():
    artifact = _padded_program(switch=True)
    info = artifact["body"]["fx"][1][OWNER]
    info["operators"].append(["emb", "embedding"])
    info["tensor_edges"]["emb"] = ["indices", "vocab"]
    interface = info["interface"]
    interface["inputs"].append("vocab")
    interface["tensors"].update(vocab=[["bfloat16", ["64", "8"]]], emb=[["bfloat16", ["s7", "8"]]])
    artifact["sha256"] = digest(artifact["body"])
    model = ParameterizedRolloutProgram(artifact)
    target = _decode_group(7)
    with pytest.raises(NeedCalibration) as exc:
        model.bind(target)
    assert exc.value.tasks == projection_requests([(1, (n, 64, 8, "bfloat16")) for n in (3, 4, 6, 7, 8)])
    model.projections[1, (3, 64, 8, "bfloat16")] = dict(launches=[[["kernel", "different", [32]], 3]])
    with pytest.raises(NeedCalibration) as mismatch:
        model.bind(target)
    assert mismatch.value.tasks[0]["kind"] == "implementation"


def test_preload_executes_operator_quotes_without_launch_or_target_reread(monkeypatch):
    model, panel = fixture()
    p = ParameterizedRolloutProgram(assemble(model, [panel]))
    bound = p.bind(layout())
    reference = bound.estimate("startup")
    snapshot = p.preload()
    assert snapshot["topologies"] == 1 and snapshot["prepared"] > 0
    assert p.preload() == snapshot
    state = "repeated"
    before = bound.core.estimate(bound.x, regime=state)
    assert p.decode_coverage([2, 3])["tasks"][0]["active"] == 3
    assert not p.history.seen
    bound.core.prepare(bound.x, "startup")

    def unexpected(*args, **kwargs):
        pytest.fail("A preloaded operator should not consult physical prices.")

    monkeypatch.setattr(bound.core, "_priced_nodes", unexpected)
    assert bound.core.estimate(bound.x, regime=state) == before
    assert bound.estimate("startup") == reference
    assert bound.evidence("startup")["guard"] == "observed_layout"


@pytest.mark.parametrize("submission", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_new_widths_bind_prices_without_compiling_a_schedule(monkeypatch, submission, native):
    from srl.cost.rollout.program import replay_schedule

    model = ParameterizedRolloutProgram(_padded_program(submission=submission))
    model.preload()
    schedule = model.replay
    assert schedule is not None

    def forbidden(*args, **kwargs):
        pytest.fail("A new width compiled another execution schedule.")

    if native:
        cpp = pytest.importorskip("srl._engine_cpp")
        monkeypatch.setattr(cpp, "_ReplayPlan", forbidden)

    monkeypatch.setattr(replay_schedule, "_compile", forbidden)
    for n in (5, 7, 4):
        for kv in (13, 41):
            bound = model.bind(_decode_group(n, context=kv))
            expected = bound.core.estimate(bound.x, regime="repeated")
            assert bound.replay is schedule, "An active width replaced the deployment schedule."
            assert ("submission" in bound.core.body) is submission, "The timing policy was silently changed."
            actual = bound.estimate("repeated", cpp_replay=native)
            assert actual == pytest.approx(expected), "Price binding changed the result."
