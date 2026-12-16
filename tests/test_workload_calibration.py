import subprocess
from pathlib import Path

import pytest
from rollout_program_fixtures import compile_bank

from srl.cost.graph.evidence import digest, read, save
from srl.cost.rollout.program.capture import bucket, features, wall_time_ms
from srl.cost.rollout.program.coverage import AmbiguousImplementation, MissingGraph, MissingPrice
from srl.cost.rollout.program.layout import StepLayout
from srl.cost.rollout.program.lower.bind import Anchor, _cadence
from srl.cost.rollout.program.lower.physical import physical_graph
from srl.cost.rollout.program.pricing import WorkloadPrices
from srl.cost.rollout.program.submission import SubmissionHistory, calibrate, select_non_jit_samples
from srl.profiler.adapters.vllm.workload_calibration import collect_passes, validate_passes
from srl.profiler.adapters.vllm.workload_capture import admission_plan, batches, engine_options, parser


@pytest.mark.parametrize("elapsed_ms", [0, -1, float("nan"), float("inf")])
def test_wall_time_requires_a_positive_finite_measurement(elapsed_ms):
    with pytest.raises(ValueError, match="elapsed_ms"):
        wall_time_ms(dict(elapsed_ms=elapsed_ms))


def test_calibration_can_leave_a_live_decode_round_between_arrivals(tmp_path):
    path = tmp_path / "waves.json"
    waves = [[1, 0, 3], [1, 0, 0, 1, 2]]
    save(path, waves)
    assert admission_plan(path, 8, 4) == waves
    for bad in ([[0, 4]], [[4, 0]], [[1, -1, 4]], [[1, False, 3]], [[0]]):
        save(path, bad)
        with pytest.raises(ValueError, match="partition"):
            admission_plan(path, 4, 4)


def prices(bank, submission=None):
    body = dict(
        bank=compile_bank(bank),
        prices={pid: [[[1, 1, "prefill", 1], 4]] for pid in bank["labels"]},
        domain={"tp": 1},
    )
    if submission:
        body["submission"] = submission
    return WorkloadPrices(dict(schema="workload.prices.v4", body=body, sha256=digest(body)))


def capture(block, symbol="triton_poi_fused_0", owner="fx/0/a", lane=0):
    x = features(dict(layout=[[0, 1, 1]], dispatch=["NONE", 1]))
    packet = dict(
        owner=owner,
        lane=lane,
        parents=[],
        channel=None,
        launches=[(0, "cudaLaunchKernel")],
        signatures=[["kernel", symbol, [512 // block, 1, 1], [block, 1, 1]]],
    )
    graph, labels, _ = physical_graph(x, [[packet]], {0: {owner: {"operators": [["x", "linear"]]}}}, pricing=False)
    return x, graph, labels


def pair(**kw):
    x, a, first = capture(128)
    _, b, second = capture(256, **kw)
    bank = dict(
        variants={bucket(x): [[[1, 1, 1], "a"], [[1, 1, 1], "b"], [[1, 1, 1], "b"]]},
        graphs={"a": a, "b": b},
        labels={**first, **second},
    )
    return x, bank


@pytest.mark.parametrize(("mode", "padded"), [("NONE", 10), ("FULL", 16)])
def test_freeze_preserves_request_count_and_phase_before_pooling(tmp_path, monkeypatch, mode, padded):
    from srl.cost.rollout.program import calibration

    domain = dict(tp=1, ranks=[dict(rank=0, has_experts=False)])
    definitions = {0: {"fx/a": dict(operators=[("out", "attention")])}}

    def shape(*lengths, decode=False):
        layout = [[0, q, q] for q in lengths]
        if decode:
            layout[-1] = [1, 1, 1]
        return features(dict(layout=layout, dispatch=[mode, padded]))

    a, b, mixed = shape(4, 3, 3), shape(4, 4, 1, 1), shape(4, 4, 1, 1, decode=True)
    assert a[4:] == b[4:] == (10, 22, 4)
    partial = features(dict(layout=[[0, 4, 4], [0, 3, 3], [0, 5, 3]], dispatch=[mode, padded]))
    assert bucket(partial) == bucket(a) and partial == (*a, 2)

    def observe(root, consume, routes):
        for x, attention, logits in [(a, 8, 3), (b, 40, 3), (a, 12, 3), (mixed, 40, 8), (partial, 10, 1)]:
            plan = [
                dict(
                    owner=owner,
                    busy=us,
                    parents=[0] if i else [],
                    lane=0,
                    channel=None,
                    launches=[(i, "cudaLaunchKernel")],
                    signatures=[("kernel", "opaque", (1,), (32,))],
                )
                for i, (owner, us) in enumerate([("fx/a", attention), ("runner/aten::mm", logits)])
            ]
            consume(x, [plan], definitions, None)
        return []

    monkeypatch.setattr(calibration, "observe", observe)
    monkeypatch.setattr(calibration, "inventory", lambda p: dict(calls=[], domain=domain, sampled=p.name == "kernels"))
    panel = calibration.freeze(tmp_path / "kernels", tmp_path / "clean")
    save(tmp_path / "prices.json", panel)
    for data in (panel, read(tmp_path / "prices.json")):
        model = WorkloadPrices(data)
        assert len(model.rows) == 1
        for x in (a, partial):
            model.prepare(x, "repeated")
        estimates = [model.estimate(x, regime="repeated")[0] for x in (a, b, mixed, partial)]
        assert estimates == pytest.approx([0.013, 0.043, 0.048, 0.011])


def test_independent_exits_round_trip_in_physical_index_order():
    # D is submitted before C, but C depends on the first ready branch.
    owners = ["fx/A", "fx/B", "fx/D", "fx/C"]
    plan = [
        dict(
            owner=owner, lane=lane, parents=parents, channel=None,
            launches=[(0, "cudaGraphLaunch")], signatures=[["kernel", "mm", [1], [32]]],
        )
        for owner, lane, parents in zip(owners, [0, 1, 1, 0], [[], [], [1], [0]], strict=True)
    ]
    x = features(dict(layout=[[8, 4, 1]], dispatch=["FULL", 1]))
    graph, labels, _ = physical_graph(x, [plan], [{name: {} for name in owners}], pricing=False)
    key = digest(graph)
    model = prices(dict(variants={bucket(x): [[list(x[4:]), key]]}, graphs={key: graph}, labels=labels))
    restored = model.rows[key]
    assert graph["ends"] == restored["ends"] == [[2, 3]]
    assert digest(dict(restored, nodes=list(restored["nodes"]))) == key


def test_retiling_keeps_whole_graph_and_price_identity():
    x, bank = pair()
    model = prices(bank)
    assert len(model.labels) == 2
    assert model.contract("a") == model.contract("b")
    graph = model.rows["b"]
    key = graph["nodes"][0][1][0][0]
    model.body["prices"][key][0][1] = 13
    assert model.estimate(x) == [0.013]
    assert model.estimate((*x[:-1], 5)) == [0.013]
    bank["variants"][bucket(x)].reverse()
    assert model._priced_nodes(x)[0] == graph
    model.body["prices"].pop(key)
    model.quote.cache_clear()
    with pytest.raises(MissingPrice):
        model.estimate(x)


def test_partial_witness_only_resolves_the_observed_context():
    x, bank = pair(symbol="other")
    key = bucket(x)
    bank["variants"][key] = [[[1, 20, 20], "a"], [[1, 24, 24], "b"]]
    model = prices(bank)
    witness = {"variants": {key: [[[1, 22, 22], "a"]]}}

    def implementation(context):
        step = features(dict(layout=[[context - 1, context, 1]], dispatch=["NONE", 1]))
        return model._priced_nodes(step, witness)[0].key

    assert implementation(22) == "a"
    with pytest.raises(AmbiguousImplementation):
        implementation(23)
    assert implementation(24) == "b"


@pytest.mark.parametrize("kw", [dict(symbol="other"), dict(lane=1), dict(owner="fx/0/b")])
def test_incompatible_implementation_is_not_a_tiling_change(kw):
    x, bank = pair(**kw)
    if "symbol" in kw:
        with pytest.raises(MissingPrice, match="ambiguous") as error:
            prices(bank).estimate(x)
        assert not isinstance(error.value, MissingGraph), "Price ambiguity must not request a new graph."
    else:
        with pytest.raises(MissingGraph, match="Conflicting public dependencies"):
            prices(bank)


@pytest.mark.parametrize("field", ["release_slots", "ends", "launch_kinds", "expert_transfers"])
def test_dependencies_remain_part_of_the_contract(field):
    x, bank = pair()
    bank["graphs"]["b"][field] = []
    if field == "expert_transfers":
        with pytest.raises(MissingPrice, match="ambiguous") as error:
            prices(bank).estimate(x)
        assert not isinstance(error.value, MissingGraph), "Price ambiguity must not request a new graph."
    else:
        with pytest.raises(ValueError):
            prices(bank)


def record(path, stage, offsets, *, late=False, monitored=True):
    calls = []
    for i, t in enumerate(offsets):
        call = dict(folder=str(i), cycle=i, requests=[dict(prompt_digest="cal")], api="chat")
        calls.append(call)
        folder = path / str(i)
        save(folder / "steps-rank0.json", {"0": dict(layout=[[0, 1, 1]], dispatch=["NONE", 1])})
        save(folder / "submissions-rank0.json", {"0": [[2, t]]})
        event = i == 0 and stage == "initial" or i == 1 and late
        evidence = dict(monitored=monitored, events={"0": [dict(backend="Triton")] if event else []})
        save(folder / "compilation-rank0.json", evidence)
    save(
        path / "workload.json",
        dict(
            schema="workload.capture.v1",
            calls=calls,
            submission_pass=stage,
            domain=dict(tp=1),
            sampled=False,
            submission_probe=True,
        ),
    )


def test_paired_lifecycle_never_blends_jit_and_warm_samples(tmp_path):
    x, bank = pair()
    initial, primed = tmp_path / "initial", tmp_path / "primed"
    record(initial, "initial", [1500, 900], late=True)
    record(primed, "primed", [200, 30])
    table = calibrate([initial, primed], compile_bank(bank), dict(tp=1))
    model = prices(bank, table)
    assert table["price_states"][bucket(x)]["initial_startup"] == "jit_initial_startup"
    assert table["samples_per_rank"][bucket(x)]["a"] == [1]
    assert model.estimate(x, regime="initial_startup") == [1.504]
    assert model.estimate(x, regime="startup") == [0.204]
    assert model.estimate(x, regime="repeated") == [0.034]
    with pytest.raises(MissingPrice, match="first_dispatch"):
        model.estimate(x, regime="first_dispatch")
    with pytest.raises(MissingPrice, match="engine state"):
        model.estimate(x)
    assert SubmissionHistory("warm").advance("a") == "repeated"
    history = SubmissionHistory("initial")
    assert [history.advance(k) for k in "aba"] == ["initial_startup", "initial_first_dispatch", "repeated"]


def test_non_jit_selection_uses_clean_calibration_without_rescaling(tmp_path):
    x, bank = pair()
    a, b = tmp_path / "initial", tmp_path / "primed"
    record(a, "initial", [100, 20])
    record(b, "primed", [300, 20])
    save(tmp_path / "0/steps-rank0.json", read(a / "0/steps-rank0.json"))
    save(tmp_path / "0/times-rank0.json", {"0": 0.108})
    clean = dict(domain=dict(tp=1), calls=[dict(folder="0")])
    table = calibrate([a, b], compile_bank(bank), clean["domain"])
    assert select_non_jit_samples(prices(bank, table), tmp_path, clean) == {}
    save(a / "0/compilation-rank0.json", dict(monitored=True, events={"0": []}))
    table = calibrate([a, b], compile_bank(bank), clean["domain"])
    table["selection"] = select_non_jit_samples(prices(bank, table), tmp_path, clean)
    model = prices(bank, table)
    assert model.estimate(x, regime="startup") == [0.104]
    assert model.submission_scenarios(x, "startup") == [0.304, 0.104]
    assert model.estimate(x, regime="repeated") == [0.024]


@pytest.mark.parametrize(
    ("condition", "expected"),
    [("matching", 0.024), ("outlier", 0.104), ("different_layout", 0.104), ("late_jit", 0.104)],
)
def test_first_use_probe_stall_requires_consistent_joint_evidence(tmp_path, condition, expected):
    x, bank = pair()
    bank["scope"] = [bucket(x)]
    a, b = tmp_path / "initial", tmp_path / "primed"
    record(a, "initial", [100, 200 if condition == "outlier" else 20], late=condition == "late_jit")
    record(b, "primed", [110, 22])
    for root in (a, b):
        folder = root / "0"
        first = dict(layout=[[0, 2, 2]], dispatch=["NONE", 2])
        save(folder / "steps-rank0.json", {"-1": first, **read(folder / "steps-rank0.json")})
        save(folder / "submissions-rank0.json", {"-1": [[2, 5]], **read(folder / "submissions-rank0.json")})
        save(folder / "compilation-rank0.json", dict(monitored=True, events={"-1": [], "0": []}))
    save(tmp_path / "0/steps-rank0.json", read(a / "0/steps-rank0.json"))
    save(tmp_path / "0/times-rank0.json", {"-1": 0.03, "0": 0.035})
    clean = dict(domain=dict(tp=1), calls=[dict(folder="0")])
    table = calibrate([a, b], compile_bank(bank), clean["domain"])
    if condition == "different_layout":
        table["compilation"][-1]["layout_hash"] = digest([[1, 2, 1]])
    table["selection"] = select_non_jit_samples(prices(bank, table), tmp_path, clean)
    model = prices(bank, table)
    assert model.estimate(x, regime="first_dispatch") == [expected]
    assert model.estimate(x, regime="initial_first_dispatch") == [0.104]


@pytest.mark.parametrize("condition", ["consistent", "cold", "late", "short", "mixed", "noisy", "layout"])
def test_jit_first_use_needs_two_incompatible_probes_and_stable_repeats(tmp_path, condition):
    x, bank = pair()
    bank["scope"] = [bucket(x)]
    a, b = tmp_path / "initial", tmp_path / "primed"
    for root, stage, first_us in ((a, "initial", 100), (b, "primed", 110)):
        repeats = [20] if condition == "short" else [20, 20]
        if condition == "noisy" and root == b:
            repeats[-1] = 30
        record(root, stage, [first_us, *repeats], late=condition == "late" and root == a)
        folder = root / "0"
        earlier = dict(layout=[[0, 2, 2]], dispatch=["NONE", 2])
        save(folder / "steps-rank0.json", {"-1": earlier, **read(folder / "steps-rank0.json")})
        save(folder / "submissions-rank0.json", {"-1": [[2, 5]], **read(folder / "submissions-rank0.json")})
        jit = [] if condition == "mixed" and root == a else [dict(backend="Triton")]
        save(folder / "compilation-rank0.json", dict(monitored=True, events={"-1": [], "0": jit}))
    save(tmp_path / "0/steps-rank0.json", read(a / "0/steps-rank0.json"))
    save(tmp_path / "0/times-rank0.json", {"-1": 0.03, "0": 0.105 if condition == "cold" else 0.0243})
    clean = dict(domain=dict(tp=1), calls=[dict(folder="0")])
    table = calibrate([a, b], compile_bank(bank), clean["domain"])
    if condition == "layout":
        table["compilation"][-1]["layout_hash"] = digest([[1, 2, 1]])
    table["selection"] = select_non_jit_samples(prices(bank, table), tmp_path, clean)
    model = prices(bank, table)
    assert model.estimate(x, regime="first_dispatch") == [0.024 if condition == "consistent" else 0.114]
    assert model.estimate(x, regime="initial_first_dispatch") == [0.104]
    assert model.estimate((*x[:-1], 5), regime="first_dispatch") == [0.114]
    assert table["price_states"][bucket(x)]["first_dispatch"] == "jit_first_dispatch"
    if condition == "consistent":
        assert sorted(model.submission_scenarios(x, "first_dispatch")) == [0.024] * 4 + [0.104, 0.114]
        layout = StepLayout.from_step(read(a / "0/steps-rank0.json")["0"])
        graph, values = model._priced_nodes(x)
        anchors = [Anchor(layout, model, graph, values, source) for source in ("left", "right")]
        cadence = _cadence(anchors, layout, "generated")
        assert cadence["calibration_states"]["first_dispatch"] == {"jit_first_dispatch": 2}
        offsets = cadence["regimes_us"][bucket(x)]["generated"]
        assert offsets["first_dispatch"] == offsets["repeated"]
    else:
        assert not table["selection"]


def test_pair_rejects_unmonitored_and_incomplete_runs(tmp_path):
    _, bank = pair()
    a, b = tmp_path / "a", tmp_path / "b"
    record(a, "initial", [100, 20])
    with pytest.raises(ValueError, match="Pair"):
        calibrate([a], compile_bank(bank), dict(tp=1))
    record(b, "primed", [100, 20], monitored=False)
    with pytest.raises(ValueError, match="active JIT monitor"):
        calibrate([a, b], compile_bank(bank), dict(tp=1))
    record(b, "primed", [100, 20])
    save(b / "1/compilation-rank0.json", dict(monitored=True, events={}))
    with pytest.raises(ValueError, match="compilation evidence"):
        calibrate([a, b], compile_bank(bank), dict(tp=1))


@pytest.mark.parametrize("experts", [False, True])
def test_fresh_processes_and_calibration_roles(monkeypatch, tmp_path, experts):
    runs = []

    def launch(command, *, check, stdout, stderr):
        args = parser().parse_args(command[3:])
        assert engine_options(args) == {"max_num_batched_tokens": 4096}
        runs.append(args.out.name)
        assert args.greedy and check and stderr is subprocess.STDOUT
        assert args.sample_kernels + args.sample_routes + bool(args.submission_probe) <= 1
        data = dict(
            schema="workload.capture.v1",
            calls=[dict(api="chat", requests=[dict(prompt_digest="cal")])] * args.rounds,
            domain=dict(ranks=[dict(has_experts=experts)]),
            sampled=args.sample_kernels,
            sampled_routes=args.sample_routes,
            seed=args.seed,
            submission_probe=bool(args.submission_probe),
            submission_pass=args.submission_pass,
            sampling=dict(temperature=0),
        )
        save(args.out / "workload.json", data)

    monkeypatch.setattr(subprocess, "run", launch)
    root = tmp_path / "prices"
    args = "--checkpoint ckpt --dataset cal --count 1 --tp 1 --batch-size 1 --max-num-batched-tokens 4096".split()
    collect_passes(root, Path("probe.so"), args, 2, kernel_runs=2)
    assert runs == ["initial", "primed", "clean"] + (["routes"] if experts else []) + ["kernels-1", "kernels"]
    kernels, routes = validate_passes(root)
    assert kernels == [root / "kernels", root / "kernels-1"]
    assert routes == ([root / "routes"] if experts else [])
    path = root / "kernels/workload.json"
    save(path, dict(read(path), submission_probe=True))
    with pytest.raises(ValueError, match="instrumentation"):
        validate_passes(root)
    runs.clear()
    collect_passes(tmp_path / "cold", Path("probe.so"), args, 2, startup_only=True)
    assert runs == ["initial", "primed"]


def test_no_prefix_reuse_between_rounds():
    class Engine:
        def reset_prefix_cache(self):
            return False

    args = parser().parse_args("--checkpoint c --dataset d --count 1 --tp 1 --batch-size 1 --out o --rounds 2".split())
    with pytest.raises(RuntimeError, match="reset"):
        list(batches(Engine(), ["prompt"], args))


def test_replay_fit_preserves_communication_and_non_replay_work():
    from srl.cost.rollout.program.replay_pricing import apply_replay, fit_scale, replay_keys

    labels = {
        "a": [0, "FULL", "compute", "fx/0/a"],
        "b": [0, "FULL", "comm", "fx/0/b"],
        "c": [0, "FULL", "compute", "fx/0/c"],
        "d": [0, "FULL", "logits", "runner/logits"],
    }
    graph = dict(
        nodes=[[[], [[k, [1]]]] for k in labels],
        release_slots=[[[0, 0]], [[0, 0]], [[1, 1]], [[0, 0]]],
        launch_kinds=[[1, 2]],
    )
    keys = replay_keys(graph, labels)
    assert keys == {("a", (1,))}
    fit = fit_scale(lambda factor: 1 + factor * 4, [3, 3, 6])
    assert fit["center_ms"] == 4
    assert fit["factor"] == pytest.approx(0.75, abs=1e-5)
    values = {(k, (1,)): 4 for k in labels}
    apply_replay(values, keys, fit["factor"])
    assert list(values.values()) == pytest.approx([3, 4, 4, 4], abs=1e-5)
    with pytest.raises(ValueError, match="fixed critical path"):
        fit_scale(lambda factor: 7 + factor, [3, 6])


def test_replay_windows_exclude_sampled_and_startup_steps(tmp_path):
    from srl.cost.rollout.program.replay_pricing import process_windows

    save(tmp_path / "workload.json", dict(schema="workload.capture.v1", calls=[dict(folder="0")], domain=dict(tp=2)))
    for r in range(2):
        steps = {str(i): dict(layout=[[i + 5, 4, 1]], dispatch=["FULL", 1], sample=i == 1) for i in range(3)}
        save(tmp_path / "0" / f"steps-rank{r}.json", steps)
        save(tmp_path / "0" / f"times-rank{r}.json", {"0": 50, "1": 80, "2": 2 + r})
    assert list(process_windows(tmp_path)["FULL/decode/1/1"].values()) == [3]
