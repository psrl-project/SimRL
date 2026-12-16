from types import SimpleNamespace

import pytest
from rollout_program_fixtures import compile_bank

from srl.cost.graph.evidence import digest, save
from srl.cost.rollout.program.adapter import RolloutProgram
from srl.cost.rollout.program.capture import features
from srl.cost.rollout.program.coverage import MissingPrice
from srl.cost.rollout.program.lower.physical import physical_graph
from srl.cost.rollout.program.pricing import WorkloadPrices
from srl.cost.rollout.program.validation import score


def price_artifact(*, raw=False):
    ranks = [{"rank": r, "has_experts": False} for r in range(2)]
    domain = {"config": "model", "tp": 2, "ranks": ranks}
    labels = {k: [r, "FULL", "attention", "fx/0/a", [["kernel", k, [32]]]] for r, k in enumerate("ab")}
    graph = {"nodes": [[[], [["a", [1]]]], [[], [["b", [1]]]]], "ends": [[0], [1]]}
    bank = {"variants": {"FULL/decode/2/2": [[[2, 20, 12], "graph"]]}, "graphs": {"graph": graph}, "labels": labels}
    prices = {k: [[[2, 2, "decode", 2, 20, 12, 1], 100], [[2, 2, "decode", 2, 40, 24, 1], 140]] for k in labels}
    body = dict(
        domain=domain,
        bank=bank if raw else compile_bank(bank),
        prices=prices,
        calibration_prompts=["calibration"],
        outside_ms_per_step={"chat": 0.2},
        dispatches={"decode/2/2": [["FULL", 2]]},
    )
    return dict(schema="workload.prices.v4", sha256=digest(body), body=body)


def test_eos_trajectory_and_missing_without_target_durations(tmp_path):
    artifact = price_artifact()
    target = {
        "schema": "workload.capture.v1",
        "domain": artifact["body"]["domain"],
        "sampled": False,
        "calls": [{"folder": "0", "api": "chat", "requests": [{"prompt_digest": "holdout"}]}],
    }
    save(tmp_path / "workload.json", target)
    layout = [[11, 5, 1], [15, 7, 1]]
    for rank in range(2):
        save(
            tmp_path / "0" / f"steps-rank{rank}.json",
            {"3": {"layout": layout, "dispatch": ["FULL", 2], "sample": False}},
        )
    result = score(artifact, tmp_path)["calls"][0]
    assert result["covered"] == 1 and 0.3 < result["predicted_wall_ms"] < 0.34
    for rank in range(2):
        save(
            tmp_path / "0" / f"steps-rank{rank}.json",
            {"3": {"layout": layout, "dispatch": ["NONE", 2], "sample": False}},
        )
        save(tmp_path / "0" / f"times-rank{rank}.json", {"3": 99.0})
    save(tmp_path / "0" / "wall.json", {"elapsed_ms": 200.0})
    result = score(artifact, tmp_path, verify=True)["calls"][0]
    assert result["covered"] == 0 and result["missing"] and result["predicted_wall_ms"] is None
    status = result["by_dispatch"]["NONE/decode/2/2"]
    assert status["missing_graph_steps"] == 1 and "missing_price_steps" not in status
    target["calls"][0]["requests"][0]["prompt_digest"] = "calibration"
    save(tmp_path / "workload.json", target)
    with pytest.raises(ValueError, match="disjoint"):
        score(artifact, tmp_path, verify=True)


def test_workload_pricing_via_simulator(tmp_path):
    artifact = price_artifact()
    dest = tmp_path / "prices.json"
    save(dest, artifact)
    model = RolloutProgram.from_artifact(dest, SimpleNamespace(tp=2, dp=1, pp=1, cp=1))
    layout = [[11, 5, 1], [15, 7, 1]]
    ms, ranks = model.distributed_step({"0": layout, "1": layout})
    assert 0.1 < ms < 0.14 and len(ranks) == 2 and 0.0001 < model.step_time(2, 0, 28, 2) < 0.00014
    with pytest.raises(MissingPrice):
        model.distributed_step({"0": layout, "1": layout}, dispatch=["NONE", 2])
    with pytest.raises(ValueError, match="different deployment"):
        RolloutProgram.from_artifact(dest, SimpleNamespace(tp=4, dp=1, pp=1, cp=1))


def test_program_fleet_uses_artifact_tp_and_discrete_lookahead(tmp_path):
    from srl.component.rollout.backend import build_rollout_fleet
    from srl.simulator import SimConfig

    dest = tmp_path / "prices.json"
    save(dest, price_artifact())
    model = RolloutProgram.from_artifact(dest)
    engines, _, backend = build_rollout_fleet(SimConfig(n_instances=2), model, "native")
    assert backend == "native" and [e.tp for e in engines] == [2, 2]
    assert model.decode_steps_within(2, 28, 1e-6) == 0
    assert model.decode_segment_time(2, 28, 2) > 0
    assert not model.history.seen


def test_collective_join_keeps_rank_dependencies_and_graph_cost_independent_of_duration():
    def packet(owner, busy, parents, channel=None):
        return dict(
            owner=owner,
            launches=[(0, "cudaGraphLaunch")],
            busy=busy,
            start=0,
            end=busy,
            parents=parents,
            channel=channel,
            signatures=[["kernel", "symbol", [1, 1, 1], [32, 1, 1]]],
            lane=0,
        )

    plans = [[packet("fx/0/a", r + 1, []), packet("fx/0/reduce", 7, [0], [[0, 1], 0, "allreduce"])] for r in range(2)]
    x = features(dict(layout=[[6, 4, 1]], dispatch=["FULL", 1]))
    defs = {r: {"fx/0/a": dict(operators=[("x", "linear")]), "fx/0/reduce": dict(operators=[])} for r in range(2)}
    graph, labels, cost = physical_graph(x, plans, defs)
    assert graph["nodes"][-1][0] == [0, 1] and len(graph["nodes"][-1][1]) == 2
    assert len(cost) == len(labels) == 4
    plans[1][0]["busy"] *= 100
    assert physical_graph(x, plans, defs)[0] == graph


def test_real_kv_work_from_mixed_layout_and_unknown_node_prices():
    x = features(dict(layout=[[6, 10, 3], [15, 4, 1]], dispatch=["PIECEWISE", 8]))
    assert x == ("PIECEWISE", "mixed", 8, 2, 4, 40, 16, 1)
    a = price_artifact()
    a["body"]["prices"].clear()
    a["sha256"] = digest(a["body"])
    with pytest.raises(MissingPrice) as exc:
        WorkloadPrices(a).estimate(("FULL", "decode", 2, 2, 2, 20, 12))
    assert len(exc.value.args) == 2


def test_common_cli_loads_workload_prices(tmp_path):
    from srl.cost.graph.evidence import read
    from srl.cost.rollout.program.cli import main

    prices, requests, out = [tmp_path / p for p in ("prices.json", "requests.json", "out.json")]
    save(prices, price_artifact())
    save(requests, {str(r): [[15, 5, 1], [11, 5, 1]] for r in range(2)})
    main(["predict", "--requests", str(requests), "--artifact", str(prices), "--out", str(out)])
    assert 0.1 < read(out)["predicted_ms"] < 0.14


@pytest.mark.parametrize("required", [0, 1, 2, 3])
def test_automatic_workload_run_collects_structure_only_when_needed(monkeypatch, tmp_path, required):
    from srl.cost.rollout.program import cli, validation

    invocations = []

    def run_child(command, check):
        assert check
        invocations.append(command)

    def evaluate(prices, root, witness=None, verify=False, *, engine_state):
        assert verify and engine_state == "fresh"
        remaining = len(witness or []) < required
        return {
            "calls": [
                {
                    "missing": {"ambiguous implementation": 1} if remaining else {},
                    "by_dispatch": {
                        "PIECEWISE/prefill/80/1": {"ambiguous_implementation_steps": int(remaining)},
                        "NONE/prefill/32/1": {"missing_graph_steps": 1},
                        "FULL/decode/4/4": {"missing_price_steps": 1},
                    },
                }
            ]
        }

    monkeypatch.setattr(cli.subprocess, "run", run_child)
    monkeypatch.setattr(validation, "score", evaluate)
    path = tmp_path / "prices.json"
    save(path, price_artifact())
    out = tmp_path / "audit"
    result = cli.run_workload(
        [
            "--artifact",
            str(path),
            "--out",
            str(out),
            "--checkpoint",
            "model",
            "--dataset",
            "data",
            "--tp",
            "2",
            "--batch-size",
            "4",
            "--count",
            "4",
        ]
    )
    assert len(invocations) == 1 + min(required, 2) and "--sample-kernels" not in invocations[0]
    assert all(
        cmd[-3:] == ["--sample-kernels", "--sample-dispatch", "PIECEWISE/prefill/80/1"] for cmd in invocations[1:]
    )
    assert bool(result["calls"][0]["missing"]) == (required > 2)
    assert (out / "direct.json").exists()


def test_same_binary_in_two_projections_keeps_separate_prices():
    p = dict(
        owner="fx/0/a",
        launches=[(0, "cudaGraphLaunch")],
        busy=3,
        start=0,
        end=3,
        parents=[],
        channel=None,
        signatures=[["kernel", "same_binary", [2, 32, 1], [128, 1, 1]]],
        lane=0,
    )
    graph, labels, _ = physical_graph(
        ("PIECEWISE", "prefill", 80, 1, 76, 2926, 76),
        [[p, dict(p, parents=[0], busy=7, start=3, end=10)]],
        {0: {"fx/0/a": dict(operators=[("x", "linear")])}},
    )
    assert len(labels) == 2 and graph["nodes"][0][1][0][0] != graph["nodes"][1][1][0][0]


def test_submission_schedule_joins_all_ranks_and_shares_replay():
    from srl.cost.graph.evaluator import GraphEvaluator
    from srl.cost.rollout.program.submission import rank_binding

    graph = {
        "nodes": [[[], [["a", [1]]]], [[0], [["c", [1]], ["d", [1]]]], [[1], [["b", [1]]]]],
        "ends": [[2], [1]],
        "launch_kinds": [[1, 2], [2]],
        "release_slots": [[[0, 0]], [[0, 0], [0, 0]], [[1, 1]]],
    }
    artifact = price_artifact(raw=True)
    body = artifact["body"]
    bank = body["bank"]
    bank["graphs"]["graph"] = graph
    bank["labels"] = {k: [r, "FULL", "compute", "fx/part"] for k, r in (("a", 0), ("b", 0), ("c", 0), ("d", 1))}
    for pid in ("c", "d"):
        bank["labels"][pid].extend([[], [[0, 1], "allreduce"]])
    body["prices"] = {k: [[[2, 2, "decode", 1], 10.0]] for k in "abcd"}
    body["submission"] = {"offsets_us": {"FULL/decode/2/2": {"graph": [[3.0, 42.0], [24.0]]}}}
    body["bank"] = compile_bank(body["bank"])
    artifact["sha256"] = digest(body)
    model = WorkloadPrices(artifact)
    x = ("FULL", "decode", 2, 2, 2, 20, 12)
    assert model.estimate(x) == pytest.approx([0.052, 0.034])
    physical, entries, exits = model.execution_graph(x)
    result = GraphEvaluator(lambda _: None).evaluate(physical)
    assert result.total_s == pytest.approx(0.000052)
    assert "submit/1/0" in entries[1] and exits[1] == ["core/1"]
    assert rank_binding(
        [
            {"launches": [(0, "cudaGraphLaunch")], "signatures": [["kernel"]]},
            {"launches": [(0, "cudaGraphLaunch"), (1, "cuLaunchKernel")], "signatures": [["kernel"]]},
        ]
    ) == ([1, 2], [[0, 0], [0, 1]])


def test_submission_calibration_matches_replay_and_rejects_changed_launches(tmp_path):
    from srl.cost.rollout.program.submission import calibrate

    domain = {"tp": 1}
    save(
        tmp_path / "workload.json",
        dict(
            schema="workload.capture.v1",
            calls=[dict(folder="0", requests=[dict(prompt_digest="cal")])],
            sampled=False,
            submission_probe=True,
            domain=domain,
        ),
    )
    step = dict(layout=[[6, 4, 1]], dispatch=["PIECEWISE", 1])
    save(tmp_path / "0/steps-rank0.json", {"0": step, "1": step})
    table = dict(
        variants={"PIECEWISE/decode/1/1": [[[1, 7, 7], "g"]]},
        rows={"g": ["binding", []]},
        bindings={"binding": dict(metadata=dict(launch_kinds=[[1, 2]]))},
    )
    path = tmp_path / "0/submissions-rank0.json"
    save(path, {"0": [[1, 2], [2, 20]], "1": [[1, 4], [2, 30]]})
    assert calibrate([tmp_path], table, domain)["offsets_us"]["PIECEWISE/decode/1/1"]["g"] == [[3, 25]]
    save(path, {"0": [[2, 2], [1, 20]], "1": [[1, 4], [2, 30]]})
    with pytest.raises(ValueError, match="Launch mismatch"):
        calibrate([tmp_path], table, domain)


def test_routed_whole_workload_splits_experts_and_preserves_collective_price():
    artifact = price_artifact(raw=True)
    body = artifact["body"]
    body["domain"].update(ep=True, ranks=[dict(rank=r, members=[0, 1], has_experts=True) for r in (0, 1)])

    def profile(counts):
        return {str(r): {"layer": {"counts": counts, "tokens": 2, "top_k": 1, "local": [r]}} for r in (0, 1)}

    left, right = profile([2, 0]), profile([0, 2])
    labels = {pid: [r, "FULL", "compute", "fx/a", [], None, [0, 0], "layer"] for pid, r in (("a", 0), ("b", 1))}
    labels.update({pid: [r, "FULL", "comm", "fx/c", [], [[0, 1], "allreduce"]] for pid, r in (("c", 0), ("d", 1))})
    body["bank"].update(
        labels=labels,
        graphs={
            "graph": {
                "nodes": [[[], [["a", [1]]]], [[], [["b", [1]]]], [[0, 1], [["c", [1]], ["d", [1]]]]],
                "ends": [[2], [2]],
            }
        },
        experts={
            "profiles": {"L": left, "R": right},
            "scenarios": {"FULL/decode/2/2": [[[2, 20, 12], "graph", "L"], [[2, 20, 12], "graph", "R"]]},
            "prices": {
                "a": [
                    [[2, 2, "decode", 1], "L", 100],
                    [[2, 2, "decode", 1], "R", 3],
                    [[2, 2, "mixed", 1], "L", 900],
                    [[2, 1, "decode", 1], "R", 800],
                ],
                "b": [[[2, 2, "decode", 1], "L", 3], [[2, 2, "decode", 1], "R", 180]],
            },
        },
    )
    body["prices"] = {k: [[[2, 2, "decode", 1], v]] for k, v in dict(a=40, b=60, c=10, d=10).items()}
    body["bank"] = compile_bank(body["bank"])
    artifact["sha256"] = digest(body)
    model = WorkloadPrices(artifact)
    shape = ("FULL", "decode", 2, 2, 2, 20, 12)
    assert model.estimate(shape, routes=left) == pytest.approx([0.110, 0.110])
    assert model.estimate(shape, routes=right) == pytest.approx([0.190, 0.190])
    assert model.estimate(shape) == pytest.approx([0.1015, 0.1015])
    calls = model.calibrated_load.cache_info().misses
    assert model.estimate(shape, routes=left) == pytest.approx([0.110, 0.110])
    assert model.calibrated_load.cache_info().misses == calls
    bad = profile([2, 0])
    bad["1"]["layer"]["counts"] = [1, 1]
    with pytest.raises(ValueError, match="disagree"):
        model.estimate(shape,routes=bad)


def test_nearest_expert_price_preserves_multiplicity_and_equidistant_profiles():
    from srl.cost.rollout.program.routing import nearest_price

    groups = {(2, 0): [7, 9, 11], (0, 2): [100], (4, 4): [200]}
    assert nearest_price((2, 0), groups) == 9
    assert nearest_price((1, 1), groups) == 10
