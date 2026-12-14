import pytest

from srl.cost.rollout.program.submission import SubmissionHistory


def test_history_is_engine_local_and_observable_before_forward():
    history = SubmissionHistory()
    assert [history.advance(s) for s in ["a", "a", "b", "a"]] == [
        "startup",
        "repeated",
        "first_dispatch",
        "repeated",
    ]
    assert SubmissionHistory().advance("a") == "startup"


def test_route_prior_holds_out_whole_steps_and_conserves_expert_assignments():
    from srl.cost.training.megatron.program.layout import StepLayout
    from srl.cost.training.megatron.program.routing import Routing
    from srl.cost.training.megatron.route_prior import RoutePrior

    table = {
        "ranks": [
            {
                "mesh": {"tp": [0], "ep": [0]},
                "layers": [{"index": 0, "experts": [0, 1], "total_experts": 2, "top_k": 1}],
            }
        ],
        "steps": [],
    }
    inputs = []
    for token in range(2):
        batch = {"token_rows": 4, "attention_lengths": [4], "token_histogram": {str(token): 4}}
        layout = {"microbatches": [batch]}
        inputs.append([layout])
        table["steps"].extend([[{"layout": layout, "routes": [{"0": [4 * int(token == i) for i in range(2)]}]}]] * 3)
    prior = RoutePrior(table)
    for i, target in enumerate(inputs):
        counts = prior.predict(target, 0)[0]["0"]
        costs, exchanges, method = Routing(table).forecast(StepLayout(tuple(target)), 0)
        assert method == "histogram"
        assert counts.index(max(counts)) == i
        assert float(exchanges[0, 0].sum()) == pytest.approx(4)
        assert costs[0, 0] == pytest.approx(1)
        assert RoutePrior(dict(table, route_prior=prior.freeze())).predict(target, 0)[0]["0"] == pytest.approx(counts)
        assert counts[i] > 3.9
        assert sum(counts) == pytest.approx(4)


def test_submission_scenarios_respect_independent_rank_pairing():
    from srl.cost.rollout.program.capture import bucket
    from srl.cost.rollout.program.pricing import WorkloadPrices

    x = ("NONE", "prefill", 2, 2, 2, 4, 1)
    graph = {
        "nodes": [([], [("a", [])]), ([], [("b", [])])],
        "ends": [[0], [1]],
        "release_slots": [[(0, 0)], [(0, 0)]],
    }
    values = {("a", ()): 1000, ("b", ()): 1000}
    model = WorkloadPrices.__new__(WorkloadPrices)
    model.labels = {"a": (0,), "b": (1,)}
    model.graph_keys = {id(graph): "g"}
    model._priced_nodes = lambda *args: (graph, values)
    scenarios = [[[0], [5000]], [[4000], [0]]]
    model.body = {
        "submission": {
            "regimes_us": {bucket(x): {"g": {"startup": scenarios}}},
            "offsets_us": {bucket(x): {"g": [[2000], [2500]]}},
        }
    }
    assert model.submission_scenarios(x, "startup") == [6, 5]
    assert model.estimate(x, regime="startup") == [5, 1]
    assert model.estimate(x, regime="repeated") == [3, 3.5]


def test_route_observer_does_not_count_recompute_as_new_tokens():
    torch = pytest.importorskip("torch")
    from srl.profiler.adapters.megatron.capture_hooks import DecoderCapture

    probe = DecoderCapture.__new__(DecoderCapture)
    probe.active, probe.phase_name, probe.routes = True, "forward", {}
    observe = probe._route_hook(3)
    initial = torch.tensor([[True, False], [False, True]])
    observe(None, (), (None, initial))
    probe.phase_name = "backward"
    observe(None, (), (None, ~initial))
    assert torch.equal(probe.routes[3], initial)
    probe.phase_name = "forward"
    with pytest.raises(ValueError, match="routing map"):
        observe(None, (), (None, initial.float()))


def test_independent_windows_follow_schedule_and_restore_collectives(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import torch.distributed as dist

    from srl.cost.graph.evidence import read
    from srl.cost.training.megatron.program.blocks import validate_sample
    from srl.profiler.adapters.megatron import window_capture

    class Stamp:
        def elapsed_time(self, other):
            return 1.0

    monkeypatch.setattr(window_capture, "_event", Stamp)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(dist, "all_gather", lambda *args: "issued")
    original = dist.all_gather
    probe = window_capture.StepWindowCapture(tmp_path, 0)
    try:
        probe.begin(0, {"replica": 0})
        for _ in range(2):
            for phase in ("forward", "backward"):
                probe.phase(phase)
                probe.phase("sync")
        assert dist.all_gather([], None) == "issued"
        probe.phase("optimizer")
        probe.phase("sync")
        with pytest.raises(ValueError, match="all_gather"):
            dist.all_gather([], None)
        probe.end()
    finally:
        probe.close()
    assert dist.all_gather is original
    sample = read(tmp_path / "windows-0.json")["steps"]
    validate_sample(sample, 1, 2)
    with pytest.raises(ValueError, match="rank"):
        validate_sample(sample, 2, 2)
    sample[0]["windows"].pop(2)
    with pytest.raises(ValueError, match="Missing"):
        validate_sample(sample, 1, 2)
