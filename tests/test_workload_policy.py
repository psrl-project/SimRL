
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
    from rollout_program_fixtures import compile_bank

    from srl.cost.rollout.program.lower.bank import load_orders, load_rows

    model.labels = {pid: [r, "NONE", "compute", "fx/part"] for r, pid in enumerate("ab")}
    bank = compile_bank(dict(labels=model.labels, graphs={"g": graph}))
    load_orders(model.templates, bank["graphs"])
    graph = load_rows(model.templates, bank)["g"]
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
