"""The online path only consumes a pinned, calibrated execution library."""

import json
import pickle
from copy import deepcopy

import pytest
from rollout_program_fixtures import fixture, layout
from training_pipeline_fixtures import _program, _rows

from srl.cost.catalog import GraphCatalog
from srl.cost.catalog.cli import main
from srl.cost.graph.evidence import digest, read, save
from srl.cost.rollout.program.coverage import NeedCalibration
from srl.cost.rollout.program.fit import assemble
from srl.cost.rollout.program.guards import DispatchGuards
from srl.cost.rollout.program.layout import RankLayout, StepLayout
from srl.cost.rollout.program.lower.topology import ScheduleTemplates
from srl.cost.training.base import TrainingWorkload
from srl.cost.training.megatron.program import runtime


def _sources(root):
    train = _program(root)
    train.save(root / "train.json.gz")
    semantics, panel = fixture()
    save(root / "roll.json", assemble(semantics, [panel]))
    return {"train": root / "train.json.gz", "roll": root / "roll.json"}


def test_load_without_source_programs_or_lowering(tmp_path, monkeypatch):
    sources = _sources(tmp_path)
    path = tmp_path / "catalog"
    published = GraphCatalog.publish(path, sources)
    for p in sources.values():
        p.rename(p.with_suffix(".offline"))

    def forbidden(*args, **kwargs):
        pytest.fail("A stored template may not be reconstructed from a calibration run.")

    monkeypatch.setattr(runtime, "lower_unit", forbidden)
    monkeypatch.setattr(ScheduleTemplates, "resolve", forbidden)
    catalog = GraphCatalog(path)
    report = catalog.preload()
    assert report["version"] == published.version
    assert report["fragments"] > 1
    steps = [dict(layout=layout().ranks[0].rows)]
    first = catalog.search(["roll"], steps)
    assert first["ranked"] == ["roll"]
    assert catalog.search(["roll"], steps) == first
    assert catalog.search(["train"], TrainingWorkload((12, 12), 1))["ranked"] == ["train"]
    with pytest.raises(ValueError, match="same model"):
        catalog.search(["train", "roll"], steps)
    with pytest.raises(ValueError, match="resolve"):
        catalog.search(["roll"], [dict(steps[0], dispatch=["FULL", 2])])
    a, b = (catalog.for_simulation("roll") for _ in range(2))
    a.history.advance("decode")
    assert not b.history.seen and not catalog.program("roll").history.seen
    a, b = (catalog.for_simulation("train", track_visits=True) for _ in range(2))
    a.histories["private"] = {"1"}
    assert not b.histories


def test_two_microbatch_catalog_reuses_immutable_units_across_pp_schedules(tmp_path, monkeypatch):
    path = tmp_path / "catalog"
    source = tmp_path / "two.json.gz"
    _program(tmp_path).save(source)
    GraphCatalog.publish(path, {"pp": source})

    def forbidden(*args):
        pytest.fail("Changing the schedule must not lower a new execution unit.")

    monkeypatch.setattr(runtime, "lower_unit", forbidden)
    cat = GraphCatalog(path)
    cat.preload()
    record = cat.manifest("pp")["records"][0]
    p = cat.program("pp").reference
    assert record["count"] == 2 and record["units"].keys() == p.units.keys()
    units = p.units.copy()
    for count in (1, 2, 4, 8):
        rows = _rows(8, count=count)
        result = p.predict(rows)
        assert result["complete"]
        coverage = result["coverage"]
        assert coverage["messages"] == 2 * count
        assert coverage["priced_transactions"] == coverage["transactions"]
        assert record["topology"] == coverage["topology"]
        assert not p.timelines
        assert all(p.units[k] is unit for k, unit in units.items())
    assert len(p.schedules) == 4
    assert p.lower(rows).estimate(explain=True)["total_s"] == pytest.approx(result["total_s"])


def test_pinned_strategy_descriptions_and_snapshots_are_isolated(tmp_path):
    cat = GraphCatalog.publish(tmp_path / "catalog", _sources(tmp_path))
    query = TrainingWorkload((12, 12), 1)
    expected = cat.search(["train"], query)
    cat.manifest("train")["mesh"]["pp"] = 7
    cat.preload()["prepared"]["train"]["topologies"] = 0
    cat.search(["train"], query)["candidates"]["train"]["mesh"].clear()
    assert cat.preload()["prepared"]["train"]["topologies"] == 1
    assert cat.search(["train"], query) == expected
    library = cat.program("train")
    assert library.reference.schedules
    copy = pickle.loads(pickle.dumps(library))
    assert not copy.reference.schedules
    assert copy.evaluate([_rows(12)]) == library.evaluate([_rows(12)])


def test_pipeline_strategy_cannot_be_published_as_rollout(tmp_path):
    sources = _sources(tmp_path)
    art = read(sources["roll"])
    art["body"]["domain"]["pp"] = 2
    art["sha256"] = digest(art["body"])
    save(sources["roll"], art)
    with pytest.raises(ValueError, match="only for Megatron"):
        GraphCatalog.publish(tmp_path / "catalog", sources)


def test_price_only_update_is_atomic_and_shares_fragments(tmp_path):
    root = tmp_path / "catalog"
    sources = _sources(tmp_path)
    old = GraphCatalog.publish(root, sources)
    pending = GraphCatalog(root)
    artifacts = set((root / "fragments").iterdir())
    record = read(sources["train"])
    for row in record["program"]["prices"]["begin"]["samples"]:
        row["seconds"] = [t + 0.1 for t in row["seconds"]]
    record["digest"] = digest(record["program"])
    save(sources["train"], record)
    updated = GraphCatalog.publish(root, sources)
    assert updated.version != old.version
    assert set((root / "fragments").iterdir()) == artifacts
    batch = TrainingWorkload((12, 12), 1)
    before = pending.search(["train"], batch)
    after = updated.search(["train"], batch)
    assert before == GraphCatalog(root, old.version).search(["train"], batch)
    assert before["candidates"]["train"]["total_s"] < after["candidates"]["train"]["total_s"]
    record["digest"] = "broken"
    save(sources["train"], record)
    with pytest.raises(ValueError, match="integrity"):
        GraphCatalog.publish(root, sources)
    assert GraphCatalog(root).version == updated.version
    key = updated.manifest("train")["records"][0]["prices"]
    save(root / "prices" / (key + ".json.gz"), {})
    with pytest.raises(ValueError, match="integrity"):
        GraphCatalog(root).preload()
    with pytest.raises(ValueError, match="identity"):
        GraphCatalog(root, "../index")


def test_missing_evidence_and_gpu_limits_do_not_win(tmp_path):
    cat = GraphCatalog.publish(tmp_path / "store", _sources(tmp_path))
    missing = cat.search(["train"], TrainingWorkload((18, 18), 1))
    assert not missing["ranked"]
    assert missing["candidates"]["train"]["status"] == "missing"
    assert {x["kind"] for x in missing["candidates"]["train"]["requests"]} >= {"pipeline", "calibration"}
    reject = cat.search(["train"], TrainingWorkload((12, 12), 1), gpu_limit=1)
    assert not reject["ranked"] and reject["candidates"]["train"]["status"] == "infeasible"
    gap = cat.search(["roll"], [dict(layout=[[0, 15, 15]])])
    assert gap["ranked"] == []
    assert gap["candidates"]["roll"]["requests"]
    assert "total_s" not in gap["candidates"]["roll"]


def test_catalog_cli(tmp_path, capsys):
    _sources(tmp_path)
    save(tmp_path / "sources.json", dict(a=["train.json.gz"], b="roll.json"))
    save(tmp_path / "query.json", dict(names=["a"], workload=dict(sequence_lengths=[12, 12], micro_batch_size=1)))
    path = str(tmp_path / "store")
    main(["publish", path, str(tmp_path / "sources.json")])
    version = json.loads(capsys.readouterr().out)["version"]
    main(["preload", path, "--names", "b", "--version", version])
    assert list(json.loads(capsys.readouterr().out)["prepared"]) == ["b"]
    main(["search", path, str(tmp_path / "query.json")])
    assert json.loads(capsys.readouterr().out)["ranked"] == ["a"]


def test_training_pickle_restores_only_portable_state(tmp_path):
    p = _program(tmp_path)
    result = p.predict(_rows(12))
    for restored in (pickle.loads(pickle.dumps(p)), deepcopy(p)):
        assert not restored.timelines and not restored.schedules
        assert restored.predict(_rows(12)) == result


def test_joint_dispatch_accounts_for_inactive_replicas_and_conflicting_evidence():
    idle = RankLayout("NONE", 1, (), idle=True)
    active = RankLayout("FULL", 1, ((8, 4, 1),))
    guards = DispatchGuards(None, 2)
    guards.register(StepLayout((active, idle), (0, 1)))
    assert guards.resolve_joint([RankLayout("pending", 1, ((20, 4, 1),)), idle]) == (("FULL", 1), ("NONE", 1))
    with pytest.raises(NeedCalibration):
        guards.resolve_joint([idle, active])
    guards.register(StepLayout((RankLayout("NONE", 1, active.rows), idle), (0, 1)))
    with pytest.raises(NeedCalibration):
        guards.resolve_joint([active, idle])


def test_rollout_catalog_stores_orders_by_mode_and_keeps_internal_launches_in_prices(tmp_path, monkeypatch):
    from rollout_program_fixtures import independent_interval

    from srl.cost.graph.operators import OperatorGraph

    fx, panel, probes = independent_interval()
    _, with_setup, _ = independent_interval(clear=True)
    root = tmp_path / "catalog"
    source = tmp_path / "roll.json"
    save(source, assemble(fx, [panel], projections=[probes]))
    first = GraphCatalog.publish(root, {"roll": source}).manifest("roll")
    files = set((root / "fragments").iterdir())
    assert len(files) == 1

    # A second calibration changes the number of private launches, including the first release.
    artifact = assemble(fx, [panel, with_setup], projections=[probes])
    assert set(artifact["body"]["graphs"]) == {"NONE"}
    for item in artifact["body"]["panels"]:
        bank = item["prices"]["body"]["bank"]
        assert "graphs" not in bank and len(bank["rows"]) == 6
        assert len(bank["bindings"]) == 1
        for recipe in bank["bindings"].values():
            assert not {"parents", "ends", "nodes"}.intersection(recipe["metadata"])
    save(source, artifact)
    second = GraphCatalog.publish(root, {"roll": source}).manifest("roll")
    assert first["graphs"] == second["graphs"]
    assert set((root / "fragments").iterdir()) == files
    catalog = GraphCatalog(root)
    catalog.preload()
    program = catalog.program("roll")
    assert len(program.templates.orders) == 1 and len(program.templates.bindings) == 2

    def forbidden(*args, **kwargs):
        pytest.fail("A loaded catalog must serve unobserved widths from operator prices.")

    monkeypatch.setattr(OperatorGraph, "build", forbidden)
    monkeypatch.setattr(ScheduleTemplates, "resolve", forbidden)
    requests = [dict(layout=[[0, n, n]]) for n in (5, 6, 7)]
    steps = program.plan(requests, inspect=True)["steps"]
    assert [s["estimated_ms"] for s in steps] == pytest.approx([0.019, 0.022, 0.025])
    assert len({s["graph"] for s in steps}) == 1
    assert len({s["price_row"] for s in steps}) == 3
