"""A probe observes. It must not change the run, and every way it could be silently useless must refuse."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from test_telemetry_logging_neutral import _fingerprint, _sim

from srl.simulator.simulator import Simulator
from srl.telemetry import JsonlStore
from srl.telemetry import probe as probe_module
from srl.telemetry.probe import HOOKS, Probe, RequestSnapshot, attach_probes, build_probe, register_probe

SCENARIOS = [(1, 120), (2, 90)]


class Everything(Probe):
    """Subscribes to every event and reads every accessor, the heaviest legitimate probe."""

    name = "everything"
    events = tuple(HOOKS)

    def sample(self, event, snapshot, emit):
        (
            snapshot.instances(),
            snapshot.staged(),
            snapshot.inflight(),
            snapshot.pending(),
            snapshot.ready(),
            snapshot.consumed(),
        )
        emit(train_version=snapshot.train_version, inflight=len(snapshot.inflight()))


@pytest.fixture
def registry(monkeypatch):
    """An isolated copy of the registry, so a test can register without leaking."""
    monkeypatch.setattr(probe_module, "PROBE_REGISTRY", dict(probe_module.PROBE_REGISTRY))
    return probe_module.PROBE_REGISTRY


def _run(tmp_path, n_instances, kv_blocks, probes=(), name="run"):
    store = JsonlStore(tmp_path / name, overwrite=True)
    sim = _sim(store, log_telemetry=True, instance_detail=True, n_instances=n_instances, kv_blocks=kv_blocks)
    bus = attach_probes(sim, list(probes)) if probes else None
    result = sim.run()
    store.close()
    return sim, result, bus, JsonlStore(tmp_path / name)


# --- the registry ---


def test_a_duplicate_probe_name_is_refused(registry):
    register_probe("dup")(type("A", (Probe,), {"events": ("stage",)}))
    with pytest.raises(ValueError, match="already registered"):
        register_probe("dup")(type("B", (Probe,), {"events": ("stage",)}))


def test_a_probe_that_listens_to_nothing_is_refused(registry):
    with pytest.raises(ValueError, match="no event"):
        register_probe("deaf")(type("Deaf", (Probe,), {"events": ()}))


def test_an_unknown_event_is_refused_and_the_valid_ones_are_listed(registry):
    with pytest.raises(ValueError, match="publish_weights"):
        register_probe("typo")(type("Typo", (Probe,), {"events": ("publish_weight",)}))


def test_an_unknown_probe_lists_the_available_ones(registry):
    register_probe("known_one")(type("K", (Probe,), {"events": ("stage",)}))
    with pytest.raises(KeyError, match="known_one"):
        build_probe("not_a_probe")


# --- refusing to attach where records would vanish ---


def test_attaching_to_a_run_with_no_store_is_refused():
    sim = _sim(None, log_telemetry=True, instance_detail=False, n_instances=1, kv_blocks=120)
    with pytest.raises(ValueError, match="real telemetry store"):
        attach_probes(sim, [Everything()])


def test_attaching_with_telemetry_off_is_refused(tmp_path):
    store = JsonlStore(tmp_path, overwrite=True)
    sim = _sim(store, log_telemetry=False, instance_detail=False, n_instances=1, kv_blocks=120)
    with pytest.raises(ValueError, match="real telemetry store"):
        attach_probes(sim, [Everything()])


def test_attaching_when_the_store_excludes_the_probe_stream_is_refused(tmp_path):
    store = JsonlStore(tmp_path, overwrite=True, exclude=("probe",))
    sim = _sim(store, log_telemetry=True, instance_detail=True, n_instances=1, kv_blocks=120)
    with pytest.raises(ValueError, match="excludes probe/everything"):
        attach_probes(sim, [Everything()])


def test_attaching_twice_is_refused(tmp_path):
    sim = _sim(JsonlStore(tmp_path), log_telemetry=True, instance_detail=True, n_instances=1, kv_blocks=120)
    attach_probes(sim, [Everything()])
    with pytest.raises(ValueError, match="already attached"):
        attach_probes(sim, [Everything()])


def test_an_unregistered_probe_without_a_name_is_refused(tmp_path):
    sim = _sim(JsonlStore(tmp_path), log_telemetry=True, instance_detail=True, n_instances=1, kv_blocks=120)
    nameless = type("Nameless", (Probe,), {"events": ("stage",)})()
    with pytest.raises(ValueError, match="no name"):
        attach_probes(sim, [nameless])


# --- observing does not change the run ---


@pytest.mark.parametrize(("n_instances", "kv_blocks"), SCENARIOS)
def test_a_probe_on_every_event_leaves_the_run_unchanged(tmp_path, n_instances, kv_blocks):
    _, plain, _, _ = _run(tmp_path, n_instances, kv_blocks, name="plain")
    _, probed, bus, _ = _run(tmp_path, n_instances, kv_blocks, probes=[Everything()], name="probed")
    assert _fingerprint(plain) == _fingerprint(probed), "Attaching a probe changed the simulation."
    assert bus.records["everything"] > 50, f"The probe barely fired: {bus.records!r}."
    assert any(r.num_preemptions for r in plain.consumed), "The scenario never preempted, so it proves too little."


def test_a_probe_that_writes_through_raw_is_caught_by_the_fingerprint(tmp_path):
    class Saboteur(Probe):
        events = ("publish_weights",)

        def sample(self, event, snapshot, emit):
            snapshot.raw.t += 1.0

    probe_module.PROBE_REGISTRY.setdefault("saboteur", Saboteur)
    Saboteur.name = "saboteur"
    _, plain, _, _ = _run(tmp_path, 1, 120, name="plain")
    _, probed, _, _ = _run(tmp_path, 1, 120, probes=[Saboteur()], name="probed")
    probe_module.PROBE_REGISTRY.pop("saboteur", None)
    assert _fingerprint(plain) != _fingerprint(probed), "The fingerprint could not see a probe that edited the clock."


def test_only_the_subscribed_methods_are_wrapped(tmp_path):
    class OnlyPublish(Probe):
        name = "only_publish"
        events = ("publish_weights",)

        def sample(self, event, snapshot, emit):
            emit()

    sim = _sim(JsonlStore(tmp_path), log_telemetry=True, instance_detail=True, n_instances=1, kv_blocks=120)
    attach_probes(sim, [OnlyPublish()])
    assert "_publish_weights" in vars(sim), "The subscribed method was not wrapped."
    assert not {"_stage", "_dispatch_router", "_run_engine"} & set(vars(sim)), "An unsubscribed method was wrapped."
    assert vars(sim)["_publish_weights"].__wrapped__.__func__ is Simulator._publish_weights, "Wrong original kept."


# --- what a probe sees and writes ---


def test_a_probe_fires_after_the_event_and_writes_to_its_own_stream(tmp_path):
    _, result, bus, store = _run(tmp_path, 1, 120, probes=[Everything()])
    rows = list(store.iter("probe/everything"))
    assert len(rows) == bus.records["everything"], "The record count disagrees with the stream."
    assert all({"event", "t", "train_version", "inflight"} <= set(row) for row in rows), "A record lacks a field."
    finished = [row["train_version"] for row in rows if row["event"] == "finish_training"]
    assert finished == list(range(1, result.versions_done + 1)), f"Fired before the version bumped: {finished!r}."
    assert [row["event"] for row in rows].count("result") == 1, "The result event should fire exactly once."
    times = [row["t"] for row in rows]
    assert times == sorted(times), "Records are not in simulated time order."


def test_a_probe_may_not_set_a_reserved_field(tmp_path):
    class Greedy(Probe):
        name = "greedy"
        events = ("stage",)

        def sample(self, event, snapshot, emit):
            emit(t=0.0)

    sim = _sim(JsonlStore(tmp_path), log_telemetry=True, instance_detail=True, n_instances=1, kv_blocks=120)
    attach_probes(sim, [Greedy()])
    with pytest.raises(ValueError, match="reserved"):
        sim.run()


def test_the_views_are_frozen_copies(tmp_path):
    captured = {}

    class Grab(Probe):
        name = "grab"
        events = ("run_engine",)

        def sample(self, event, snapshot, emit):
            captured.setdefault("inflight", snapshot.inflight())
            captured.setdefault("staged", snapshot.staged())

    sim = _sim(JsonlStore(tmp_path), log_telemetry=True, instance_detail=True, n_instances=1, kv_blocks=120)
    attach_probes(sim, [Grab()])
    sim.run()
    assert captured["inflight"], "No request was in flight when the probe looked."
    first = captured["inflight"][0]
    assert isinstance(first, RequestSnapshot), f"A live request escaped the snapshot: {type(first)!r}."
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.generated = 0
    captured["staged"].clear()
    assert sim.inv.staged is not captured["staged"], "The snapshot shares the simulator's own dict."


def test_no_class_the_probe_module_defines_shares_a_name_with_another_class_in_srl():
    """A second `InstanceView` once made two unrelated classes answer to one name."""
    import ast

    srl_root = Path(probe_module.__file__).resolve().parents[1]
    here = Path(probe_module.__file__).resolve()
    own = {n.name for n in ast.parse(here.read_text()).body if isinstance(n, ast.ClassDef)}
    clashes: dict[str, list[str]] = {}
    for path in srl_root.rglob("*.py"):
        if path == here or "__pycache__" in path.parts:
            continue
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef) and node.name in own:
                clashes.setdefault(node.name, []).append(str(path.relative_to(srl_root)))
    assert clashes == {}, f"Class names defined in probe.py and elsewhere in srl/: {clashes!r}."
