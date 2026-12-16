"""Readers are the pluggable half of diagnosis: they must register by being added, and never alter what is read."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from diagnosis_run_fixtures import run_mixed_verl

import srl.diagnosis.readers as readers
from srl._discovery import import_package_modules
from srl.diagnosis import solo_lifetime
from srl.diagnosis.readers import base
from srl.diagnosis.timeline import Check

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTED_KEYS = {
    "checks",
    "readers",
    "span",
    "train_seconds_total",
    "idle_seconds_total",
    "steps",
    "bounds",
    "idle_breakdown_by_binding_phase",
    "idle_windows",
    "instance_imbalance",
    "binding_decompositions",
}


def _load_diagnose():
    path = ROOT / "workflow" / "analysis" / "scripts" / "diagnose.py"
    spec = importlib.util.spec_from_file_location("diagnose_script", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["diagnose_script"] = module
    spec.loader.exec_module(module)
    return module


diagnose = _load_diagnose()


@pytest.fixture(autouse=True)
def _no_scratch_plugins(monkeypatch, tmp_path_factory):
    """Read no scratch plugin from the working tree: those are whatever an analysis session last left there."""
    monkeypatch.setattr(diagnose, "SCRATCH", tmp_path_factory.mktemp("no_scratch"))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    sim, trace_dir = run_mixed_verl(tmp_path_factory.mktemp("run"))
    return sim, trace_dir, diagnose.context(sim, trace_dir)


@pytest.fixture
def registry(monkeypatch):
    """An isolated copy of the registry, so a test can register without leaking."""
    monkeypatch.setattr(base, "READER_REGISTRY", dict(base.READER_REGISTRY))
    monkeypatch.setattr(base, "_KEY_OWNER", dict(base._KEY_OWNER))
    return base.READER_REGISTRY


def _reader(name: str, keys: tuple[str, ...], **attrs):
    return type(f"R_{name}", (base.Reader,), {"keys": keys, **attrs})


# --- registry rules ---


def test_a_duplicate_reader_name_is_refused(registry):
    with pytest.raises(ValueError, match="already registered"):
        base.register_reader("attribution")(_reader("x", ("x_key",)))


def test_a_reader_with_no_keys_is_refused(registry):
    with pytest.raises(ValueError, match="declares no keys"):
        base.register_reader("empty")(_reader("empty", ()))


@pytest.mark.parametrize("key", sorted(base.RESERVED_KEYS))
def test_a_reserved_key_is_refused(registry, key):
    with pytest.raises(ValueError, match="reserved"):
        base.register_reader("sneaky")(_reader("sneaky", (key,)))


def test_a_key_owned_by_another_reader_is_refused(registry):
    with pytest.raises(ValueError, match="already owned"):
        base.register_reader("shadow")(_reader("shadow", ("bounds",)))


def test_an_unknown_reader_lists_the_available_ones():
    with pytest.raises(KeyError, match="attribution"):
        base.build_reader("not_a_reader")


# --- adding a file is enough ---


def _package(monkeypatch, tmp_path: Path, name: str, **modules: str):
    """Write a throwaway package of the given modules and return its `__path__`."""
    pkg = tmp_path / name
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    for module, source in modules.items():
        (pkg / f"{module}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    return [str(pkg)]


def test_every_module_in_a_package_is_imported_without_a_list(monkeypatch, tmp_path):
    path = _package(monkeypatch, tmp_path, "plug_ok", first="VALUE = 1\n", second="VALUE = 2\n")
    imported = import_package_modules("plug_ok", path)
    assert sorted(imported) == ["first", "second"], f"Unexpected modules: {imported!r}."
    assert importlib.import_module("plug_ok.second").VALUE == 2, "The module was not really imported."


def test_a_plugin_module_that_fails_to_import_names_itself(monkeypatch, tmp_path):
    path = _package(monkeypatch, tmp_path, "plug_bad", half_written="raise RuntimeError('half written')\n")
    with pytest.raises(ImportError, match="plug_bad.half_written"):
        import_package_modules("plug_bad", path)


def test_the_real_readers_package_registers_its_readers_by_discovery(monkeypatch):
    imported = import_package_modules(readers.__name__, readers.__path__)
    assert {"attribution", "fleet_state", "headroom"} <= set(imported), f"Built-ins not discovered: {imported!r}."
    assert set(readers.DEFAULT_READERS) <= set(base.READER_REGISTRY), "A default reader is not registered."


def test_a_reader_dropped_into_a_package_registers_itself(monkeypatch, registry, tmp_path):
    source = (
        "from srl.diagnosis.readers.base import Reader, register_reader\n\n"
        "@register_reader('dropped_in')\n"
        "class DroppedIn(Reader):\n"
        "    keys = ('dropped_in_value',)\n"
        "    def read(self, ctx):\n"
        "        return {'dropped_in_value': len(ctx.steps_)}\n"
    )
    path = _package(monkeypatch, tmp_path, "plug_readers", dropped_in=source)
    import_package_modules("plug_readers", path)
    assert "dropped_in" in base.READER_REGISTRY, "The dropped-in reader did not register."
    assert base.build_reader("dropped_in").keys == ("dropped_in_value",), "The registered reader is not the new one."


# --- running readers ---


def test_a_reader_whose_stream_is_missing_is_skipped_with_the_reason(registry, run):
    base.register_reader("needs_absent")(_reader("n", ("needs_absent_key",), requires=("no_such_stream",)))
    result = base.run_readers(run[2], ["needs_absent"])
    assert result.ran == [] and "no_such_stream" in result.skipped["needs_absent"], f"Unexpected run: {result!r}."
    assert result.sections == {}, "A skipped reader contributed a section."


def test_a_reader_whose_stream_exists_runs(registry, run):
    class Counts(base.Reader):
        keys = ("n_requests",)
        requires = ("request",)

        def read(self, ctx):
            return {"n_requests": len(ctx.timelines)}

    base.register_reader("counts")(Counts)
    result = base.run_readers(run[2], ["counts"])
    assert result.ran == ["counts"] and result.sections["n_requests"] > 0, f"Unexpected run: {result!r}."


def test_a_reader_may_not_return_a_key_it_did_not_declare(registry, run):
    class Liar(base.Reader):
        keys = ("honest",)

        def read(self, ctx):
            return {"honest": 1, "smuggled": 2}

    base.register_reader("liar")(Liar)
    with pytest.raises(ValueError, match="smuggled"):
        base.run_readers(run[2], ["liar"])


def test_a_failing_reader_check_stops_the_diagnosis(registry, run):
    class Doubtful(base.Reader):
        keys = ("doubtful",)

        def read(self, ctx):
            return {"doubtful": 1}

        def checks(self, ctx):
            return [Check(name="doubtful_agrees", ok=False, detail="disagrees with the request stream")]

    base.register_reader("doubtful")(Doubtful)
    with pytest.raises(base.CrossSourceCheckError, match="doubtful_agrees"):
        base.run_readers(run[2], ["doubtful"])


def test_readers_run_in_the_order_given(run):
    result = base.run_readers(run[2], ["fleet_state", "attribution"])
    assert result.ran == ["fleet_state", "attribution"], f"Unexpected order: {result.ran!r}."


# --- the default pipeline ---


def test_the_default_readers_produce_the_documented_diagnosis(run):
    sim, trace_dir, _ = run
    result = diagnose.build(sim, trace_dir)
    assert set(result) == DOCUMENTED_KEYS, f"Unexpected keys: {sorted(set(result) ^ DOCUMENTED_KEYS)!r}."
    assert result["readers"] == {"ran": list(readers.DEFAULT_READERS), "skipped": {}}, result["readers"]
    assert [b["name"] for b in result["bounds"]] == ["span_solo_all", "span_solo_all", "span_tail_only"]
    assert result["idle_seconds_total"] == pytest.approx(sum(s["idle"] for s in result["steps"])), "Idle disagrees."
    if result["idle_seconds_total"] > 0:
        assert sum(result["idle_breakdown_by_binding_phase"].values()) == pytest.approx(1.0, abs=0.01), (
            "The idle breakdown does not sum to one."
        )
    json.dumps(result, default=str)


def test_the_two_solo_bounds_differ_in_how_they_treat_reprefill(run):
    sim, trace_dir, _ = run
    charged, free, tail = diagnose.build(sim, trace_dir)["bounds"]
    assert "charged" in " ".join(charged["assumptions"]), f"First bound should charge re-prefill: {charged!r}."
    assert "removed" in " ".join(free["assumptions"]), f"Second bound should remove re-prefill: {free!r}."
    assert free["span"] <= charged["span"] + 1e-9, "Removing re-prefill produced a weaker bound."
    assert tail["name"] == "span_tail_only", f"Unexpected third bound: {tail!r}."


def test_the_fleet_reader_reports_every_instance_and_every_idle_step(tmp_path):
    sim, trace_dir = run_mixed_verl(tmp_path, n_instances=2)
    result = diagnose.build(sim, trace_dir)
    assert sorted(row["instance_id"] for row in result["instance_imbalance"]) == [0, 1], "An instance is missing."
    assert all(row["tokens"] > 0 for row in result["instance_imbalance"]), "An instance reported no work."
    idle_versions = {step["version"] for step in result["steps"] if step["idle"] > 0}
    assert {w["version"] for w in result["idle_windows"]} == idle_versions, "Windows and idle steps disagree."


def test_an_unregistered_reader_name_stops_the_diagnosis(run):
    sim, trace_dir, _ = run
    with pytest.raises(KeyError, match="not_a_reader"):
        diagnose.build(sim, trace_dir, readers=["attribution", "not_a_reader"])


def test_write_reconstructs_the_run_once(monkeypatch, run, tmp_path):
    sim, trace_dir, _ = run
    calls = []
    real = base.request_phases
    monkeypatch.setattr(base, "request_phases", lambda store: calls.append(1) or real(store))
    diagnose.write(sim, trace_dir, tmp_path / "out", {"row_id": "p/arm"}, "test")
    assert len(calls) == 1, f"The run was reconstructed {len(calls)} times."
    assert (tmp_path / "out" / "diagnosis.json").is_file(), "diagnosis.json was not written."


# --- the primitive readers build counterfactuals from ---


def test_solo_lifetime_is_public_and_charging_reprefill_never_shortens_it(run):
    _, _, ctx = run
    for line in ctx.timelines.values():
        free = solo_lifetime(line, ctx.pricer, ctx.tp_by_instance, False)
        charged = solo_lifetime(line, ctx.pricer, ctx.tp_by_instance, True)
        assert 0 <= free <= charged + 1e-12, f"Request {line.rid}: free={free!r} charged={charged!r}."


# --- a reader that does not need the reconstruction must not pay for it ---


@pytest.fixture(scope="module")
def run_without_detail(tmp_path_factory):
    """A real run that wrote the aggregate streams but no per-resident detail."""
    sim, trace_dir = run_mixed_verl(tmp_path_factory.mktemp("nodetail"), instance_detail=False)
    return sim, trace_dir


def test_a_context_builds_on_a_run_without_instance_detail(run_without_detail):
    sim, trace_dir = run_without_detail
    ctx = diagnose.context(sim, trace_dir)
    assert ctx.store.list_streams(), "The store was not opened."


def test_a_reader_that_reads_only_a_stream_runs_without_instance_detail(registry, run_without_detail):
    class RequestCount(base.Reader):
        keys = ("request_rows",)
        requires = ("request",)

        def read(self, ctx):
            return {"request_rows": sum(1 for _ in ctx.store.iter("request"))}

    base.register_reader("request_count")(RequestCount)
    sim, trace_dir = run_without_detail
    result = base.run_readers(diagnose.context(sim, trace_dir), ["request_count"])
    assert result.ran == ["request_count"] and result.sections["request_rows"] > 0, f"Unexpected run: {result!r}."


def test_a_reader_that_needs_the_reconstruction_is_skipped_with_the_reason_not_fatal(run_without_detail):
    sim, trace_dir = run_without_detail
    result = base.run_readers(diagnose.context(sim, trace_dir), ["attribution", "headroom", "fleet_state"])
    assert result.ran == [] and set(result.skipped) == {"attribution", "headroom", "fleet_state"}, result
    assert all("instance_detail" in reason for reason in result.skipped.values()), result.skipped


def test_a_missing_telemetry_failure_is_cached_not_rebuilt_on_a_second_access(run_without_detail):
    sim, trace_dir = run_without_detail
    ctx = diagnose.context(sim, trace_dir)
    with pytest.raises(base.MissingTelemetry) as first:
        ctx.timelines
    with pytest.raises(base.MissingTelemetry) as second:
        ctx.steps_
    assert first.value is second.value, "A second access rebuilt the failure instead of reusing it."
    assert ctx._reconstruction_error is first.value


def test_the_reconstruction_is_built_once_however_many_readers_use_it(monkeypatch, run):
    sim, trace_dir, _ = run
    calls = []
    real = base.request_phases
    monkeypatch.setattr(base, "request_phases", lambda store: calls.append(1) or real(store))
    ctx = diagnose.context(sim, trace_dir)
    base.run_readers(ctx, ["attribution", "headroom", "fleet_state"])
    assert len(calls) == 1, f"The reconstruction was built {len(calls)} times."


def test_a_reader_that_never_touches_the_reconstruction_never_builds_it(monkeypatch, registry, run):
    class Plain(base.Reader):
        keys = ("plain",)

        def read(self, ctx):
            return {"plain": 1}

    base.register_reader("plain")(Plain)
    sim, trace_dir, _ = run
    monkeypatch.setattr(base, "request_phases", lambda store: pytest.fail("The reconstruction was built."))
    assert base.run_readers(diagnose.context(sim, trace_dir), ["plain"]).sections == {"plain": 1}


def test_a_failing_reconstruction_check_blocks_every_reader_that_reads_the_reconstruction(monkeypatch, run):
    sim, trace_dir, _ = run
    real = base.request_phases

    def disagreeing(store):
        timelines, checks = real(store)
        return timelines, [*checks, Check(name="decode_tokens_match", ok=False, detail="rid 0 disagrees")]

    monkeypatch.setattr(base, "request_phases", disagreeing)
    ctx = diagnose.context(sim, trace_dir)
    with pytest.raises(base.CrossSourceCheckError, match="decode_tokens_match"):
        base.run_readers(ctx, ["attribution"])


def test_a_failing_reconstruction_check_does_not_block_a_reader_that_never_reads_it(monkeypatch, registry, run):
    class Plain(base.Reader):
        keys = ("plain_two",)

        def read(self, ctx):
            return {"plain_two": 1}

    base.register_reader("plain_two")(Plain)
    sim, trace_dir, _ = run
    real = base.request_phases
    monkeypatch.setattr(
        base, "request_phases", lambda store: (real(store)[0], [Check(name="bad", ok=False, detail="x")])
    )
    assert base.run_readers(diagnose.context(sim, trace_dir), ["plain_two"]).sections == {"plain_two": 1}
