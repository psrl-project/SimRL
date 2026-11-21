"""zoom: a window of a coarse bundle, rerun alone at full telemetry."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    path = ROOT / "workflow" / "analysis" / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"zoom_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


zoom_mod = _load("zoom")

from test_analysis_prepare import _args, _row_summary, prepare_mod  # noqa: E402
from test_analysis_scratch_plugins import PROBE, _write  # noqa: E402
from workspace_fixtures import identity  # noqa: E402

from srl.telemetry import probe as probe_module  # noqa: E402
from srl.telemetry.manifest import write_manifest  # noqa: E402


def parent_bundle(tmp_path: Path) -> Path:
    """A real coarse bundle, built the way `prepare.py --row` builds one.

    `_row_summary` writes a replay driver and a `summary.json` row under `tmp_path`, and
    `prepare` replays it, so the bundle's manifest config is `{"script": "driver.py", "spec": {}}`
    and zoom must resolve that script relative to `tmp_path`, not the repository root.
    """
    summary = _row_summary(tmp_path)
    session = prepare_mod.prepare(_args(row=f"{summary}#r1", out=tmp_path / "session"), root=tmp_path)
    return Path(session["bundle"])


def bundle_without_config(tmp_path: Path) -> Path:
    """A simulated bundle whose manifest carries no config, so there is nothing to rebuild from."""
    bundle = tmp_path / "noconfig"
    (bundle / "logs").mkdir(parents=True)
    write_manifest(bundle, source="sim", level="full", config=None, n_instances=1, span_s=1.0, gated=None)
    (bundle / "brief.json").write_text(json.dumps({"windows": [{"version": 1, "t0": 0.0, "t1": 1.0}]}))
    return bundle


def _zoomable_bundle(tmp_path: Path) -> Path:
    """A bundle whose manifest reports a zoomable config, for a code-identity check that is refused
    before the zoom ever reaches a window and so never needs a brief."""
    bundle = tmp_path / "zoomable"
    (bundle / "logs").mkdir(parents=True)
    write_manifest(
        bundle, source="sim", level="full", config={"script": "driver.py", "spec": {}},
        n_instances=1, span_s=1.0, gated=None,
    )
    return bundle


def test_zoom_refuses_a_bundle_produced_on_other_code(tmp_path, monkeypatch):
    """Without a re-run, an output whose workspace has moved on cannot be zoomed, and must say so."""
    bundle = _zoomable_bundle(tmp_path)
    manifest_path = bundle / "manifest.json"
    data = json.loads(manifest_path.read_text())
    data["code"] = {"fingerprint": "stale0000000", "root": str(tmp_path)}
    manifest_path.write_text(json.dumps(data))
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "current00000")
    with pytest.raises(identity.CodeMismatch, match="changed after that output was produced") as raised:
        zoom_mod.zoom(bundle, out=tmp_path / "out", window=None, t0=None, t1=None)
    assert f"The output was produced under {tmp_path}." in str(raised.value)


def test_the_parent_fixture_has_a_real_middle_window_at_a_nonzero_start(tmp_path):
    parent = parent_bundle(tmp_path)
    brief = json.loads((parent / "brief.json").read_text())
    train_rows = [json.loads(line) for line in (parent / "logs" / "train.jsonl").read_text().splitlines()]
    assert len(train_rows) >= 3, "The parent has too few train rows for a meaningful zoom."
    assert len(brief["windows"]) >= 3, "The parent has no middle window to zoom into."
    assert brief["windows"][1]["t0"] > 0.0, "The middle window's prefix is trivial."


def test_a_middle_window_zoom_writes_a_bundle_with_only_that_window(tmp_path):
    parent = parent_bundle(tmp_path)
    brief = json.loads((parent / "brief.json").read_text())
    assert len(brief["windows"]) >= 3, "The parent has no middle window to zoom into."
    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, root=tmp_path)
    child = json.loads((Path(out["bundle"]) / "brief.json").read_text())
    assert [w["version"] for w in child["windows"]] == [brief["windows"][1]["version"]]
    assert child["windows"][0]["t0"] == brief["windows"][1]["t0"]
    assert child["windows"][0]["t1"] == brief["windows"][1]["t1"]


def test_the_zoom_manifest_names_its_parent_and_window(tmp_path):
    parent = parent_bundle(tmp_path)
    brief = json.loads((parent / "brief.json").read_text())
    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, root=tmp_path)
    manifest = json.loads((Path(out["bundle"]) / "manifest.json").read_text())
    window = brief["windows"][1]
    assert manifest["zoom"]["t0"] == window["t0"] and manifest["zoom"]["t1"] == window["t1"]
    assert Path(manifest["zoom"]["parent"]) == parent
    assert manifest["telemetry_level"] == "full"
    assert manifest["gated"] is None


def test_the_zoom_wrote_no_row_from_before_its_start(tmp_path):
    parent = parent_bundle(tmp_path)
    brief = json.loads((parent / "brief.json").read_text())
    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, root=tmp_path)
    step_log = Path(out["bundle"]) / "logs" / "rollout_step.jsonl"
    rows = [json.loads(line) for line in step_log.read_text().splitlines()]
    assert rows, "The zoom wrote no step rows."
    assert min(r["t"] for r in rows) >= brief["windows"][1]["t0"] - 1e-9


def test_the_zooms_train_rows_equal_the_parents_for_that_version(tmp_path):
    parent = parent_bundle(tmp_path)
    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, root=tmp_path)
    assert out["fidelity"] == "ok"
    mine = [json.loads(line) for line in (Path(out["bundle"]) / "logs" / "train.jsonl").read_text().splitlines()]
    theirs = {r["version"]: r for r in map(json.loads, (parent / "logs" / "train.jsonl").read_text().splitlines())}
    assert mine, "The zoom wrote no train row."
    for row in mine:
        assert all(row[k] == theirs[row["version"]][k] for k in row.keys() & theirs[row["version"]].keys())


def test_a_diverged_continuation_is_refused_and_not_written(tmp_path, monkeypatch):
    parent = parent_bundle(tmp_path)
    real = zoom_mod._compare_train_rows

    def _perturbed(mine, theirs):
        return real([{**mine[0], "end": mine[0]["end"] + 1.0}], theirs)

    monkeypatch.setattr(zoom_mod, "_compare_train_rows", _perturbed)
    with pytest.raises(zoom_mod.ZoomDivergence):
        zoom_mod.zoom(parent, tmp_path / "z", window=1, root=tmp_path)
    assert not (tmp_path / "z" / "manifest.json").exists(), "A diverged zoom was left looking valid."
    assert not (tmp_path / "z" / "brief.json").exists(), "A diverged zoom was left looking valid."


def test_a_bundle_with_no_config_is_not_zoomable(tmp_path):
    bundle = bundle_without_config(tmp_path)  # a manifest whose config is None
    with pytest.raises(zoom_mod.NotZoomable):
        zoom_mod.zoom(bundle, tmp_path / "z", window=0, root=tmp_path)


def test_a_window_index_outside_the_brief_is_refused(tmp_path):
    parent = parent_bundle(tmp_path)
    with pytest.raises(IndexError):
        zoom_mod.zoom(parent, tmp_path / "z", window=999, root=tmp_path)


def test_the_first_window_zooms_from_time_zero(tmp_path):
    parent = parent_bundle(tmp_path)
    out = zoom_mod.zoom(parent, tmp_path / "z", window=0, root=tmp_path)
    assert out["t0"] == 0.0 and out["fidelity"] == "ok"


def test_a_zoom_bundle_can_be_zoomed_again(tmp_path):
    parent = parent_bundle(tmp_path)
    first = zoom_mod.zoom(parent, tmp_path / "z1", window=0, root=tmp_path)
    again = zoom_mod.zoom(Path(first["bundle"]), tmp_path / "z2", window=0, root=tmp_path)
    assert again["fidelity"] == "ok"


def test_a_probe_writes_records_inside_the_zoom_only(tmp_path):
    parent = parent_bundle(tmp_path)
    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, probes=["session_hung"], root=tmp_path)
    path = Path(out["bundle"]) / "logs" / "probe" / "session_hung.jsonl"
    assert path.is_file() and path.read_text().strip(), "The probe wrote nothing in the window."
    parent_probe = parent / "logs" / "probe" / "session_hung.jsonl"
    assert not parent_probe.exists(), "The probe wrote into the parent bundle, not only the zoom."


@pytest.fixture
def isolated_probes(monkeypatch):
    """A probe registry of its own, and no scratch probe module left in `sys.modules` for the next test."""
    import srl.diagnosis.probes  # noqa: F401  (the promoted probes register into the real registry first)

    monkeypatch.setattr(probe_module, "PROBE_REGISTRY", dict(probe_module.PROBE_REGISTRY))
    yield
    for name in [name for name in sys.modules if name.startswith("analysis_scratch.")]:
        del sys.modules[name]


def test_a_scratch_probe_is_loaded_from_the_code_root_by_a_zoom(tmp_path, monkeypatch, isolated_probes):
    parent = parent_bundle(tmp_path)
    code_root = tmp_path / "tools"
    _write(code_root / "workflow" / "analysis" / "experiments", "probes", "scratch_probe", PROBE)
    # `identity.ROOT`, not the SIMRL_CODE_ROOT env var: setting the env var would also arm
    # `same_code`'s `launched_identity` check, which this bare test process cannot pass.
    monkeypatch.setattr(identity, "ROOT", code_root)
    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, probes=["scratch_probe"], root=tmp_path)
    path = Path(out["bundle"]) / "logs" / "probe" / "scratch_probe.jsonl"
    assert path.is_file() and path.read_text().strip(), "The probe on the code root wrote nothing in the window."
    assert out["fidelity"] == "ok", "The scratch probe changed the zoomed window."


def test_an_explicit_plugin_dir_wins_over_the_code_root(tmp_path, monkeypatch, isolated_probes):
    parent = parent_bundle(tmp_path)
    code_root = tmp_path / "tools"
    homes = {"code_root": code_root / "workflow" / "analysis" / "experiments", "plugin_dir": tmp_path / "plugins"}
    for origin, home in homes.items():
        _write(home, "probes", "scratch_probe", PROBE.replace("emit(inflight=", f"emit(origin={origin!r}, inflight="))
    monkeypatch.setattr(identity, "ROOT", code_root)
    out = zoom_mod.zoom(
        parent, tmp_path / "z", window=1, probes=["scratch_probe"], root=tmp_path, plugin_dir=homes["plugin_dir"]
    )
    path = Path(out["bundle"]) / "logs" / "probe" / "scratch_probe.jsonl"
    origins = {json.loads(line)["origin"] for line in path.read_text().splitlines()}
    assert origins == {"plugin_dir"}, f"The probe did not come from the plugin directory: {origins!r}."


def test_a_first_zoom_leaves_a_breakpoint_at_its_window_start(tmp_path):
    parent = parent_bundle(tmp_path)
    brief = json.loads((parent / "brief.json").read_text())
    out = zoom_mod.zoom(parent, tmp_path / "z", window=2, root=tmp_path)
    saved = sorted((parent / "breakpoints").iterdir())
    assert len(saved) == 1, "A cold zoom should leave exactly one breakpoint."
    assert json.loads((saved[0] / "breakpoint.json").read_text())["t"] == brief["windows"][2]["t0"]
    assert out["from_breakpoint"] is None


def test_a_later_zoom_starts_from_the_cached_breakpoint_and_agrees(tmp_path):
    parent = parent_bundle(tmp_path)
    cold = zoom_mod.zoom(parent, tmp_path / "z1", window=1, root=tmp_path)
    warm = zoom_mod.zoom(parent, tmp_path / "z2", window=2, root=tmp_path)
    assert Path(warm["from_breakpoint"]).parent == parent / "breakpoints"
    uncached = zoom_mod.zoom(parent, tmp_path / "z3", window=2, root=tmp_path, cache=False)
    assert uncached["from_breakpoint"] is None
    a = (Path(warm["bundle"]) / "logs" / "train.jsonl").read_text()
    b = (Path(uncached["bundle"]) / "logs" / "train.jsonl").read_text()
    assert a == b, "Starting from a cached breakpoint changed the window."
    assert cold["from_breakpoint"] is None, "The first zoom had nothing to start from yet."


def test_a_cache_written_under_other_code_is_ignored_not_used(tmp_path, monkeypatch):
    parent = parent_bundle(tmp_path)
    zoom_mod.zoom(parent, tmp_path / "z1", window=1, root=tmp_path)
    assert list((parent / "breakpoints").iterdir()), "This test needs a breakpoint already on disk."
    monkeypatch.setattr(zoom_mod, "code_fingerprint", lambda: "0" * 64)
    out = zoom_mod.zoom(parent, tmp_path / "z2", window=2, root=tmp_path)
    assert out["from_breakpoint"] is None and out["fidelity"] == "ok"


def test_a_corrupt_cache_entry_costs_time_and_not_correctness(tmp_path):
    parent = parent_bundle(tmp_path)
    zoom_mod.zoom(parent, tmp_path / "z1", window=1, root=tmp_path)
    entry = next((parent / "breakpoints").iterdir())
    assert (entry / "state.pkl").is_file(), "This test needs a real breakpoint state file to corrupt."
    (entry / "state.pkl").write_bytes(b"not a pickle")
    out = zoom_mod.zoom(parent, tmp_path / "z2", window=2, root=tmp_path)
    assert out["from_breakpoint"] is None and out["fidelity"] == "ok"


def test_the_first_window_saves_no_breakpoint(tmp_path):
    parent = parent_bundle(tmp_path)
    out = zoom_mod.zoom(parent, tmp_path / "z", window=0, root=tmp_path)
    assert out["t0"] == 0.0, "This test needs the first window to start at time zero."
    assert not (parent / "breakpoints").exists() or not list((parent / "breakpoints").iterdir())


def test_cache_off_neither_reads_nor_writes_a_breakpoint(tmp_path):
    parent = parent_bundle(tmp_path)
    brief = json.loads((parent / "brief.json").read_text())
    assert brief["windows"][2]["t0"] > 0.0, "This test needs a window start worth caching."
    out = zoom_mod.zoom(parent, tmp_path / "z", window=2, root=tmp_path, cache=False)
    assert out["from_breakpoint"] is None
    assert not (parent / "breakpoints").exists()


def test_a_cache_entry_past_the_window_start_is_never_used(tmp_path):
    parent = parent_bundle(tmp_path)
    brief = json.loads((parent / "brief.json").read_text())
    assert brief["windows"][1]["t0"] < brief["windows"][2]["t0"], (
        "This test needs window 1 to start strictly before window 2."
    )
    later = zoom_mod.zoom(parent, tmp_path / "z_later", window=2, root=tmp_path)
    assert later["from_breakpoint"] is None, "Nothing was cached yet for this cold run."
    saved = list((parent / "breakpoints").iterdir())
    assert len(saved) == 1, "This test needs exactly one breakpoint, saved after window 1's start."

    out = zoom_mod.zoom(parent, tmp_path / "z_earlier", window=1, root=tmp_path)
    assert out["from_breakpoint"] is None, "A breakpoint saved after the window start must not be used."
    step_log = Path(out["bundle"]) / "logs" / "rollout_step.jsonl"
    rows = [json.loads(line) for line in step_log.read_text().splitlines()]
    assert rows, "The zoom wrote no step rows."
    assert min(r["t"] for r in rows) >= brief["windows"][1]["t0"] - 1e-9


def test_a_diverged_continuation_from_a_cached_breakpoint_is_still_refused(tmp_path, monkeypatch):
    parent = parent_bundle(tmp_path)
    brief = json.loads((parent / "brief.json").read_text())
    zoom_mod.zoom(parent, tmp_path / "z1", window=1, root=tmp_path)
    warm_check = zoom_mod.zoom(parent, tmp_path / "zcheck", window=2, root=tmp_path)
    assert warm_check["from_breakpoint"] is not None, (
        "This test needs window 2 to actually start from the cached breakpoint."
    )

    real = zoom_mod._compare_train_rows

    def _perturbed(mine, theirs):
        return real([{**mine[0], "end": mine[0]["end"] + 1.0}], theirs)

    monkeypatch.setattr(zoom_mod, "_compare_train_rows", _perturbed)
    expected_from = zoom_mod._newest_breakpoint_at_or_before(parent, brief["windows"][2]["t0"])
    assert expected_from is not None, "A breakpoint should already be cached for window 2's start."
    with pytest.raises(zoom_mod.ZoomDivergence) as excinfo:
        zoom_mod.zoom(parent, tmp_path / "z2", window=2, root=tmp_path)
    assert str(expected_from) in str(excinfo.value), (
        "The divergence message should name the breakpoint this run started from."
    )


def test_a_hydra_config_bundle_is_rebuilt_through_build_simulator(tmp_path):
    from test_e2e import _simulate_cli

    from srl.telemetry.brief.brief import build_brief, write_brief
    from srl.telemetry.manifest import read_manifest
    from srl.telemetry.store import JsonlStore

    bundle = tmp_path / "hydra_bundle"
    _simulate_cli(bundle, level="standard")
    manifest = read_manifest(bundle)
    assert manifest["config"] is not None and "script" not in manifest["config"], (
        "The fixture's manifest config is not a Hydra config."
    )
    write_brief(bundle, build_brief(JsonlStore(bundle / "logs"), manifest=manifest))

    brief = json.loads((bundle / "brief.json").read_text())
    assert len(brief["windows"]) >= 1, "The Hydra fixture produced no training window."

    out = zoom_mod.zoom(bundle, tmp_path / "z", window=0, root=tmp_path)
    assert out["fidelity"] == "ok" and out["t0"] == 0.0
    manifest = json.loads((Path(out["bundle"]) / "manifest.json").read_text())
    assert "script" not in manifest["config"]


def test_zoom_into_the_parents_own_directory_is_refused_and_does_not_destroy_it(tmp_path):
    parent = parent_bundle(tmp_path)
    before = (parent / "logs" / "train.jsonl").read_bytes()
    with pytest.raises(ValueError, match="destroy"):
        zoom_mod.zoom(parent, parent, window=1, root=tmp_path)
    assert (parent / "logs" / "train.jsonl").read_bytes() == before, (
        "A refused zoom into the parent's own directory still touched its logs."
    )


def test_zoom_into_a_path_inside_the_parent_is_refused_and_does_not_destroy_it(tmp_path):
    parent = parent_bundle(tmp_path)
    before = (parent / "logs" / "train.jsonl").read_bytes()
    with pytest.raises(ValueError, match="destroy"):
        zoom_mod.zoom(parent, parent / "sub", window=1, root=tmp_path)
    assert (parent / "logs" / "train.jsonl").read_bytes() == before, (
        "A refused zoom into a path inside the parent still touched its logs."
    )


def test_sibling_directories_sharing_a_name_prefix_are_not_treated_as_overlapping(tmp_path):
    """`run` and `run2` share a string prefix but `run2` is not inside `run`. The overlap check
    must be real path containment (`is_relative_to`), not a string prefix match, or this would be
    wrongly refused."""
    bundle = tmp_path / "run"
    bundle.mkdir()
    out = tmp_path / "run2"
    with pytest.raises(FileNotFoundError):
        zoom_mod.zoom(bundle, out, window=1, root=tmp_path)


def test_a_diverged_rezoom_into_a_reused_out_leaves_the_previous_bundle_untouched(tmp_path, monkeypatch):
    parent = parent_bundle(tmp_path)
    z = tmp_path / "z"
    first = zoom_mod.zoom(parent, z, window=1, root=tmp_path)
    assert first["fidelity"] == "ok"
    manifest_before = (z / "manifest.json").read_bytes()
    train_before = (z / "logs" / "train.jsonl").read_bytes()

    real = zoom_mod._compare_train_rows

    def _perturbed(mine, theirs):
        return real([{**mine[0], "end": mine[0]["end"] + 1.0}], theirs)

    monkeypatch.setattr(zoom_mod, "_compare_train_rows", _perturbed)
    with pytest.raises(zoom_mod.ZoomDivergence):
        zoom_mod.zoom(parent, z, window=2, root=tmp_path)

    assert (z / "manifest.json").read_bytes() == manifest_before, (
        "A diverged re-zoom into a reused out changed the previous successful zoom's manifest."
    )
    assert (z / "logs" / "train.jsonl").read_bytes() == train_before, (
        "A diverged re-zoom into a reused out changed the previous successful zoom's logs."
    )
    leftovers = [p for p in tmp_path.iterdir() if p.name.startswith("z.tmp-")]
    assert leftovers == [], f"A temporary zoom directory was left behind: {leftovers}."


def test_a_breakpoint_saved_during_a_diverged_window_is_still_reused_cleanly(tmp_path, monkeypatch):
    """Minor 4 investigation: a zoom that fails its own fidelity compare still leaves behind a
    breakpoint of the PREFIX up to the window's start, saved before the window itself ran. Since
    the monkeypatched divergence here only perturbs the post-hoc comparison of train rows, never
    the simulator state, that breakpoint is not poisoned: a later zoom of the same window, without
    the monkeypatch, must reuse it and succeed cleanly. If this test fails, the poisoning claim is
    real after all."""
    parent = parent_bundle(tmp_path)
    real = zoom_mod._compare_train_rows

    def _perturbed(mine, theirs):
        return real([{**mine[0], "end": mine[0]["end"] + 1.0}], theirs)

    monkeypatch.setattr(zoom_mod, "_compare_train_rows", _perturbed)
    with pytest.raises(zoom_mod.ZoomDivergence):
        zoom_mod.zoom(parent, tmp_path / "z1", window=2, root=tmp_path)

    saved = list((parent / "breakpoints").iterdir())
    assert len(saved) == 1, "The diverged attempt should still have left a breakpoint of its prefix."
    bp_path = saved[0]

    monkeypatch.undo()
    second = zoom_mod.zoom(parent, tmp_path / "z2", window=2, root=tmp_path)
    assert second["fidelity"] == "ok"
    assert second["from_breakpoint"] == str(bp_path), (
        "The second, unmonkeypatched attempt did not reuse the breakpoint the first, diverged attempt left behind."
    )
    assert len(list((parent / "breakpoints").iterdir())) == 1, (
        "No duplicate breakpoint should have been saved for the same window start."
    )


def test_resolve_window_rejects_window_given_with_t0(tmp_path):
    parent = parent_bundle(tmp_path)
    with pytest.raises(ValueError, match="window"):
        zoom_mod._resolve_window(parent, 1, 5.0, None)


def test_resolve_window_rejects_window_given_with_t1(tmp_path):
    parent = parent_bundle(tmp_path)
    with pytest.raises(ValueError, match="window"):
        zoom_mod._resolve_window(parent, 1, None, 5.0)


def test_resolve_window_rejects_neither_window_nor_a_full_t0_t1_pair(tmp_path):
    parent = parent_bundle(tmp_path)
    with pytest.raises(ValueError, match="either"):
        zoom_mod._resolve_window(parent, None, None, None)


def test_resolve_window_rejects_only_t0(tmp_path):
    parent = parent_bundle(tmp_path)
    with pytest.raises(ValueError, match="either"):
        zoom_mod._resolve_window(parent, None, 5.0, None)


def test_resolve_window_rejects_only_t1(tmp_path):
    parent = parent_bundle(tmp_path)
    with pytest.raises(ValueError, match="either"):
        zoom_mod._resolve_window(parent, None, None, 5.0)


def test_resolve_window_accepts_explicit_t0_and_t1(tmp_path):
    parent = parent_bundle(tmp_path)
    t0, t1, version = zoom_mod._resolve_window(parent, None, 1.0, 5.0)
    assert (t0, t1, version) == (1.0, 5.0, None)


def test_resolve_window_accepts_a_window_index(tmp_path):
    parent = parent_bundle(tmp_path)
    brief = json.loads((parent / "brief.json").read_text())
    t0, t1, version = zoom_mod._resolve_window(parent, 1, None, None)
    window = brief["windows"][1]
    assert (t0, t1, version) == (float(window["t0"]), float(window["t1"]), int(window["version"]))


def test_a_standard_level_zoom_writes_no_instance_detail_and_still_matches(tmp_path):
    parent = parent_bundle(tmp_path)
    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, level="standard", root=tmp_path)
    assert out["fidelity"] == "ok" and out["level"] == "standard" and out["readers"] is None
    bundle = Path(out["bundle"])
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["telemetry_level"] == "standard"
    assert not any(name.startswith("instance_detail") for name in manifest["streams"])
    assert (bundle / "brief.json").is_file()
    assert not (bundle / "diagnosis.json").exists()


def test_a_zoom_at_level_off_is_refused(tmp_path):
    parent = parent_bundle(tmp_path)
    with pytest.raises(ValueError, match="off"):
        zoom_mod.zoom(parent, tmp_path / "z", window=1, level="off", root=tmp_path)


STEP_COUNTER = """
from srl.diagnosis.readers import Reader, register_reader


@register_reader("zoom_test_step_count")
class StepCount(Reader):
    keys = ("zoom_test_step_count",)
    requires = ("rollout_step",)

    def read(self, ctx):
        return {"zoom_test_step_count": sum(1 for _ in ctx.store.iter("rollout_step"))}
"""


def test_a_reader_runs_on_the_zoom_and_writes_its_diagnosis(tmp_path):
    parent = parent_bundle(tmp_path)
    readers_dir = tmp_path / "workflow" / "analysis" / "experiments" / "readers"
    readers_dir.mkdir(parents=True, exist_ok=True)
    (readers_dir / "zoom_test_step_count.py").write_text(STEP_COUNTER)
    out = zoom_mod.zoom(
        parent,
        tmp_path / "z",
        window=1,
        readers=("zoom_test_step_count",),
        root=tmp_path,
        plugin_dir=readers_dir.parent,
    )
    bundle = Path(out["bundle"])
    diagnosis = json.loads((bundle / "diagnosis.json").read_text())
    rows = (bundle / "logs" / "rollout_step.jsonl").read_text().splitlines()
    assert diagnosis["zoom_test_step_count"] == len(rows)
    assert diagnosis["requested"] == ["zoom_test_step_count"]
    assert diagnosis["readers_failed"] == {}
    assert diagnosis["scratch_load_error"] is None
    assert out["readers"] == {"ran": ["zoom_test_step_count"], "skipped": {}, "failed": {}, "scratch_load_error": None}


def test_a_failed_cross_source_check_is_recorded_not_hidden(tmp_path, monkeypatch):
    import srl.diagnosis.readers as readers_pkg
    from srl.diagnosis.readers.base import CrossSourceCheckError

    def _fails(ctx, names):
        raise CrossSourceCheckError("the reconstruction disagrees with the streams")

    monkeypatch.setattr(readers_pkg, "run_readers", _fails)
    parent = parent_bundle(tmp_path)
    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, readers=("attribution",), root=tmp_path)
    assert out["fidelity"] == "ok"
    assert "disagrees" in out["readers"]["failed"]["attribution"]
    diagnosis = json.loads((Path(out["bundle"]) / "diagnosis.json").read_text())
    assert "disagrees" in diagnosis["readers_failed"]["attribution"] and diagnosis["requested"] == ["attribution"]


TIMELINE_READER = """
from srl.diagnosis.readers import Reader, register_reader


@register_reader("zoom_test_timelines")
class Timelines(Reader):
    keys = ("zoom_test_timelines",)
    requires = ("rollout_step",)

    def read(self, ctx):
        return {"zoom_test_timelines": len(ctx.timelines)}
"""


def test_a_reader_that_builds_the_reconstruction_leaves_its_checks_in_the_diagnosis(tmp_path):
    parent = parent_bundle(tmp_path)
    readers_dir = tmp_path / "workflow" / "analysis" / "experiments" / "readers"
    readers_dir.mkdir(parents=True, exist_ok=True)
    (readers_dir / "zoom_test_timelines.py").write_text(TIMELINE_READER)
    out = zoom_mod.zoom(
        parent,
        tmp_path / "z",
        window=0,
        readers=("zoom_test_timelines",),
        root=tmp_path,
        plugin_dir=readers_dir.parent,
    )
    assert out["readers"]["failed"] == {}
    diagnosis = json.loads((Path(out["bundle"]) / "diagnosis.json").read_text())
    assert diagnosis["readers_ran"] == ["zoom_test_timelines"]
    assert diagnosis["checks"]


BROKEN_READER = """
from srl.diagnosis.readers import Reader, register_reader


@register_reader("zoom_test_broken")
class Broken(Reader):
    keys = ("zoom_test_broken",)
    requires = ("rollout_step",)

    def read(self, ctx):
        raise KeyError("session_tick")
"""


def test_a_reader_that_raises_leaves_the_zoom_ok_and_the_other_readers_running(tmp_path):
    parent = parent_bundle(tmp_path)
    readers_dir = tmp_path / "workflow" / "analysis" / "experiments" / "readers"
    readers_dir.mkdir(parents=True, exist_ok=True)
    (readers_dir / "zoom_test_broken.py").write_text(BROKEN_READER)
    (readers_dir / "zoom_test_step_count.py").write_text(STEP_COUNTER)
    names = ("zoom_test_broken", "zoom_test_step_count")
    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, readers=names, root=tmp_path, plugin_dir=readers_dir.parent)
    assert out["fidelity"] == "ok"
    message = "KeyError: 'session_tick'"
    assert out["readers"] == {
        "ran": ["zoom_test_step_count"],
        "skipped": {},
        "failed": {"zoom_test_broken": message},
        "scratch_load_error": None,
    }
    bundle = Path(out["bundle"])
    diagnosis = json.loads((bundle / "diagnosis.json").read_text())
    rows = (bundle / "logs" / "rollout_step.jsonl").read_text().splitlines()
    assert diagnosis["readers_failed"] == {"zoom_test_broken": message}
    assert diagnosis["scratch_load_error"] is None
    assert diagnosis["readers_ran"] == ["zoom_test_step_count"]
    assert diagnosis["readers_skipped"] == {}
    assert diagnosis["zoom_test_step_count"] == len(rows)
    assert diagnosis["requested"] == list(names)
    assert (bundle / "brief.json").is_file()


BROKEN_ON_IMPORT_READER = """
raise RuntimeError("boom at import")
"""


def test_a_scratch_file_broken_on_import_does_not_fail_an_unrelated_reader(tmp_path):
    parent = parent_bundle(tmp_path)
    readers_dir = tmp_path / "workflow" / "analysis" / "experiments" / "readers"
    readers_dir.mkdir(parents=True, exist_ok=True)
    (readers_dir / "zoom_test_broken_import.py").write_text(BROKEN_ON_IMPORT_READER)
    (readers_dir / "zoom_test_step_count.py").write_text(STEP_COUNTER)
    names = ("zoom_test_broken_import", "zoom_test_step_count")
    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, readers=names, root=tmp_path, plugin_dir=readers_dir.parent)
    assert out["fidelity"] == "ok"
    assert out["readers"]["ran"] == ["zoom_test_step_count"]
    assert out["readers"]["failed"].keys() == {"zoom_test_broken_import"}
    assert out["readers"]["failed"]["zoom_test_broken_import"]
    scratch_error = out["readers"]["scratch_load_error"]
    assert scratch_error is not None and "zoom_test_broken_import.py" in scratch_error
    bundle = Path(out["bundle"])
    diagnosis = json.loads((bundle / "diagnosis.json").read_text())
    rows = (bundle / "logs" / "rollout_step.jsonl").read_text().splitlines()
    assert diagnosis["readers_ran"] == ["zoom_test_step_count"]
    assert diagnosis["zoom_test_step_count"] == len(rows)
    assert diagnosis["scratch_load_error"] == scratch_error


def test_naming_only_the_working_reader_still_reports_the_broken_scratch_file(tmp_path):
    parent = parent_bundle(tmp_path)
    readers_dir = tmp_path / "workflow" / "analysis" / "experiments" / "readers"
    readers_dir.mkdir(parents=True, exist_ok=True)
    (readers_dir / "zoom_test_broken_import.py").write_text(BROKEN_ON_IMPORT_READER)
    (readers_dir / "zoom_test_step_count.py").write_text(STEP_COUNTER)
    out = zoom_mod.zoom(
        parent,
        tmp_path / "z",
        window=1,
        readers=("zoom_test_step_count",),
        root=tmp_path,
        plugin_dir=readers_dir.parent,
    )
    assert out["fidelity"] == "ok"
    assert out["readers"]["ran"] == ["zoom_test_step_count"]
    assert out["readers"]["failed"] == {}
    scratch_error = out["readers"]["scratch_load_error"]
    assert scratch_error is not None and "zoom_test_broken_import.py" in scratch_error


def _inner_span(parent: Path) -> tuple[float, float]:
    """The middle of window 1, so neither bound is a training-step boundary."""
    window = json.loads((parent / "brief.json").read_text())["windows"][1]
    width = window["t1"] - window["t0"]
    return window["t0"] + 0.1 * width, window["t0"] + 0.9 * width


def test_an_explicit_span_lands_exactly_on_its_bounds(tmp_path):
    parent = parent_bundle(tmp_path)
    t0, t1 = _inner_span(parent)
    out = zoom_mod.zoom(parent, tmp_path / "z", t0=t0, t1=t1, root=tmp_path)
    assert out["fidelity"] == "ok"
    assert out["requested_t0"] == t0 and out["requested_t1"] == t1
    assert out["t0"] == t0 and out["t1"] == t1
    manifest = json.loads((Path(out["bundle"]) / "manifest.json").read_text())
    assert manifest["zoom"]["t0"] == out["t0"] and manifest["zoom"]["t1"] == out["t1"]
    assert manifest["zoom"]["requested_t0"] == t0 and manifest["zoom"]["requested_t1"] == t1
    assert manifest["span_s"] == pytest.approx(out["t1"] - out["t0"])


def test_a_repeat_of_the_same_span_starts_from_its_breakpoint_and_lands_the_same(tmp_path):
    parent = parent_bundle(tmp_path)
    t0, t1 = _inner_span(parent)
    first = zoom_mod.zoom(parent, tmp_path / "z1", t0=t0, t1=t1, root=tmp_path)
    second = zoom_mod.zoom(parent, tmp_path / "z2", t0=t0, t1=t1, root=tmp_path)
    assert first["from_breakpoint"] is None
    assert second["from_breakpoint"] is not None
    assert (second["t0"], second["t1"]) == (first["t0"], first["t1"])


def test_a_window_zoom_still_lands_exactly_on_its_window(tmp_path):
    parent = parent_bundle(tmp_path)
    window = json.loads((parent / "brief.json").read_text())["windows"][1]
    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, root=tmp_path)
    assert (out["t0"], out["t1"]) == (window["t0"], window["t1"])
    assert (out["requested_t0"], out["requested_t1"]) == (window["t0"], window["t1"])
