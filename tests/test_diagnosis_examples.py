"""The shipped examples must keep working, since they are what a new reader or probe is copied from."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest
from diagnosis_run_fixtures import run_mixed_verl
from test_telemetry_logging_neutral import _fingerprint, _sim

import srl.diagnosis.readers as readers
from srl._discovery import import_plugin_files
from srl.diagnosis.critical_path import group_by_group_id
from srl.diagnosis.readers import base
from srl.telemetry import JsonlStore
from srl.telemetry import probe as probe_module
from srl.telemetry.probe import attach_probes, build_probe

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "diagnosis"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"example_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_diagnose():
    return _load(ROOT / "workflow" / "analysis" / "scripts" / "diagnose.py")


diagnose = _load_diagnose()


@pytest.fixture
def registry(monkeypatch):
    """Isolated registries, so loading an example does not leak into other tests."""
    monkeypatch.setattr(base, "READER_REGISTRY", dict(base.READER_REGISTRY))
    monkeypatch.setattr(base, "_KEY_OWNER", dict(base._KEY_OWNER))
    monkeypatch.setattr(probe_module, "PROBE_REGISTRY", dict(probe_module.PROBE_REGISTRY))
    yield
    for name in [name for name in sys.modules if name.startswith("analysis_scratch.")]:
        del sys.modules[name]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Several groups per step, with members of a group finishing at different times."""
    sim, trace_dir = run_mixed_verl(
        tmp_path_factory.mktemp("example_run"), n_instances=2, batch_size=6, uneven_siblings=True
    )
    return diagnose.context(sim, trace_dir)


def test_the_train_wait_example_agrees_with_the_built_in_attribution(registry, run):
    _load(EXAMPLES / "train_wait_reader.py")
    result = base.run_readers(run, ["train_wait"])
    assert result.ran == ["train_wait"], f"The example did not run: {result.skipped!r}."

    by_version = {step.version: step for step in run.steps_}
    rows = result.sections["train_wait"]
    assert rows, "No idle step was reported."
    for row in rows:
        step = by_version[row["version"]]
        assert row["idle_s"] == pytest.approx(step.idle), f"Idle disagrees at version {row['version']}."
        assert row["latest"][0]["finished_at"] == pytest.approx(step.binding_complete_time), (
            f"The group that ended the wait at version {row['version']} is not the binding request's group."
        )
        assert row["latest"][0]["group_id"] == step.binding_group_id, "A different group was named as latest."
        finishes = [group["finished_at"] for group in row["latest"]]
        assert finishes == sorted(finishes, reverse=True), "The groups are not ordered latest first."
    assert max(len(row["latest"]) for row in rows) >= 3, (
        "No step had several open groups, so the ordering is untested."
    )

    by_group = group_by_group_id(run.timelines)
    by_version = {step.version: step for step in run.steps_}
    for row in rows:
        step = by_version[row["version"]]
        opened = step.start - step.idle
        really_open = [
            gid for gid in step.group_ids if max(line.complete_time for line in by_group[gid]) > opened + 1e-6
        ]
        assert row["groups_still_open_when_idle_began"] == len(really_open), (
            f"Version {row['version']} counts {row['groups_still_open_when_idle_began']} open groups, "
            f"the timelines say {len(really_open)}."
        )
        assert all(group["finished_at"] > opened for group in row["latest"]), "A group finished before the wait began."
    assert any(row["groups_still_open_when_idle_began"] < row["groups_in_batch"] for row in rows), (
        "No step had a group that finished before the wait began, so that filter is untested."
    )

    admitted: dict[int, set[float]] = {}
    for rec in run.store.iter("request"):
        if rec["event"] == "consume":
            admitted.setdefault(rec["group_id"], set()).add(rec["admit_time"])
    for row in rows:
        for group in row["latest"]:
            gid = group["group_id"]
            assert admitted[gid] == {group["admitted_at"]}, (
                f"Group {gid} was not admitted at one time: {admitted[gid]}."
            )
    for row in rows:
        for group in row["latest"]:
            members = by_group[group["group_id"]]
            assert group["finished_at"] == pytest.approx(max(m.complete_time for m in members)), (
                "A group is said to finish before its last member does."
            )


def test_the_solo_finish_example_never_claims_more_than_the_run_allows(registry, run):
    _load(EXAMPLES / "solo_finish_reader.py")
    result = base.run_readers(run, ["solo_finish"])
    assert result.ran == ["solo_finish"], f"The example did not run: {result.skipped!r}."
    rows = result.sections["solo_finish"]
    assert rows, "No idle step was reported."
    for row in rows:
        assert row["finished_alone_at"] <= row["finished_at"] + 1e-9, "Running alone finished later than observed."
        assert row["could_have_started_at"] <= row["step_started_at"] + 1e-9, "The step could only start later."
        assert row["recoverable_s"] == pytest.approx(row["step_started_at"] - row["could_have_started_at"]), row
        assert 0 <= row["recoverable_s"] <= row["idle_s"] + 1e-9, f"Recoverable time exceeds the idle time: {row!r}."

    by_group = group_by_group_id(run.timelines)
    steps = {step.version: step for step in run.steps_}
    for row in rows:
        step = steps[row["version"]]
        others = [
            line.complete_time for gid in step.group_ids for line in by_group[gid] if line.rid != row["binding_rid"]
        ]
        assert row["could_have_started_at"] >= max(others) - 1e-9, (
            "The step was said to start before another member finished."
        )
    assert any(row["could_have_started_at"] > row["finished_alone_at"] + 1e-9 for row in rows), (
        "No step was limited by a member other than the slowest, so that rule is untested."
    )


def test_the_solo_finish_example_is_skipped_with_the_reason_on_a_run_without_detail(registry, tmp_path):
    _load(EXAMPLES / "solo_finish_reader.py")
    _load(EXAMPLES / "train_wait_reader.py")
    sim, trace_dir = run_mixed_verl(tmp_path, instance_detail=False)
    result = base.run_readers(diagnose.context(sim, trace_dir), ["solo_finish", "train_wait"])
    assert result.ran == ["train_wait"], f"train_wait should still run without detail: {result!r}."
    assert "instance_detail" in result.skipped["solo_finish"], result.skipped


def test_the_ready_backlog_example_records_each_consume_and_publish_without_changing_the_run(registry, tmp_path):
    _load(EXAMPLES / "ready_backlog_probe.py")
    kwargs = {"log_telemetry": True, "instance_detail": True, "n_instances": 1, "kv_blocks": 120}
    plain = _sim(JsonlStore(tmp_path / "plain", overwrite=True), **kwargs).run()

    store = JsonlStore(tmp_path / "probed", overwrite=True)
    sim = _sim(store, **kwargs)
    bus = attach_probes(sim, [build_probe("ready_backlog")])
    probed = sim.run()
    store.close()

    assert _fingerprint(plain) == _fingerprint(probed), "The example probe changed the run."
    rows = list(JsonlStore(tmp_path / "probed").iter("probe/ready_backlog"))
    assert len(rows) == bus.records["ready_backlog"] > 0, "The probe wrote nothing."
    events = [row["event"] for row in rows]
    assert events.count("consume_batch") == events.count("publish_weights") == probed.versions_done, events
    assert all(row["requests_in_flight"] >= 0 and row["groups_ready"] >= 0 for row in rows), rows


def test_every_example_is_listed_in_the_directory_readme():
    names = {path.name for path in EXAMPLES.glob("*.py")}
    text = (EXAMPLES / "README.md").read_text() if (EXAMPLES / "README.md").is_file() else ""
    missing = sorted(name for name in names if name not in text)
    assert missing == [], f"examples/diagnosis/README.md does not mention {missing}."


def test_the_registered_defaults_still_exist():
    assert set(readers.DEFAULT_READERS) <= set(base.READER_REGISTRY), "A default reader is not registered."


def test_the_examples_work_when_copied_into_a_scratch_directory_as_the_readme_says(registry, run, tmp_path):
    for name, kind in (
        ("train_wait_reader", "readers"),
        ("solo_finish_reader", "readers"),
        ("ready_backlog_probe", "probes"),
    ):
        (tmp_path / kind).mkdir(exist_ok=True)
        shutil.copy(EXAMPLES / f"{name}.py", tmp_path / kind / f"{name}.py")

    diagnose.load_scratch(tmp_path)
    import_plugin_files(tmp_path / "probes", "analysis_scratch.probes")

    result = base.run_readers(run, ["train_wait", "solo_finish"])
    assert result.ran == ["train_wait", "solo_finish"], f"The copied readers did not run: {result!r}."
    assert "ready_backlog" in probe_module.PROBE_REGISTRY, "The copied probe did not register."


def test_the_walkthrough_script_runs_and_shows_the_order_the_guide_describes():
    import subprocess

    done = subprocess.run(
        [sys.executable, str(EXAMPLES / "how_it_plugs_in.py")], capture_output=True, text=True, cwd=ROOT, timeout=120
    )
    assert done.returncode == 0, f"The walkthrough failed: {done.stderr[-600:]}"
    lines = [line.strip() for line in done.stdout.splitlines()]
    first_start = next(i for i, line in enumerate(lines) if line.startswith("[original] _publish_weights starts"))
    assert not any(line.startswith("[probe]") for line in lines[:first_start]), "The probe ran before the original."
    assert lines[first_start + 1].startswith("[original] _publish_weights ends"), lines[first_start : first_start + 3]
    assert lines[first_start + 2].startswith("[probe]"), "The probe did not run right after the original returned."
    assert "Registered probes: []" in done.stdout and "Registered probes: ['demo_probe']" in done.stdout
    assert "Is the Simulator class itself unchanged? True" in done.stdout, "The class was modified."
    assert "Skipped: {'demo_needs_missing'" in done.stdout, "A reader with a missing stream was not skipped."
    assert "{'finished_per_instance': {0: 4, 1: 4}}" in done.stdout, "The reader's section is wrong."
