"""prepare.py: any bundle kind ends up with a brief and a plot. Two bundles get a diff.json."""

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
from diagnosis_fixtures import run_mixed
from git_fixtures import init_repo, run_git, write
from test_telemetry_logging_neutral import _sim
from workspace_fixtures import GITIGNORE, identity, new, this_code

from srl.simulator.measure import gated_values
from srl.telemetry import JsonlStore
from srl.telemetry.manifest import read_manifest, write_manifest

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent


def _load():
    path = ROOT / "workflow" / "analysis" / "scripts" / "prepare.py"
    spec = importlib.util.spec_from_file_location("prepare", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["prepare"] = module
    spec.loader.exec_module(module)
    return module


prepare_mod = _load()

# `prepare.py`'s `subprocess.run` is redirected to an in-process build by the autouse
# `_prepare_sides_in_process` fixture in `conftest.py`, shared by every test file that reaches
# `prepare()`, so this file does not set that up itself.


def _make_bundle(tmp_path, name, span_s=50.0, config=None):
    bundle_dir = tmp_path / name
    run_mixed(bundle_dir)
    write_manifest(bundle_dir, source="sim", level="full", config=config, n_instances=1, span_s=span_s, gated=None)
    return bundle_dir


def _args(**over):
    base = dict(question="why is the span long", workspace=None,
                row=None, script=None, output=None, bundle_source=None, override=[],
                ref_workspace=None, ref_row=None, ref_script=None, ref_output=None,
                ref_bundle_source=None, ref_override=[],
                expect=None, out=None)
    base.update(over)
    return argparse.Namespace(**base)


DRIVER = f"""
import sys
sys.path.insert(0, {str(TESTS)!r})
from test_telemetry_logging_neutral import _sim
from srl.telemetry import JsonlStore


def build(spec, output_dir=None):
    store = JsonlStore(output_dir, overwrite=True)
    sim = _sim(store, level="full", n_instances=1, kv_blocks=120)
    return sim, 1
"""


def _row_summary(workspace: Path) -> Path:
    """Write a `summary.json` whose one row re-runs through a driver like `DRIVER`.

    The row shape a validate sweep would have written: the gated measurements alongside
    `row_id` and `rerun`, which is all `prepare.py --row` needs to find and re-run it.
    """
    (workspace / "driver.py").write_text(DRIVER)
    store = JsonlStore(workspace / "sweep", overwrite=True)
    sim = _sim(store, level="full", n_instances=1, kv_blocks=120)
    result = sim.run()
    store.close()
    row = {
        **gated_values(sim, result, 1),
        "row_id": "r1",
        "rerun": {"script": "driver.py", "spec": {}},
        "code": this_code(),
    }
    summary_path = workspace / "summary.json"
    summary_path.write_text(json.dumps({"rows": [row]}))
    return summary_path


def test_an_existing_bundle_is_used_in_place_and_gains_a_brief_and_a_plot(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    assert read_manifest(bundle_dir)["config"] is None
    session = prepare_mod.prepare(_args(output=bundle_dir, out=tmp_path / "session1"))
    assert session["bundle"] == str(bundle_dir)
    assert (bundle_dir / "brief.json").is_file()
    assert (bundle_dir / "plots" / "instance_load.png").is_file()
    assert session["bundle_replayable"] is False
    assert session["ref_bundle"] is None and session["diff"] is None


def test_a_bundle_whose_manifest_carries_a_config_is_zoomable(tmp_path):
    config = {"script": "driver.py", "spec": {}}
    bundle_dir = _make_bundle(tmp_path, "a", config=config)
    assert read_manifest(bundle_dir)["config"] == config
    session = prepare_mod.prepare(_args(output=bundle_dir, out=tmp_path / "session1"))
    assert session["bundle_replayable"] is True


def test_two_bundles_produce_a_diff_and_a_complete_session(tmp_path):
    a = _make_bundle(tmp_path, "a")
    b = _make_bundle(tmp_path, "b", span_s=60.0)
    assert read_manifest(b)["config"] is None
    out = tmp_path / "session"
    session = prepare_mod.prepare(_args(output=a, ref_output=b, out=out))
    assert session["ref_bundle"] == str(b)
    assert session["ref_bundle_replayable"] is False
    diff = json.loads((out / "diff.json").read_text())
    assert diff["run"]["span_s"]["a"] == 50.0 and diff["run"]["span_s"]["b"] == 60.0
    assert json.loads((out / "session.json").read_text()) == session


def test_an_expect_string_is_written_verbatim(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    out = tmp_path / "session"
    session = prepare_mod.prepare(_args(output=bundle_dir, expect="throughput should not regress", out=out))
    assert Path(session["expect"]).read_text() == "throughput should not regress"


def test_an_expect_string_longer_than_a_filename_does_not_crash(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    out = tmp_path / "session"
    long_text = "the span should not regress " * 20  # well past NAME_MAX (255 bytes on ext4)
    session = prepare_mod.prepare(_args(output=bundle_dir, expect=long_text, out=out))
    assert Path(session["expect"]).read_text() == long_text


def test_an_expect_file_path_is_read_not_copied_verbatim(tmp_path):
    expect_file = tmp_path / "expect_source.txt"
    expect_file.write_text("the KV gate should bind in every window")
    bundle_dir = _make_bundle(tmp_path, "a")
    out = tmp_path / "session"
    session = prepare_mod.prepare(_args(output=bundle_dir, expect=str(expect_file), out=out))
    assert Path(session["expect"]).read_text() == "the KV gate should bind in every window"


def test_a_converted_real_bundle_is_not_replayable(tmp_path):
    # A psrl-sourced bundle: write_manifest with source="psrl" directly, bypassing the real
    # converter (covered by Stage 1's own tests), to check prepare's own replayable flag.
    bundle_dir = tmp_path / "real"
    bundle_dir.mkdir()
    (bundle_dir / "logs").mkdir()
    write_manifest(bundle_dir, source="psrl", level=None, config=None, n_instances=1, span_s=10.0, gated=None)
    assert read_manifest(bundle_dir)["source"] == "psrl"
    session = prepare_mod.prepare(_args(output=bundle_dir, out=tmp_path / "session"))
    assert session["bundle_replayable"] is False


def test_the_question_is_required(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    with pytest.raises(SystemExit):
        prepare_mod.main(["--output", str(bundle_dir), "--out", str(tmp_path / "s")])


def test_the_question_is_recorded_in_the_session(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    session = prepare_mod.prepare(_args(output=bundle_dir, out=tmp_path / "s",
                                         question="why does cap 256 hang"))
    assert session["question"] == "why does cap 256 hang"


def test_prepare_side_is_launched_by_an_absolute_main_checkout_path(tmp_path, prepare_commands):
    """The analysis tool is always this checkout's tool, applied to whichever workspace holds the srl."""
    bundle_dir = _make_bundle(tmp_path, "a")
    prepare_mod.prepare(_args(output=bundle_dir, out=tmp_path / "s"))
    script = next(a for cmd in prepare_commands for a in cmd if str(a).endswith("prepare_side.py"))
    assert Path(script).is_absolute()
    assert Path(script) == prepare_mod.ROOT / "workflow" / "analysis" / "scripts" / "prepare_side.py"


def test_a_side_runs_in_its_named_workspace_and_never_pins_a_commit():
    assert prepare_mod._target("alpha") == ["alpha"]
    assert prepare_mod._target(None) == ["root"]
    assert not hasattr(prepare_mod, "_row")


def test_each_side_records_its_own_fingerprint(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    ref_dir = _make_bundle(tmp_path, "b")
    session = prepare_mod.prepare(_args(output=bundle_dir, ref_output=ref_dir,
                                         workspace="root", ref_workspace="root", out=tmp_path / "s"))
    assert "bundle_fingerprint" in session and "ref_bundle_fingerprint" in session
    assert "bundle_commit" not in session


def test_a_script_is_used_at_the_path_given(tmp_path):
    """`--script` is resolved to an absolute path once, by `_resolve_paths`, and never re-resolved."""
    script = tmp_path / "run.sh"
    script.write_text("echo hi\n")
    args = prepare_mod._build_parser().parse_args(
        ["--script", "run.sh", "--question", "q", "--out", str(tmp_path / "s")]
    )
    prepare_mod._resolve_paths(args)
    assert args.script.is_absolute()


def test_the_bundle_flag_is_rejected_as_unrecognized_not_absorbed_by_bundle_source(tmp_path):
    """Regression: without `allow_abbrev=False`, argparse's prefix matching would silently treat
    the retired `--bundle` as an abbreviation of `--bundle-source` (the only flag it is an
    unambiguous prefix of), producing a confusing "invalid choice" error about `--bundle-source`'s
    `{verl,psrl}` choices instead of a clear "unrecognized arguments" naming `--bundle` itself.
    """
    with pytest.raises(SystemExit):
        prepare_mod.main(["--bundle", "/tmp/x", "--out", str(tmp_path / "s"), "--question", "why"])


def test_resolve_paths_makes_every_path_shaped_argument_absolute(tmp_path, monkeypatch):
    """Each side's subprocess runs with cwd set to that side's own pinned tree (`identity.launch`), not
    the orchestrator's cwd, so a relative `--out`/`--row`/`--script`/`--output` would resolve to a
    different place in each context. `main()` must resolve every one of them, right after parsing,
    before any side is pinned.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    (tmp_path / "run.sh").write_text("#!/bin/sh\n")
    args = _args(out=Path("out_dir"), output=Path("x"), ref_output=Path("y"),
                 script=Path("run.sh"), row="summary.json#r1")
    prepare_mod._resolve_paths(args)
    assert args.out.is_absolute() and args.out == (tmp_path / "out_dir").resolve()
    assert args.output == (tmp_path / "x").resolve()
    assert args.ref_output == (tmp_path / "y").resolve()
    assert args.script == (tmp_path / "run.sh").resolve()
    assert args.row == f"{(tmp_path / 'summary.json').resolve()}#r1"


def test_two_sides_with_different_fingerprints_write_one_session(tmp_path, monkeypatch):
    """The whole point of per-side building: no shared-fingerprint check between the two sides.

    What belongs to `prepare.py` is that it performs no cross-check once each side reports its
    fingerprint. `_run_side` is monkeypatched only to swap in two distinct fingerprint values
    after a real build, rather than to fake the build itself.
    """
    bundle_dir = _make_bundle(tmp_path, "a")
    ref_dir = _make_bundle(tmp_path, "b")
    real_run_side = prepare_mod._run_side

    def fake_run_side(side, args, out_dir, root):
        result = real_run_side(side, args, out_dir, root)
        result["fingerprint"] = "ref-fingerprint" if side == "ref" else "subject-fingerprint"
        return result

    monkeypatch.setattr(prepare_mod, "_run_side", fake_run_side)
    session = prepare_mod.prepare(_args(output=bundle_dir, ref_output=ref_dir, out=tmp_path / "s"))
    assert session["bundle_fingerprint"] != session["ref_bundle_fingerprint"], (
        "The two sides were forced onto one fingerprint, so a cross-codebase comparison is impossible."
    )
    assert (tmp_path / "s" / "session.json").is_file()


def test_prepare_passes_each_sides_own_out_directly_to_prepare_side(tmp_path, monkeypatch):
    """Regression: `build_side` once hardcoded its own `<out>/bundle` internally, so a freshly
    built reference side landed its actual bundle one directory deeper than `prepare.py` expected.
    `prepare.py` is responsible for passing each side's own `--out`; this checks the command
    `_run_side` builds, not `build_side`'s own (already covered) path handling.
    """

    def fake_run(argv, **kwargs):
        cut = argv.index("--")
        command = argv[cut + 1 :]
        out_dir = Path(command[command.index("--out") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "side.json").write_text(
            json.dumps({"bundle": str(out_dir), "replayable": False, "script": None, "fingerprint": None})
        )
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(prepare_mod, "subprocess", types.SimpleNamespace(run=fake_run))
    bundle_dir = _make_bundle(tmp_path, "a")
    out = tmp_path / "session"
    session = prepare_mod.prepare(_args(output=bundle_dir, ref_output=bundle_dir, out=out))
    assert session["ref_bundle"] == str(out / "ref_bundle")


def test_run_side_passes_prepare_side_and_diff_briefs_by_an_absolute_path_into_this_checkout(tmp_path, monkeypatch):
    """Regression guard for the opposite direction: the commands built for `prepare_side.py` and
    `diff_briefs.py` must each name the script by this checkout's own absolute path, not a path
    relative to `root`, since `root` may be a workspace that predates these scripts. This uses its
    own explicit, narrow monkeypatch of `subprocess.run`, independent of the autouse
    `_prepare_sides_in_process` fixture, because that fixture resolves the script by path
    regardless of absoluteness and so would not notice a regression back to a relative path.
    """

    captured = []

    def fake_run(argv, **kwargs):
        cut = argv.index("--")
        command = argv[cut + 1 :]
        captured.append(command[1])
        if "--out" in command:
            out_dir = Path(command[command.index("--out") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "side.json").write_text(
                json.dumps({"bundle": str(out_dir), "replayable": False, "script": None, "fingerprint": None})
            )
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(prepare_mod, "subprocess", types.SimpleNamespace(run=fake_run))
    bundle_dir = _make_bundle(tmp_path, "a")
    prepare_mod.prepare(_args(output=bundle_dir, ref_output=bundle_dir, out=tmp_path / "session"))

    assert len(captured) == 3, f"expected subject, ref and diff subprocess calls, got {captured!r}"
    for script_arg in captured:
        assert Path(script_arg).is_absolute(), (
            f"the orchestrator must pass an absolute path into this checkout, got {script_arg!r}"
        )
    scripts_dir = prepare_mod.ROOT / "workflow" / "analysis" / "scripts"
    assert captured[0] == captured[1] == str(scripts_dir / "prepare_side.py")
    assert captured[2] == str(scripts_dir / "diff_briefs.py")


def test_prepare_imports_no_srl(tmp_path):
    """Every srl import must happen inside a pinned subprocess, never in the orchestrator.

    A bare `"srl" not in source` check gives a false positive here: this file's own docstring and
    `--bundle-source` choices legitimately spell `psrl`, which contains the substring `srl`. The
    check is tightened to the two forms an import actually takes.
    """
    source = (ROOT / "workflow" / "analysis" / "scripts" / "prepare.py").read_text()
    assert "import srl" not in source and "from srl" not in source, (
        "prepare.py runs unpinned, so an srl import there would load whichever tree the "
        "editable install happens to point at."
    )


def test_prepare_builds_a_side_in_a_workspace_that_lacks_the_tool_through_a_real_subprocess(tmp_path, monkeypatch):
    """
    `prepare.py` launches `prepare_side.py` by an absolute path into its own checkout, so a workspace whose tree
    holds no analysis tool still builds a side, and that side records the fingerprint of the workspace it ran in.

    Every other test here stubs `subprocess.run`, which cannot tell an absolute path from one that only resolves
    inside the main checkout. This one runs the real `workspace run` chain against a throwaway repository.
    """
    monkeypatch.setattr(prepare_mod, "subprocess", subprocess)  # opt out of the conftest stand-in
    repo = init_repo(tmp_path / "repo")
    write(repo, ".gitignore", GITIGNORE)
    shutil.copytree(ROOT / "srl", repo / "srl", ignore=shutil.ignore_patterns("__pycache__"))
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "-m", "init")
    created = new(repo, "alpha")
    assert not (created.path / "workflow" / "analysis" / "scripts" / "prepare_side.py").exists()
    with (created.path / "srl" / "__init__.py").open("a") as handle:
        handle.write("# edited in the workspace only\n")

    bundle = _make_bundle(tmp_path, "bundle")
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["code"] = None
    manifest_path.write_text(json.dumps(manifest))

    session = prepare_mod.prepare(_args(output=bundle, workspace="alpha", out=tmp_path / "session"), root=repo)

    side = json.loads((tmp_path / "session" / "bundle" / "side.json").read_text())
    assert session["bundle_fingerprint"] == side["fingerprint"] == identity.fingerprint(created.path)
    assert side["fingerprint"] != identity.fingerprint(repo), "The side recorded the main checkout, not the workspace."
    assert (bundle / "brief.json").is_file()


def _script_that_reports(where: Path, bundle: Path, marker: Path) -> Path:
    """Write a simulate script that records its cwd and imported `srl`, then drops a ready bundle in `output_dir`."""
    where.parent.mkdir(parents=True, exist_ok=True)
    where.write_text(
        "#!/usr/bin/env bash\n"
        f'{sys.executable} -c "import os, srl; print(os.getcwd(), srl.__file__)" > {marker}\n'
        'for piece in $EXTRA_OVERRIDES; do case "$piece" in output_dir=*) out="${piece#output_dir=}";; esac; done\n'
        f'cp -r {bundle}/. "$out"/\n'
    )
    return where


def _real_chain_repo(tmp_path, monkeypatch):
    """A throwaway repository with a real `srl` and a dev workspace `alpha`, and the real `workspace run` chain."""
    monkeypatch.setattr(prepare_mod, "subprocess", subprocess)  # opt out of the conftest stand-in
    repo = init_repo(tmp_path / "repo")
    write(repo, ".gitignore", GITIGNORE)
    shutil.copytree(ROOT / "srl", repo / "srl", ignore=shutil.ignore_patterns("__pycache__"))
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "-m", "init")
    created = new(repo, "alpha")
    bundle = _make_bundle(tmp_path, "bundle")
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["code"] = None
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    return repo, created.path, bundle


@pytest.mark.parametrize("lies_in", ["the workspace", "no checkout"])
def test_a_script_side_runs_with_its_cwd_in_the_pinned_workspace_through_a_real_subprocess(
    tmp_path, monkeypatch, lies_in
):
    """
    `--script` runs with the pinned workspace as its cwd and imports that workspace's `srl`, whether the script
    lies inside the workspace (nested in the main checkout) or in no checkout at all.

    The conftest stand-in runs a side in this process, so only a real `workspace run` chain can see which
    directory the script is started in.
    """
    repo, alpha, bundle = _real_chain_repo(tmp_path, monkeypatch)
    marker = tmp_path / "marker.txt"
    place = alpha / "examples" / "sim.sh" if lies_in == "the workspace" else tmp_path / "loose" / "sim.sh"
    script = _script_that_reports(place, bundle, marker)

    prepare_mod.prepare(_args(script=script, workspace="alpha", out=tmp_path / "session"), root=repo)

    cwd, srl_file = marker.read_text().split()
    assert Path(cwd).resolve() == alpha.resolve(), "The script started in another checkout than the pinned one."
    assert Path(srl_file).resolve().is_relative_to(alpha.resolve())


def test_a_script_in_the_main_checkout_is_refused_before_it_runs_when_the_workspace_is_another(
    tmp_path, monkeypatch, capfd
):
    """A script roots itself to its own checkout, so `--workspace alpha` with a main-checkout script is refused."""
    repo, alpha, bundle = _real_chain_repo(tmp_path, monkeypatch)
    marker = tmp_path / "marker.txt"
    script = _script_that_reports(repo / "examples" / "sim.sh", bundle, marker)

    with pytest.raises(SystemExit):
        prepare_mod.prepare(_args(script=script, workspace="alpha", out=tmp_path / "session"), root=repo)

    err = capfd.readouterr().err
    assert f"The script {script.resolve()} lies in the checkout {repo.resolve()}, not in the pinned workspace" in err
    assert str(alpha.resolve()) in err
    assert "pass that workspace's copy of it" in err
    assert not marker.exists(), "The script ran although the pre-flight should have refused it."


def test_a_failed_side_ends_with_one_line_naming_the_side_the_workspace_and_the_exit_code(tmp_path, monkeypatch):
    """The side's own stderr says why, so the orchestrator adds one line instead of a second traceback."""
    failed = types.SimpleNamespace(run=lambda argv, **kwargs: subprocess.CompletedProcess(argv, 3))
    monkeypatch.setattr(prepare_mod, "subprocess", failed)
    args = _args(ref_script=tmp_path / "ref.sh", ref_workspace="alpha")

    with pytest.raises(SystemExit) as caught:
        prepare_mod._run_side("ref", args, tmp_path / "out", ROOT)

    message = str(caught.value)
    assert message == f"The ref side {tmp_path / 'ref.sh'} failed in workspace alpha with exit code 3."
