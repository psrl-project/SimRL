"""Figures are looked up by name, so one can be added as a file, and an expensive one is drawn only on request."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import importlib.util

import pytest
from diagnosis_run_fixtures import run_mixed_verl

from srl._discovery import import_package_modules
from srl.diagnosis.fleet import idle_windows, instance_imbalance
from srl.visualizer import diagnosis as viz
from srl.visualizer.diagnosis import FIGURE_REGISTRY, DiagnosisPlotter, register_figure

ROOT = Path(__file__).resolve().parents[1]


def _load_diagnose():
    path = ROOT / "workflow" / "analysis" / "scripts" / "diagnose.py"
    spec = importlib.util.spec_from_file_location("diagnose_script_figs", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["diagnose_script_figs"] = module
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


def _plotter(ctx, out_dir: Path) -> DiagnosisPlotter:
    return DiagnosisPlotter(
        store=ctx.store,
        timelines=ctx.timelines,
        steps_=ctx.steps_,
        windows=idle_windows(ctx.store, ctx.steps_, ctx.timelines, ctx.staleness_horizon),
        imbalance=instance_imbalance(ctx.store),
        out_dir=out_dir,
    )


@pytest.fixture
def registry(monkeypatch):
    """An isolated copy of the registry, so a test can register without leaking."""
    monkeypatch.setattr(viz, "FIGURE_REGISTRY", dict(viz.FIGURE_REGISTRY))
    return viz.FIGURE_REGISTRY


def test_the_four_built_in_figures_are_registered_with_their_cost():
    costs = {name: spec.cost for name, spec in FIGURE_REGISTRY.items()}
    for name, cost in {
        "critical_path": "low",
        "binding_requests": "high",
        "buffers": "low",
        "idle_windows": "low",
    }.items():
        assert costs.get(name) == cost, f"Figure {name!r} has cost {costs.get(name)!r}, expected {cost!r}."


def test_the_default_leaves_out_the_expensive_figure(run, tmp_path):
    names = {path.name for path in _plotter(run[2], tmp_path).plot()}
    assert names == {"critical_path.png", "buffers.png", "idle_windows.png"}, f"Unexpected figures: {names!r}."


def test_naming_the_expensive_figure_draws_only_it(run, tmp_path):
    names = [path.name for path in _plotter(run[2], tmp_path).plot(["binding_requests"])]
    assert names == ["binding_requests.png"], f"Unexpected figures: {names!r}."


def test_plot_all_draws_every_registered_figure_including_the_expensive_one(run, tmp_path):
    names = {path.name for path in _plotter(run[2], tmp_path).plot_all()}
    assert "binding_requests.png" in names and len(names) == len(FIGURE_REGISTRY), f"Unexpected: {names!r}."


def test_an_unknown_figure_lists_the_available_ones(run, tmp_path):
    with pytest.raises(KeyError, match="critical_path"):
        _plotter(run[2], tmp_path).plot(["not_a_figure"])


def test_a_duplicate_figure_name_is_refused(registry):
    with pytest.raises(ValueError, match="already registered"):
        register_figure("critical_path")(lambda plotter: Path("x"))


def test_an_unknown_cost_is_refused(registry):
    with pytest.raises(ValueError, match="cost"):
        register_figure("odd_cost", cost="medium")(lambda plotter: Path("x"))


def test_a_registered_expensive_figure_is_skipped_by_default_and_drawn_when_named(registry, run, tmp_path):
    drawn: list[str] = []
    register_figure("slow_one", cost="high")(lambda plotter: drawn.append("slow_one") or Path("slow_one.png"))
    plotter = _plotter(run[2], tmp_path)
    plotter.plot()
    assert drawn == [], "A high cost figure was drawn by default."
    plotter.plot(["slow_one"])
    assert drawn == ["slow_one"], "A high cost figure was not drawn when named."


def test_a_figure_module_dropped_into_a_package_registers_and_renders(monkeypatch, registry, run, tmp_path):
    pkg = tmp_path / "plug_figs"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "queue_depth.py").write_text(
        "from srl.visualizer.diagnosis import register_figure\n\n"
        "@register_figure('queue_depth')\n"
        "def render(plotter):\n"
        "    return plotter.placeholder('queue_depth.png', 'dropped in')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import_package_modules("plug_figs", [str(pkg)])
    assert "queue_depth" in viz.FIGURE_REGISTRY, "The dropped-in figure did not register."
    paths = _plotter(run[2], tmp_path / "out").plot(["queue_depth"])
    assert paths[0].is_file() and paths[0].stat().st_size > 0, "The dropped-in figure was not written."


def test_importing_the_plotter_imports_the_figures_package():
    """Checked in a fresh process, since another test may already have imported the package."""
    code = "import sys, srl.visualizer.diagnosis; print('srl.visualizer.figures' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT)
    assert out.stdout.strip() == "True", f"The figures package was not imported: {out.stdout!r} {out.stderr!r}."


def test_write_draws_only_the_requested_figures(run, tmp_path):
    sim, trace_dir, _ = run
    diagnose.write(sim, trace_dir, tmp_path, {"row_id": "p/arm"}, "test", figures=["critical_path"])
    written = sorted(path.name for path in (tmp_path / "figures").iterdir())
    assert written == ["critical_path.png"], f"Unexpected figures: {written!r}."


def test_write_by_default_skips_the_expensive_figure(run, tmp_path):
    sim, trace_dir, _ = run
    diagnose.write(sim, trace_dir, tmp_path, {"row_id": "p/arm"}, "test")
    written = {path.name for path in (tmp_path / "figures").iterdir()}
    assert "binding_requests.png" not in written and "critical_path.png" in written, f"Unexpected: {written!r}."
