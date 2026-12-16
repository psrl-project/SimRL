"""Tests that SimPlotter renders correctly from a JsonlStore, with no SimResult involved."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest

from srl.cost.rollout import UnifiedRoofline
from srl.policy.psrl import PSRLPolicy
from srl.simulator import SimConfig, Simulator
from srl.telemetry.store import JsonlStore
from srl.visualizer.plots import _BLUE, SimPlotter, load_layout
from srl.workload.distributions import uniform
from srl.workload.grouped import GroupedWorkload

pytestmark = pytest.mark.core


def _simulate_into_store(tmp_path, n_instances=2):
    store = JsonlStore(tmp_path / "logs")
    cost = UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)
    cfg = SimConfig(
        batch_size=4,
        staleness_horizon=2,
        n_versions=5,
        n_instances=n_instances,
        workload=GroupedWorkload.from_lengths([512], uniform(80, 50, 120, seed=1)),
    )
    sim = Simulator(
        rollout_cost=cost,
        policy=PSRLPolicy(),
        cfg=cfg,
        store=store,
    )
    sim.run()
    store.close()
    return store


class TestPlotAllFromRealRun:
    def test_plot_all_produces_one_png_per_plot(self, tmp_path):
        store = _simulate_into_store(tmp_path)
        plotter = SimPlotter(store, tmp_path / "plots")
        paths = plotter.plot_all()
        assert len(paths) == 7
        for p in paths:
            assert p.exists()
            assert p.stat().st_size > 0

    def test_instance_load_has_one_subplot_per_instance(self, tmp_path):
        store = _simulate_into_store(tmp_path, n_instances=3)
        plotter = SimPlotter(store, tmp_path / "plots")
        plotter.plot_instance_load()
        assert plotter._instance_ids() == [0, 1, 2]

    def test_reopening_store_readonly_still_plots(self, tmp_path):
        """A `srl-plot`-style re-render against a fresh JsonlStore over the same logs dir."""
        _simulate_into_store(tmp_path)
        reopened = JsonlStore(tmp_path / "logs")
        plotter = SimPlotter(reopened, tmp_path / "plots2")
        paths = plotter.plot_all()
        for p in paths:
            assert p.exists()


class TestPlotAllFromFixtureStore:
    """Hand-built store exercising the plot code without running a simulation."""

    def _build_fixture(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        store.write("train", t=1.0, start=0.0, end=1.0, dt=1.0, version=1, batch_size=2)
        store.write("train", t=3.0, start=2.0, end=3.0, dt=1.0, version=2, batch_size=2)

        store.write(
            "instance/0", t=0.0, instance_id=0, num_running_reqs=0, num_waiting_reqs=2,
            kv_cache_usage=0.0,
        )
        store.write(
            "instance/0", t=0.5, instance_id=0, num_running_reqs=2, num_waiting_reqs=0,
            kv_cache_usage=0.2,
        )
        store.write(
            "instance/0", t=1.5, instance_id=0, num_running_reqs=1, num_waiting_reqs=0,
            kv_cache_usage=0.15,
        )

        store.write(
            "rollout_step", t=0.5, instance_id=0, phase="prefill", steps=1,
            n_prefill=1024, n_decode=0, n_tokens=1024, dt=0.5, saturated=True, saturated_steps=1,
        )
        store.write(
            "rollout_step", t=1.5, instance_id=0, phase="decode", steps=10,
            n_prefill=0, n_decode=20, n_tokens=20, dt=0.1, saturated=False, saturated_steps=0,
        )

        store.write(
            "request", t=0.0, event="admit", rid=0, instance_id=0, admit_time=0.0,
            dispatch_time=0.0, complete_time=None, consume_version=None,
            prompt_len=512, target_len=50, generated=0, ctx=512, v_traj=0, v_min=0, v_max=0,
            num_preemptions=0, num_aborts=0,
        )
        store.write(
            "request", t=1.5, event="complete", rid=0, instance_id=0, admit_time=0.0,
            dispatch_time=0.0, complete_time=1.5, consume_version=None,
            prompt_len=512, target_len=50, generated=50, ctx=562, v_traj=0, v_min=0, v_max=0,
            num_preemptions=0, num_aborts=0,
        )
        store.write(
            "request", t=3.0, event="consume", rid=0, instance_id=0, admit_time=0.0,
            dispatch_time=0.0, complete_time=1.5, consume_version=2,
            prompt_len=512, target_len=50, generated=50, ctx=562, v_traj=0, v_min=0, v_max=1,
            num_preemptions=0, num_aborts=0,
        )
        store.close()
        return store

    def test_all_plots_render(self, tmp_path):
        store = self._build_fixture(tmp_path)
        plotter = SimPlotter(store, tmp_path / "plots")
        paths = plotter.plot_all()
        assert len(paths) == 7
        for p in paths:
            assert p.exists()
            assert p.stat().st_size > 0

    def test_staleness_distribution_reflects_one_consume_row(self, tmp_path):
        store = self._build_fixture(tmp_path)
        plotter = SimPlotter(store, tmp_path / "plots")
        # consume_version=2, v_min=0, v_max=1 -> true staleness 2, reported staleness 1.
        consume_rows = plotter._consume_rows()
        assert len(consume_rows) == 1
        r = consume_rows[0]
        assert r["consume_version"] - r["v_min"] == 2
        assert r["consume_version"] - r["v_max"] == 1


class TestEmptyStore:
    """No telemetry logged at all (e.g. Simulator constructed without a store)."""

    def test_plot_all_does_not_raise_and_still_writes_placeholders(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        plotter = SimPlotter(store, tmp_path / "plots")
        paths = plotter.plot_all()
        assert len(paths) == 7
        for p in paths:
            assert p.exists()


class TestTrainPhaseBand:
    """The band splits into recompute/train/sync, shared by simulated and real runs."""

    def _store_with_train(self, tmp_path, **phase_times):
        store = JsonlStore(tmp_path / "logs", overwrite=True)
        store.write("train", t=10.0, start=0.0, end=10.0, dt=10.0, version=1, **phase_times)
        store.write(
            "instance/0", t=0.0, instance_id=0, num_running_reqs=1, num_waiting_reqs=0,
            kv_cache_usage=0.1,
        )
        store.close()
        return JsonlStore(tmp_path / "logs")

    def test_all_three_phases_are_drawn_in_order(self, tmp_path):
        store = self._store_with_train(
            tmp_path, recompute_time=2.0, train_time=7.0, sync_time=1.0
        )
        plotter = SimPlotter(store, tmp_path / "plots")
        spans = plotter._train_phase_spans()
        assert [(label, start, end) for start, end, label, _ in spans[0]] == [
            ("recompute", 0.0, 2.0),
            ("train", 2.0, 9.0),
            ("sync", 9.0, 10.0),
        ]
        assert plotter._train_start_events() == [(0.0, 1)]

    def test_a_zero_width_phase_is_omitted_rather_than_widening_its_neighbour(self, tmp_path):
        """The simulator does not model recompute, and that gap must stay visible."""
        store = self._store_with_train(
            tmp_path, recompute_time=0.0, train_time=10.0, sync_time=0.0
        )
        spans = SimPlotter(store, tmp_path / "plots")._train_phase_spans()
        assert [label for _, _, label, _ in spans[0]] == ["train"]

    def test_unattributed_time_is_charged_to_train(self, tmp_path):
        """A train row predating the phase fields still covers its whole block."""
        store = self._store_with_train(tmp_path)
        spans = SimPlotter(store, tmp_path / "plots")._train_phase_spans()
        assert spans[0] == [(0.0, 10.0, "train", _BLUE)]

    def test_the_figure_renders_with_a_split_band(self, tmp_path):
        store = self._store_with_train(
            tmp_path, recompute_time=2.0, train_time=7.0, sync_time=1.0
        )
        path = SimPlotter(store, tmp_path / "plots").plot_instance_load()
        assert path.exists() and path.stat().st_size > 0


class TestGatewayRow:
    """The router queue row appears only for a run that recorded one."""

    def _store(self, tmp_path, with_gateway: bool):
        store = JsonlStore(tmp_path / "logs", overwrite=True)
        store.write("train", t=10.0, start=0.0, end=10.0, dt=10.0, version=1, train_time=10.0)
        store.write(
            "instance/0", t=0.0, instance_id=0, num_running_reqs=1, num_waiting_reqs=0,
            kv_cache_usage=0.1,
        )
        if with_gateway:
            store.write("gateway", t=0.0, queue_len=5, pending_request_num=5, running_request_num=8)
        store.close()
        return JsonlStore(tmp_path / "logs")

    def test_absent_for_a_simulation(self, tmp_path):
        plotter = SimPlotter(self._store(tmp_path, with_gateway=False), tmp_path / "plots")
        assert plotter._gateway_rows() == []
        assert plotter.plot_instance_load().exists()

    def test_present_for_a_converted_real_run(self, tmp_path):
        plotter = SimPlotter(self._store(tmp_path, with_gateway=True), tmp_path / "plots")
        assert len(plotter._gateway_rows()) == 1
        assert plotter.plot_instance_load().exists()


class TestSCGCurve:
    """SCG(S) curve: exact values, monotonicity, and graceful empty-data handling."""

    def _store_with_staleness(self, tmp_path, staleness_list: list[int]) -> JsonlStore:
        """Build a store with consume rows at the given staleness_true values."""
        store = JsonlStore(tmp_path / "logs")
        for i, s in enumerate(staleness_list):
            store.write(
                "request",
                t=float(i + 1),
                event="consume",
                rid=i,
                instance_id=0,
                admit_time=0.0,
                dispatch_time=0.0,
                complete_time=float(i + 1),
                consume_version=s,
                prompt_len=512,
                target_len=50,
                generated=50,
                ctx=562,
                v_traj=0,
                v_min=0,
                v_max=0,
                staleness_true=s,
                staleness_reported=s,
                num_preemptions=0,
                num_aborts=0,
            )
        store.close()
        return store

    def test_curve_values_are_exact(self, tmp_path):
        # staleness = [0, 0, 1, 2], max complete_time = 4.0
        # SCG(0) = 2/4 = 0.5, SCG(1) = 3/4 = 0.75, SCG(2) = 4/4 = 1.0
        xs, ys = SimPlotter._scg_curve_data([0, 0, 1, 2], span=4.0)
        assert xs == [0, 1, 2]
        assert ys == [0.5, 0.75, 1.0]

    def test_curve_is_non_decreasing_on_mixed_staleness(self, tmp_path):
        store = self._store_with_staleness(tmp_path, [0, 2, 1, 0, 3, 1])
        plotter = SimPlotter(store, tmp_path / "plots")
        path = plotter.plot_scg_curve()
        assert path.exists() and path.stat().st_size > 0

        # Verify monotonicity directly on the helper.
        staleness = [0, 2, 1, 0, 3, 1]
        xs, ys = plotter._scg_curve_data(staleness, span=float(len(staleness)))
        assert xs == list(range(max(staleness) + 1))
        for a, b in zip(ys, ys[1:]):
            assert b >= a, f"SCG curve not non-decreasing: {ys}"

    def test_no_consume_rows_produces_placeholder_not_exception(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        store.close()
        plotter = SimPlotter(store, tmp_path / "plots")
        path = plotter.plot_scg_curve()
        # _empty_placeholder writes a file. The important thing is no exception.
        assert path.exists()
        assert path.name == "scg_curve.png"

    def test_consume_rows_without_staleness_true_produce_placeholder(self, tmp_path):
        """Rows missing staleness_true are skipped. If none survive, a placeholder is returned."""
        store = JsonlStore(tmp_path / "logs")
        store.write(
            "request",
            t=1.0,
            event="consume",
            rid=0,
            instance_id=0,
            admit_time=0.0,
            dispatch_time=0.0,
            complete_time=1.0,
            consume_version=2,
            prompt_len=512,
            target_len=50,
            generated=50,
            ctx=562,
            v_traj=0,
            v_min=0,
            v_max=1,
            num_preemptions=0,
            num_aborts=0,
            # staleness_true intentionally absent. Simulates a pre-feature log.
        )
        store.close()
        plotter = SimPlotter(store, tmp_path / "plots")
        path = plotter.plot_scg_curve()
        assert path.exists()
        assert path.name == "scg_curve.png"



class TestAgenticTimeline:
    def _store_with_turn_events(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        for instance_id in (0, 1):
            for step, running in enumerate((2, 4, 3, 5)):
                store.write(
                    f"instance/{instance_id}",
                    t=float(step),
                    instance_id=instance_id,
                    num_running_reqs=running,
                    num_waiting_reqs=0,
                    kv_cache_usage=0.5,
                )
        for t, event in ((0.5, "park"), (1.5, "resume"), (2.5, "park"), (3.5, "resume")):
            store.write("request", t=t, event=event, rid=1, group_id=0, prompt_len=32)
        store.close()
        return JsonlStore(tmp_path / "logs")

    def test_renders_when_park_and_resume_events_exist(self, tmp_path):
        plotter = SimPlotter(self._store_with_turn_events(tmp_path), tmp_path / "plots")
        path = plotter.plot_agentic_timeline()
        assert path.exists() and path.stat().st_size > 0

    def test_running_total_sums_the_instances(self, tmp_path):
        plotter = SimPlotter(self._store_with_turn_events(tmp_path), tmp_path / "plots")
        _, totals = plotter._running_total_series()
        assert totals[0] == 4, "two instances running 2 each"
        assert totals[-1] == 10

    def test_placeholder_without_turn_events(self, tmp_path):
        store = _simulate_into_store(tmp_path)
        plotter = SimPlotter(store, tmp_path / "plots")
        path = plotter.plot_agentic_timeline()
        assert path.exists()


class TestAgentProxyRow:
    """The agent-proxy row appears only for a run that recorded an `agent` stream."""

    def test_the_layout_adds_one_row_per_present_component(self):
        assert load_layout(False, False, 2) == [0.35, 1, 1]
        assert load_layout(True, True, 2) == [0.5, 0.5, 0.35, 1, 1]
        assert load_layout(False, True, 1) == [0.5, 0.35, 1]

    def test_a_run_with_an_agent_stream_renders(self, tmp_path):
        store = JsonlStore(tmp_path / "logs", overwrite=True)
        for t, n in ((0.0, 0), (1.0, 2), (3.0, 1)):
            store.write(
                "instance/0", t=t, instance_id=0, tp=1, num_running_reqs=1, num_waiting_reqs=0,
                kv_cache_usage=0.1,
            )
            store.write("agent", t=t, n_in_tool=n, n_held=None, n_sessions=None, returns=0, continues=None, hangs=None)
        store.close()
        path = SimPlotter(JsonlStore(tmp_path / "logs"), tmp_path / "plots").plot_instance_load()
        assert path.is_file() and path.stat().st_size > 0

    def test_absent_for_a_run_without_an_agent_stream(self, tmp_path):
        """No `agent` stream falls back to the old two-row-per-instance layout."""
        store = JsonlStore(tmp_path / "logs", overwrite=True)
        store.write("train", t=1.0, start=0.0, end=1.0, dt=1.0, version=1, train_time=1.0)
        store.write(
            "instance/0", t=0.0, instance_id=0, num_running_reqs=1, num_waiting_reqs=0,
            kv_cache_usage=0.1,
        )
        store.close()
        plotter = SimPlotter(JsonlStore(tmp_path / "logs"), tmp_path / "plots")
        assert plotter._agent_rows() == []
        assert load_layout(bool(plotter._gateway_rows()), bool(plotter._agent_rows()), 1) == [0.35, 1]
        path = plotter.plot_instance_load()
        assert path.is_file() and path.stat().st_size > 0


class TestColocatedLoad:
    """A colocated step opens and closes with a GPU handover and covers every instance row."""

    def _store(self, tmp_path, colocated: bool):
        store = JsonlStore(tmp_path / "logs", overwrite=True)
        if colocated:
            # The train row is the step alone. The switches live in the two transitions that
            # bracket it, one taking the GPUs at 0.0 and one returning them at 10.0.
            store.write(
                "train", t=9.5, start=1.5, end=9.5, dt=8.0, version=1,
                recompute_time=2.0, train_time=5.0, sync_time=1.0,
            )
            store.write(
                "transition", t=0.0, version=0, reason="training",
                to_sleep=["rollout:0", "rollout:1"], to_wake=["training:0"], unchanged=[],
                ready={"training:0": 1.5}, from_shape="", to_shape="",
                n_interrupted=3, reprefill_tokens=900, weight_load=[], weight_load_until=None,
            )
            store.write(
                "transition", t=9.5, version=1, reason="publish",
                to_sleep=["training:0"], to_wake=["rollout:0", "rollout:1"], unchanged=[],
                ready={"training:0": 9.5, "rollout:0": 10.0, "rollout:1": 10.0},
                from_shape="", to_shape="", n_interrupted=0, reprefill_tokens=0,
                weight_load=[], weight_load_until=None,
            )
        else:
            store.write(
                "train", t=10.0, start=0.0, end=10.0, dt=10.0, version=1,
                recompute_time=2.0, train_time=5.0, sync_time=1.0,
            )
        for iid in (0, 1):
            store.write(
                f"instance/{iid}", t=0.0, instance_id=iid, num_running_reqs=2, num_waiting_reqs=0,
                kv_cache_usage=0.4,
            )
            if colocated:
                store.write(
                    "lifecycle", t=0.0, resource=f"rollout:{iid}", role="rollout", instance_id=iid,
                    state="sleeping",
                )
                store.write(
                    "lifecycle", t=10.0, resource=f"rollout:{iid}", role="rollout", instance_id=iid,
                    state="awake",
                )
        store.close()
        return JsonlStore(tmp_path / "logs")

    def test_the_handovers_bracket_the_band(self, tmp_path):
        spans = SimPlotter(self._store(tmp_path, True), tmp_path / "plots")._train_phase_spans()
        assert [(label, start, end) for start, end, label, _ in spans[0]] == [
            ("switch", 0.0, 1.5),
            ("recompute", 1.5, 3.5),
            ("train", 3.5, 8.5),
            ("sync", 8.5, 9.5),
            ("switch", 9.5, 10.0),
        ]

    def test_instance_rows_are_covered_only_when_colocated(self, tmp_path):
        colocated = SimPlotter(self._store(tmp_path / "a", True), tmp_path / "a" / "plots")
        covers = colocated._offline_cover_spans(0, colocated._train_phase_spans())
        assert covers[0][0] == 0.0 and covers[-1][1] == 10.0
        assert sum(end - start for start, end, _ in covers) == pytest.approx(10.0)
        disaggregated = SimPlotter(self._store(tmp_path / "b", False), tmp_path / "b" / "plots")
        assert disaggregated._offline_cover_spans(0, disaggregated._train_phase_spans()) == []

    def test_the_figure_renders(self, tmp_path):
        path = SimPlotter(self._store(tmp_path, True), tmp_path / "plots").plot_instance_load()
        assert path.exists() and path.stat().st_size > 0

    def _render_and_capture(self, tmp_path, monkeypatch, colocated: bool):
        """Render one figure and return it after the plotter closes it."""
        captured: dict[str, object] = {}
        monkeypatch.setattr(plt, "close", lambda fig=None: captured.setdefault("fig", fig))
        SimPlotter(self._store(tmp_path, colocated), tmp_path / "plots").plot_instance_load()
        return captured["fig"]

    @staticmethod
    def _rows(fig):
        primary = [ax for ax in fig.axes if ax.get_ylabel() == "# requests"]
        twins = [ax for ax in fig.axes if ax.get_ylabel() == "KV util"]
        return primary, twins

    def test_the_instance_legend_draws_on_the_axis_that_covers_it(self, tmp_path, monkeypatch):
        """The cover lives on the twin axis, so the legend must move there to stay legible."""
        fig = self._render_and_capture(tmp_path, monkeypatch, colocated=True)
        primary, twins = self._rows(fig)
        assert len(primary) == 2 and len(twins) == 2, "EXPECTED ONE PRIMARY AND ONE KV AXIS PER ROW."
        for ax, twin in zip(primary, twins):
            assert fig.axes.index(twin) > fig.axes.index(ax), "THE COVER AXIS MUST DRAW AFTER THE PRIMARY AXIS."
            assert twin.patches, "THE COLOCATED COVER MUST STILL BE DRAWN."
            assert twin.get_legend() is not None, "THE LEGEND MUST SIT ON THE COVER AXIS OR THE COVER HIDES IT."
            assert ax.get_legend() is None, "A LEGEND ON THE PRIMARY AXIS IS PAINTED OVER BY THE COVER."

    def test_a_disaggregated_row_keeps_its_legend_on_the_primary_axis(self, tmp_path, monkeypatch):
        fig = self._render_and_capture(tmp_path, monkeypatch, colocated=False)
        primary, twins = self._rows(fig)
        assert len(primary) == 2 and len(twins) == 2, "EXPECTED ONE PRIMARY AND ONE KV AXIS PER ROW."
        for ax, twin in zip(primary, twins):
            assert ax.get_legend() is not None, "A DISAGGREGATED ROW KEEPS ITS LEGEND ON THE PRIMARY AXIS."
            assert twin.get_legend() is None, "WITHOUT A COVER THE LEGEND MUST NOT MOVE."
            assert not twin.patches, "A DISAGGREGATED ROW MUST NOT DRAW A COVER."

    def test_the_cover_has_its_own_legend_entry(self, tmp_path, monkeypatch):
        fig = self._render_and_capture(tmp_path, monkeypatch, colocated=True)
        _, twins = self._rows(fig)
        labels = [text.get_text() for text in twins[0].get_legend().get_texts()]
        assert labels.count("GPU held by training") == 1, "THE COVER NEEDS ONE EXPLICIT LEGEND ENTRY."
        phase_labels = [text.get_text() for legend in fig.legends for text in legend.get_texts()]
        assert {"recompute", "train", "sync"} <= set(phase_labels), (
            "THE PHASE KEY MUST STILL BE ON THE FIGURE."
        )

    def test_a_disaggregated_row_has_no_cover_legend_entry(self, tmp_path, monkeypatch):
        fig = self._render_and_capture(tmp_path, monkeypatch, colocated=False)
        primary, _ = self._rows(fig)
        labels = [text.get_text() for text in primary[0].get_legend().get_texts()]
        assert "GPU held by training" not in labels, "WITHOUT A COVER THERE IS NOTHING TO NAME."
