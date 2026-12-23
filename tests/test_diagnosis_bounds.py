"""A bound must be optimistic, labelled, and equal to the real span when nothing can improve."""

from __future__ import annotations

import pytest
from diagnosis_fixtures import BLOCK_SIZE, _cost_model, run_mixed, run_single_request

from srl.diagnosis.bounds import span_solo_all, span_tail_only
from srl.diagnosis.critical_path import steps
from srl.diagnosis.pricer import SoloPricer
from srl.diagnosis.timeline import RequestTimeline, request_phases


def _setup(store):
    timelines, _ = request_phases(store)
    return timelines, steps(store, timelines), SoloPricer({1: _cost_model()}, BLOCK_SIZE)


def test_a_lone_request_leaves_no_headroom(tmp_path):
    store = run_single_request(tmp_path)
    timelines, found = _setup(store)[:2]
    pricer = SoloPricer({1: _cost_model()}, BLOCK_SIZE)
    bound = span_solo_all(timelines, found, pricer, {0: 1}, charge_reprefill=True)
    observed = max(step.end for step in found)
    assert bound.span == pytest.approx(observed, rel=0.02), (
        f"Lone-request bound {bound.span!r} should match the observed span {observed!r}."
    )
    assert bound.headroom == pytest.approx(1.0, rel=0.02), (
        f"Lone-request headroom {bound.headroom!r} should be about 1.0."
    )


def test_every_bound_is_at_most_the_observed_span(tmp_path):
    store = run_mixed(tmp_path)
    timelines, found, pricer = _setup(store)
    observed = max(step.end for step in found)
    for bound in (
        span_solo_all(timelines, found, pricer, {0: 1, 1: 1}, charge_reprefill=True),
        span_solo_all(timelines, found, pricer, {0: 1, 1: 1}, charge_reprefill=False),
        span_tail_only(timelines, found, pricer, {0: 1, 1: 1}),
    ):
        assert bound.span <= observed + 1e-6, f"{bound.name} exceeds the observed span."
        assert bound.headroom >= 1.0 - 1e-9, f"{bound.name} reports headroom below 1.0: {bound.headroom!r}."
        assert bound.assumptions, f"{bound.name} carries no stated assumptions."


def test_zeroing_reprefill_is_never_the_weaker_bound(tmp_path):
    store = run_mixed(tmp_path)
    timelines, found, pricer = _setup(store)
    charged = span_solo_all(timelines, found, pricer, {0: 1, 1: 1}, charge_reprefill=True)
    free = span_solo_all(timelines, found, pricer, {0: 1, 1: 1}, charge_reprefill=False)
    assert free.span <= charged.span + 1e-9, (
        f"Zeroing reprefill gave a weaker bound: free={free.span!r} charged={charged.span!r}."
    )


def test_tail_only_is_weaker_than_solo_all(tmp_path):
    """Pricing only the binding chain solo cannot beat pricing everything solo."""
    store = run_mixed(tmp_path)
    timelines, found, pricer = _setup(store)
    tail = span_tail_only(timelines, found, pricer, {0: 1, 1: 1})
    every = span_solo_all(timelines, found, pricer, {0: 1, 1: 1}, charge_reprefill=True)
    assert every.span <= tail.span + 1e-6, (
        f"span_tail_only is tighter than span_solo_all: tail={tail.span!r} every={every.span!r}."
    )


def _handover_store(tmp_path, handover):
    """Three steps on one consumed group each, with handovers written only when `handover` is given."""
    from srl.telemetry.store import JsonlStore

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    for version in (1, 2, 3):
        start, end = 10.0 * (version - 1), 10.0 * version
        store.write(
            "train", t=end, start=start, end=end, dt=end - start, version=version,
            train_time=5.0, sync_time=2.0, recompute_time=1.0,
        )
        store.write(
            "request", t=start, event="consume", rid=version, group_id=version - 1,
            consume_version=version - 1, admit_time=0.0, complete_time=1.0,
            prompt_len=1, target_len=1, generated=1, num_aborts=0, num_preemptions=0,
            reprefill_tokens=0,
        )
        if handover is not None:
            store.write(
                "transition", t=start, version=version - 1, reason="training",
                to_sleep=[], to_wake=["training:0"], unchanged=[],
                ready={"training:0": start + handover[0]}, from_shape="", to_shape="",
                n_interrupted=0, reprefill_tokens=0, weight_load=[], weight_load_until=None,
            )
            store.write(
                "transition", t=end, version=version, reason="publish",
                to_sleep=["training:0"], to_wake=[], unchanged=[],
                ready={"training:0": end, "rollout:0": end + handover[1]}, from_shape="", to_shape="",
                n_interrupted=0, reprefill_tokens=0, weight_load=[], weight_load_until=None,
            )
    store.close()
    store = JsonlStore(tmp_path / "logs")
    timelines = {
        version: RequestTimeline(
            rid=version, group_id=version - 1, prompt_len=1, target_len=1, generated=1,
            admit_time=0.0, complete_time=1.0, num_aborts=0, num_preemptions=0, reprefill_tokens=0,
        )
        for version in (1, 2, 3)
    }
    return store, timelines


def test_colocated_handovers_enter_the_bound_as_fixed_time(tmp_path):
    """A colocated step holds the GPUs through both handovers, so the bound must hold them fixed
    too. Its train row does not carry them, so only the `offline` row can supply them."""
    pricer = SoloPricer({1: _cost_model()}, BLOCK_SIZE)

    disaggregated, timelines = _handover_store(tmp_path / "a", None)
    found = steps(disaggregated, timelines)
    assert [step.train_seconds for step in found] == [8.0, 8.0, 8.0], (
        "A disaggregated step keeps the train row's own three phases only."
    )
    base = span_solo_all(timelines, found, pricer, {0: 1}, charge_reprefill=True)

    colocated, timelines = _handover_store(tmp_path / "b", (0.75, 0.25))
    found = steps(colocated, timelines)
    assert [step.train_seconds for step in found] == [9.0, 9.0, 9.0], (
        "A colocated step adds its 1.0 s of handovers to the fixed per-step time."
    )
    colocated_bound = span_solo_all(timelines, found, pricer, {0: 1}, charge_reprefill=True)

    assert colocated_bound.span == pytest.approx(base.span + 3.0), (
        "The colocated bound must be the disaggregated bound plus the three 1.0 s handovers."
    )


def test_binding_free_is_never_weaker_than_tail_only(tmp_path):
    """Charging the binding request nothing cannot give a longer span than pricing it solo."""
    from srl.diagnosis.bounds import span_binding_free

    store = run_mixed(tmp_path)
    timelines, found, pricer = _setup(store)
    tail = span_tail_only(timelines, found, pricer, {0: 1, 1: 1})
    free = span_binding_free(timelines, found)
    assert free.span <= tail.span + 1e-9, (
        f"span_binding_free is weaker than span_tail_only: free={free.span!r} tail={tail.span!r}."
    )
    assert free.assumptions, "span_binding_free carries no stated assumptions."


def test_binding_free_is_never_longer_than_the_run(tmp_path):
    """The chain keeps every other member's observed finish, so it cannot outrun the run."""
    from srl.diagnosis.bounds import span_binding_free

    store = run_mixed(tmp_path)
    timelines, found, pricer = _setup(store)
    observed = max(step.end for step in found)
    free = span_binding_free(timelines, found)
    assert free.span <= observed + 1e-6, (
        f"span_binding_free exceeds the observed span {observed!r}: {free.span!r}."
    )
