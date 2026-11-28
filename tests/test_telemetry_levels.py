"""The level table is the only place that decides which streams a run writes."""

import pytest

from srl.telemetry.levels import LEVELS, TURNS, check_level, writes
from srl.telemetry.store import JsonlStore
from srl.telemetry.writer import SimTelemetry

pytestmark = pytest.mark.core

STANDARD = (
    "instance/0",
    "instance/7",
    "rollout_step",
    "train",
    "request",
    "gateway",
    "buffer",
    "transition",
    "lifecycle",
    "agent",
)
FULL_ONLY = ("instance_detail/0", TURNS, "route_decision")


def test_levels_are_off_standard_full():
    assert LEVELS == ("off", "standard", "full")


@pytest.mark.parametrize("stream", STANDARD + FULL_ONLY)
def test_off_writes_nothing(stream):
    assert not writes("off", stream)


@pytest.mark.parametrize("stream", STANDARD)
def test_standard_and_full_write_the_standard_streams(stream):
    assert writes("standard", stream) and writes("full", stream)


@pytest.mark.parametrize("stream", FULL_ONLY)
def test_only_full_writes_detail_turns_and_route_decisions(stream):
    assert writes("full", stream) and not writes("standard", stream)


def test_a_probe_stream_is_outside_every_level():
    assert not any(writes(level, "probe/session_hung") for level in LEVELS)


def test_an_unknown_level_is_refused():
    with pytest.raises(ValueError, match="off, standard, full"):
        check_level("verbose")
    with pytest.raises(ValueError):
        writes("verbose", "train")


def test_off_drops_the_store_even_when_one_is_given(tmp_path):
    telemetry = SimTelemetry(JsonlStore(tmp_path), level="off")
    assert telemetry.store is None and not telemetry.enabled
    assert not telemetry.instance_detail and not telemetry.turns


def test_standard_writes_occupancy_but_not_detail_turns_or_routes(tmp_path):
    telemetry = SimTelemetry(JsonlStore(tmp_path), level="standard")
    assert telemetry.writes("instance/0") and telemetry.writes("agent")
    assert not telemetry.instance_detail and not telemetry.turns and not telemetry.writes("route_decision")
    assert not telemetry.instance_stream_suppressed(0)


def test_full_writes_detail_turns_and_routes(tmp_path):
    telemetry = SimTelemetry(JsonlStore(tmp_path), level="full")
    assert telemetry.instance_detail and telemetry.turns and telemetry.writes("route_decision")


def test_a_store_exclude_still_suppresses_inside_a_level(tmp_path):
    telemetry = SimTelemetry(JsonlStore(tmp_path, exclude=("instance",)), level="full")
    assert not telemetry.writes("instance/0") and telemetry.writes("instance_detail/0")
    assert not telemetry.instance_stream_suppressed(0)
