"""The ledger: an append-only, hash-chained event file per round, and the state derived from it."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import proposal_fixtures  # noqa: F401
import pytest

from proposal import ledger

NOW = datetime(2026, 11, 23, 10, 0, tzinfo=timezone.utc)


def _round(tmp_path, *kinds_and_data):
    directory = ledger.round_dir(tmp_path, "ws-a", 1)
    directory.mkdir(parents=True)
    for kind, data in kinds_and_data:
        ledger.append(directory, kind, data, now=NOW)
    return directory


def test_ids_round_trip_and_bad_ids_are_refused():
    assert ledger.parse_id("ws-a/3") == ("ws-a", 3)
    for bad in ("ws-a", "ws-a/0", "ws-a/x", "/1", "a/b/1"):
        with pytest.raises(ledger.LedgerError):
            ledger.parse_id(bad)


def test_the_ledger_lives_under_the_main_checkouts_outputs(tmp_path):
    assert ledger.round_dir(tmp_path, "ws-a", 2) == tmp_path / "outputs" / "proposal" / "ws-a" / "2"


def test_appended_events_chain_and_verify(tmp_path):
    directory = _round(tmp_path, ("opened", {"record_sha256": "r"}), ("note", {"text": "hi"}))
    events = ledger.read(directory)
    assert [e["seq"] for e in events] == [1, 2] and events[0]["prev"] == "" and events[1]["prev"] == events[0]["sha"]
    assert ledger.verify(directory) == []


def test_an_edited_line_breaks_the_chain(tmp_path):
    directory = _round(tmp_path, ("opened", {"record_sha256": "r"}), ("note", {"text": "hi"}))
    lines = (directory / ledger.EVENTS).read_text().splitlines()
    first = json.loads(lines[0])
    first["data"]["record_sha256"] = "forged"
    lines[0] = json.dumps(first)
    (directory / ledger.EVENTS).write_text("\n".join(lines) + "\n")
    assert ledger.verify(directory), "An edited first event passed verification."


def test_a_removed_line_breaks_the_chain(tmp_path):
    directory = _round(tmp_path, ("opened", {"record_sha256": "r"}), ("note", {"text": "a"}), ("note", {"text": "b"}))
    lines = (directory / ledger.EVENTS).read_text().splitlines()
    (directory / ledger.EVENTS).write_text("\n".join([lines[0], lines[2]]) + "\n")
    assert ledger.verify(directory)


def test_append_refuses_to_extend_a_broken_chain(tmp_path):
    directory = _round(tmp_path, ("opened", {"record_sha256": "r"}))
    (directory / ledger.EVENTS).write_text((directory / ledger.EVENTS).read_text().replace('"r"', '"x"'))
    with pytest.raises(ledger.LedgerError):
        ledger.append(directory, "note", {"text": "late"}, now=NOW)


def test_an_unknown_event_kind_is_refused(tmp_path):
    directory = _round(tmp_path, ("opened", {"record_sha256": "r"}))
    with pytest.raises(ledger.LedgerError):
        ledger.append(directory, "merged", {}, now=NOW)


def test_the_first_event_must_be_opened(tmp_path):
    directory = ledger.round_dir(tmp_path, "ws-a", 1)
    directory.mkdir(parents=True)
    with pytest.raises(ledger.LedgerError):
        ledger.append(directory, "note", {"text": "first"}, now=NOW)


def test_a_second_opened_is_refused_while_the_round_has_events(tmp_path):
    directory = _round(tmp_path, ("opened", {"record_sha256": "r"}))
    with pytest.raises(ledger.LedgerError):
        ledger.append(directory, "opened", {"record_sha256": "other"}, now=NOW)
    assert len(ledger.read(directory)) == 1


@pytest.mark.parametrize(
    ("kinds", "expected"),
    [
        ([("opened", {})], "opened"),
        ([("opened", {}), ("note", {}), ("amend", {})], "opened"),
        ([("opened", {}), ("implemented", {})], "implemented"),
        ([("opened", {}), ("implemented", {}), ("reviewed", {"verdict": "revise"})], "revising"),
        ([("opened", {}), ("implemented", {}), ("reviewed", {"verdict": "pass"})], "reviewed"),
        ([("opened", {}), ("implemented", {}), ("reviewed", {"verdict": "pass"}), ("validated", {}),
          ("contracts", {"ok": False})], "revising"),
        ([("opened", {}), ("implemented", {}), ("reviewed", {"verdict": "pass"}), ("validated", {}),
          ("contracts", {"ok": True})], "contracts"),
        ([("opened", {}), ("judged", {}), ("analysed", {})], "analysed"),
        ([("opened", {}), ("closed", {"result": "kept"})], "closed"),
    ],
)
def test_state_follows_the_events(kinds, expected):
    events = [{"kind": kind, "data": data} for kind, data in kinds]
    assert ledger.state(events) == expected


def test_rounds_and_the_open_round_of_a_workspace(tmp_path):
    first = _round(tmp_path, ("opened", {}), ("closed", {"result": "kept"}))
    second = ledger.round_dir(tmp_path, "ws-a", 2)
    second.mkdir(parents=True)
    ledger.append(second, "opened", {}, now=NOW)
    assert first.name == "1"
    assert ledger.rounds(tmp_path, "ws-a") == [1, 2]
    assert ledger.open_round(tmp_path, "ws-a") == 2
    assert ledger.open_round(tmp_path, "ws-b") is None
    assert ledger.all_rounds(tmp_path) == [("ws-a", 1), ("ws-a", 2)]


def test_last_and_opened_at(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}), ("note", {"text": "b"}))
    events = ledger.read(directory)
    assert ledger.last(events, "note")["data"] == {"text": "b"} and ledger.last(events, "judged") is None
    assert ledger.opened_at(events) == NOW.timestamp()


@pytest.mark.parametrize(
    "bad", ["Ws/1", "-a/1", "a_b/1", "a b/1", "ws-a/1\n", "ws-a/-1", "ws-a/00", "ws-a/01", " ws-a/1"]
)
def test_parse_id_refuses_a_bad_workspace_or_a_non_positive_number(bad):
    with pytest.raises(ledger.LedgerError):
        ledger.parse_id(bad)


def test_every_id_parse_id_accepts_names_a_positive_round():
    for good in ("a/1", "ws-a/10", "0a-/7"):
        workspace, n = ledger.parse_id(good)
        assert n >= 1 and ledger.round_dir("main", workspace, n).name == str(n)


@pytest.mark.parametrize("line", ["{not json", "[1, 2]", "42", "null"])
def test_a_line_that_is_not_a_json_event_is_a_ledger_error(tmp_path, line):
    directory = _round(tmp_path, ("opened", {"record_sha256": "r"}))
    with (directory / ledger.EVENTS).open("a") as handle:
        handle.write(line + "\n")
    with pytest.raises(ledger.LedgerError):
        ledger.read(directory)
    with pytest.raises(ledger.LedgerError):
        ledger.verify(directory)
    with pytest.raises(ledger.LedgerError):
        ledger.append(directory, "note", {"text": "late"}, now=NOW)


def test_a_last_line_without_its_newline_fails_verify_and_blocks_append(tmp_path):
    directory = _round(tmp_path, ("opened", {"record_sha256": "r"}))
    path = directory / ledger.EVENTS
    path.write_text(path.read_text().rstrip("\n"))
    assert ledger.verify(directory), "A last line without a newline passed verification."
    with pytest.raises(ledger.LedgerError):
        ledger.append(directory, "note", {"text": "glued"}, now=NOW)
    assert ledger.read(directory)[0]["kind"] == "opened"


def test_append_takes_the_round_lock_and_leaves_whole_lines(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}))
    assert (directory / ledger.LOCK).is_file()
    text = (directory / ledger.EVENTS).read_text()
    assert text.endswith("\n") and len(text.splitlines()) == 2 and ledger.verify(directory) == []


def test_reordered_lines_fail_verify(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}), ("note", {"text": "b"}))
    lines = (directory / ledger.EVENTS).read_text().splitlines()
    (directory / ledger.EVENTS).write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n")
    assert ledger.verify(directory), "A reordered pair of lines passed verification."


def test_a_duplicated_line_fails_verify(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}))
    lines = (directory / ledger.EVENTS).read_text().splitlines()
    (directory / ledger.EVENTS).write_text("\n".join([lines[0], lines[1], lines[1]]) + "\n")
    assert ledger.verify(directory), "A duplicated line passed verification."


def test_rounds_takes_only_ascii_digit_names_without_a_leading_zero(tmp_path):
    base = ledger.round_dir(tmp_path, "ws-a", 1).parent
    for name in ("1", "2", "10", "01", "0", "²", "٣", "x"):
        (base / name).mkdir(parents=True)
        (base / name / ledger.EVENTS).write_text("")
    assert ledger.rounds(tmp_path, "ws-a") == [1, 2, 10]
    assert all(ledger.round_dir(tmp_path, "ws-a", n) == base / str(n) for n in ledger.rounds(tmp_path, "ws-a"))


def test_append_holds_an_exclusive_lock_before_it_writes(tmp_path, monkeypatch):
    directory = _round(tmp_path, ("opened", {}))
    seen = []
    real = ledger.fcntl.flock

    def spy(handle, operation):
        seen.append((operation, len((directory / ledger.EVENTS).read_text().splitlines())))
        real(handle, operation)

    monkeypatch.setattr(ledger.fcntl, "flock", spy)
    ledger.append(directory, "note", {"text": "a"}, now=NOW)
    assert seen[0] == (ledger.fcntl.LOCK_EX, 1), "The exclusive lock was not taken before the write."


def test_removed_trailing_lines_are_reported_by_the_sidecar(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}), ("note", {"text": "b"}))
    path = directory / ledger.EVENTS
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:2]))
    assert ledger.verify(directory), "A removed last line passed verification."
    with pytest.raises(ledger.LedgerError):
        ledger.append(directory, "note", {"text": "late"}, now=NOW)
    path.write_text(lines[0])
    assert ledger.verify(directory)


def test_a_round_without_a_sidecar_is_a_problem(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}))
    (directory / ledger.SIDECAR).unlink()
    assert ledger.verify(directory)
    (directory / ledger.SIDECAR).write_text("not json")
    assert ledger.verify(directory)


def test_a_round_that_began_with_a_zero_sidecar_survives_a_crash_after_its_first_event(tmp_path):
    directory = tmp_path
    ledger.begin(directory)
    assert ledger.verify(directory) == []
    ledger.append(directory, "opened", {}, now=NOW)
    (directory / ledger.SIDECAR).write_text(json.dumps({"count": 0, "sha": ""}))
    assert ledger.verify(directory) == []
    (directory / ledger.SIDECAR).unlink()
    assert ledger.verify(directory), "A one-event round without its sidecar passed verification."


def test_a_sidecar_one_event_behind_is_what_a_crash_leaves_and_append_mends_it(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}))
    older = json.loads((directory / ledger.EVENTS).read_text().splitlines()[0])
    (directory / ledger.SIDECAR).write_text(json.dumps({"count": 1, "sha": older["sha"]}))
    assert ledger.verify(directory) == []
    ledger.append(directory, "note", {"text": "b"}, now=NOW)
    assert ledger.verify(directory) == []
    assert json.loads((directory / ledger.SIDECAR).read_text())["count"] == 3


def test_the_pointer_round_trips_and_clears(tmp_path):
    assert ledger.read_pointer(tmp_path) is None
    ledger.write_pointer(tmp_path, "ws-a/1", "ws-a", "/w/ws-a")
    assert ledger.read_pointer(tmp_path) == {"id": "ws-a/1", "workspace": "ws-a", "path": "/w/ws-a"}
    assert ledger.pointer_path(tmp_path) == ledger.ledger_root(tmp_path) / ledger.POINTER
    ledger.clear_pointer(tmp_path)
    assert ledger.read_pointer(tmp_path) is None
    ledger.clear_pointer(tmp_path)


def test_the_pointer_keeps_a_hyphenated_workspace_whole(tmp_path):
    ledger.write_pointer(tmp_path, "my-ws-b/12", "my-ws-b", "/w/my-ws-b")
    found = ledger.read_pointer(tmp_path)
    assert found is not None
    assert ledger.parse_id(found["id"]) == ("my-ws-b", 12)
    assert found["workspace"] == "my-ws-b" and found["path"] == "/w/my-ws-b"


def test_an_unreadable_pointer_reads_as_none(tmp_path):
    ledger.write_pointer(tmp_path, "ws-a/1", "ws-a", "/w/ws-a")
    ledger.pointer_path(tmp_path).write_text("{not json")
    assert ledger.read_pointer(tmp_path) is None


def test_a_pointer_missing_a_field_reads_as_none(tmp_path):
    ledger.write_pointer(tmp_path, "ws-a/1", "ws-a", "/w/ws-a")
    ledger.pointer_path(tmp_path).write_text('{"id": "ws-a/1"}')
    assert ledger.read_pointer(tmp_path) is None


def test_a_pointer_that_is_not_an_object_reads_as_none(tmp_path):
    ledger.write_pointer(tmp_path, "ws-a/1", "ws-a", "/w/ws-a")
    ledger.pointer_path(tmp_path).write_text('["id", "workspace", "path"]')
    assert ledger.read_pointer(tmp_path) is None


def test_a_pointer_with_an_empty_or_non_string_field_reads_as_none(tmp_path):
    for body in (
        {"id": "ws-a/1", "workspace": "", "path": "/w/ws-a"},
        {"id": "ws-a/1", "workspace": "ws-a", "path": 7},
    ):
        ledger.write_pointer(tmp_path, "ws-a/1", "ws-a", "/w/ws-a")
        ledger.pointer_path(tmp_path).write_text(json.dumps(body))
        assert ledger.read_pointer(tmp_path) is None, body


def test_reseal_rewrites_a_lost_sidecar_and_says_so(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}))
    (directory / ledger.SIDECAR).unlink()
    assert ledger.verify(directory), "A missing sidecar should be a problem before reseal."
    sha = ledger.reseal(directory)
    assert ledger.verify(directory) == []
    events = ledger.read(directory)
    assert sha == events[-2]["sha"], "reseal should seal at the chain's last event before its own note."
    assert events[-1]["kind"] == "note" and "sidecar" in events[-1]["data"]["text"]


def test_reseal_refuses_a_sidecar_that_is_present_and_correct(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}))
    before = (directory / ledger.EVENTS).read_text(), (directory / ledger.SIDECAR).read_text()
    with pytest.raises(ledger.LedgerError, match="needs no repair"):
        ledger.reseal(directory)
    assert ((directory / ledger.EVENTS).read_text(), (directory / ledger.SIDECAR).read_text()) == before
    assert len(ledger.read(directory)) == 2, "A refused reseal should append nothing."


def test_reseal_refuses_a_sidecar_that_reports_removed_trailing_events(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}), ("note", {"text": "b"}))
    lines = (directory / ledger.EVENTS).read_text().splitlines()
    for kept in (2, 1):
        (directory / ledger.EVENTS).write_text("\n".join(lines[:kept]) + "\n")
        before = (directory / ledger.EVENTS).read_text(), (directory / ledger.SIDECAR).read_text()
        assert ledger.verify(directory), "The removal should show as a sidecar problem."
        with pytest.raises(ledger.LedgerError, match="shown to a person"):
            ledger.reseal(directory)
        assert ((directory / ledger.EVENTS).read_text(), (directory / ledger.SIDECAR).read_text()) == before


def test_reseal_refuses_a_broken_chain(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}), ("note", {"text": "b"}))
    (directory / ledger.SIDECAR).unlink()
    lines = (directory / ledger.EVENTS).read_text().splitlines()
    edited = json.loads(lines[1])
    edited["data"] = {"text": "forged"}
    lines[1] = json.dumps(edited, sort_keys=True)
    (directory / ledger.EVENTS).write_text("\n".join(lines) + "\n")
    with pytest.raises(ledger.LedgerError, match="not intact"):
        ledger.reseal(directory)
    assert not (directory / ledger.SIDECAR).exists(), "A refused reseal should leave the sidecar lost."
    assert len(ledger.read(directory)) == 3, "A refused reseal should append nothing."


def test_reseal_refuses_a_round_with_no_events(tmp_path):
    directory = ledger.round_dir(tmp_path, "ws-a", 1)
    directory.mkdir(parents=True)
    with pytest.raises(ledger.LedgerError, match="no events"):
        ledger.reseal(directory)


def test_reseal_refuses_a_lost_sidecar_over_a_forged_last_event(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}), ("note", {"text": "b"}))
    (directory / ledger.SIDECAR).unlink()
    lines = (directory / ledger.EVENTS).read_text().splitlines()
    edited = json.loads(lines[-1])
    edited["data"] = {"text": "forged"}
    lines[-1] = json.dumps(edited, sort_keys=True)
    (directory / ledger.EVENTS).write_text("\n".join(lines) + "\n")
    with pytest.raises(ledger.LedgerError, match="not intact"):
        ledger.reseal(directory)
    assert not (directory / ledger.SIDECAR).exists()
    assert len(ledger.read(directory)) == 3, "A refused reseal should append nothing."


def test_a_pointer_whose_workspace_contradicts_its_id_reads_as_none(tmp_path):
    ledger.write_pointer(tmp_path, "ws-a/1", "ws-b", "/w/ws-b")
    assert ledger.read_pointer(tmp_path) is None


def test_a_pointer_whose_id_is_not_a_round_id_reads_as_none(tmp_path):
    ledger.write_pointer(tmp_path, "ws-a", "ws-a", "/w/ws-a")
    assert ledger.read_pointer(tmp_path) is None


def test_a_pointer_with_a_relative_path_reads_as_none(tmp_path):
    ledger.write_pointer(tmp_path, "ws-a/1", "ws-a", "w/ws-a")
    assert ledger.read_pointer(tmp_path) is None


def test_a_pointer_write_that_fails_leaves_the_old_pointer_whole(tmp_path, monkeypatch):
    ledger.write_pointer(tmp_path, "ws-a/1", "ws-a", "/w/ws-a")

    def refuse(*_):
        raise OSError("replace failed")

    monkeypatch.setattr(ledger.os, "replace", refuse)
    with pytest.raises(OSError):
        ledger.write_pointer(tmp_path, "ws-b/2", "ws-b", "/w/ws-b")
    monkeypatch.undo()
    assert ledger.read_pointer(tmp_path) == {"id": "ws-a/1", "workspace": "ws-a", "path": "/w/ws-a"}


def test_reseal_refuses_a_sidecar_one_event_behind(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}), ("note", {"text": "b"}))
    events = ledger.read(directory)
    (directory / ledger.SIDECAR).write_text(json.dumps({"count": 2, "sha": events[1]["sha"]}) + "\n")
    assert ledger.verify(directory) == [], "A sidecar one behind is what a crash leaves, and verify tolerates it."
    with pytest.raises(ledger.LedgerError, match="needs no repair"):
        ledger.reseal(directory)
    assert len(ledger.read(directory)) == 3, "A refused reseal should append nothing."


def test_damage_tells_a_lost_sidecar_from_a_disagreeing_one_from_a_broken_chain(tmp_path):
    directory = _round(tmp_path, ("opened", {}), ("note", {"text": "a"}), ("note", {"text": "b"}))
    assert ledger.damage(directory) == ("intact", [])
    lines = (directory / ledger.EVENTS).read_text().splitlines()
    (directory / ledger.EVENTS).write_text("\n".join(lines[:2]) + "\n")
    assert ledger.damage(directory)[0] == "sidecar_disagrees"
    (directory / ledger.SIDECAR).unlink()
    assert ledger.damage(directory)[0] == "sidecar_lost"
    edited = json.loads(lines[1])
    edited["data"] = {"text": "forged"}
    (directory / ledger.EVENTS).write_text(lines[0] + "\n" + json.dumps(edited, sort_keys=True) + "\n")
    assert ledger.damage(directory)[0] == "chain", "A chain problem is reported over a lost sidecar."
