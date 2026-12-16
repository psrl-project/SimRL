"""observations.json: load/save round trip, and every rule `check` enforces."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "workflow" / "analysis" / "scripts" / "observations.py"
    spec = importlib.util.spec_from_file_location("observations", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["observations"] = module
    spec.loader.exec_module(module)
    return module


obs_mod = _load()
Observation = obs_mod.Observation
check = obs_mod.check
load = obs_mod.load
save = obs_mod.save

BRIEF = {"windows": [{"sections": {"rollout": {"segments": {"0": [{"numbers": {"peak_kv": 0.95}}]}}}}]}
DIFF = {"windows": [{"sections": {"rollout": {"numbers": {"peak_kv": {"relative": 0.2}}}}}]}


def _obs(**over):
    base = dict(
        id="O1", component="rollout", instances=("0",), windows=(0,),
        statement="instance 0's KV occupancy peaks above 0.9",
        kind="anomaly", numbers=("brief#/windows/0/sections/rollout/segments/0/0/numbers/peak_kv",),
        source="brief",
    )
    base.update(over)
    return Observation(**base)


def test_a_valid_observation_has_no_problems():
    assert check([_obs()], brief=BRIEF) == []


def test_a_round_trip_through_disk_preserves_every_field(tmp_path):
    path = tmp_path / "observations.json"
    save(path, [_obs()])
    assert load(path) == [_obs()]


def test_a_missing_file_is_an_empty_list(tmp_path):
    assert load(tmp_path / "nope.json") == []


def test_more_than_the_cap_is_refused():
    # Hardcoded, not derived from MAX_OBSERVATIONS: the fixture below reads the module's own
    # constant to build "one over the cap", so a test built only on that relative relationship
    # can never catch a change to the cap's value itself (it would just re-derive the new value
    # and still pass). This literal pins the value Stage 3 actually requires.
    assert obs_mod.MAX_OBSERVATIONS == 10
    many = [_obs(id=f"O{i}", numbers=()) for i in range(obs_mod.MAX_OBSERVATIONS + 1)]
    # Each uses source="figure" so the missing-pointer rule does not also fire.
    many = [Observation(**{**o.__dict__, "source": "figure"}) for o in many]
    problems = check(many)
    assert any(f"{len(many)}" in p and "exceeds the limit" in p for p in problems)


def test_duplicate_ids_are_refused():
    problems = check([_obs(), _obs()], brief=BRIEF)
    assert any("Duplicate" in p for p in problems)


def test_an_unknown_kind_is_refused():
    problems = check([_obs(kind="suspicious")], brief=BRIEF)
    assert any("kind must be one of" in p for p in problems)


@pytest.mark.parametrize("word", ["because", "due to", "caused", "因为", "由于", "导致"])
def test_a_causal_word_in_the_statement_is_refused(word):
    problems = check([_obs(statement=f"KV is high {word} of preemption")], brief=BRIEF)
    assert any(word in p for p in problems)


def test_a_substring_match_inside_a_longer_word_is_accepted_as_a_known_limitation():
    # "becausewise" does not exist, but this guards the substring-match choice directly:
    # a real word boundary is not checked, so this documents the accepted limitation.
    problems = check([_obs(statement="the because-shaped pattern is a deliberate substring check")], brief=BRIEF)
    assert any("because" in p for p in problems)


def test_a_figure_only_observation_may_have_no_pointers():
    assert check([_obs(source="figure", numbers=())], brief=BRIEF) == []


def test_a_non_figure_observation_needs_at_least_one_pointer():
    problems = check([_obs(source="brief", numbers=())], brief=BRIEF)
    assert any("needs at least one pointer" in p for p in problems)


def test_a_pointer_naming_an_unknown_document_is_refused():
    problems = check([_obs(numbers=("nope#/x",))], brief=BRIEF)
    assert any("unknown document" in p for p in problems)


def test_a_pointer_into_a_document_that_was_not_given_is_refused():
    problems = check([_obs(numbers=("diff#/windows/0",))], brief=BRIEF)
    assert any("was not given to check()" in p for p in problems)


def test_a_dangling_pointer_is_refused():
    problems = check([_obs(numbers=("brief#/windows/9/sections/rollout",))], brief=BRIEF)
    assert any("does not resolve" in p for p in problems)


def test_a_pointer_into_the_diff_resolves_against_diff():
    assert check(
        [_obs(numbers=("diff#/windows/0/sections/rollout/numbers/peak_kv/relative",), source="diff")],
        diff=DIFF,
    ) == []


def test_check_evidence_flags_a_causal_word(tmp_path):
    (tmp_path / "H1").mkdir()
    (tmp_path / "H1" / "T1.md").write_text("peak_queue: 3072\n")
    assert obs_mod.check_evidence(tmp_path) == []
    (tmp_path / "H1" / "T2.md").write_text("the queue grew because of the cap\n")
    problems = obs_mod.check_evidence(tmp_path)
    assert len(problems) == 1 and "because" in problems[0]


def test_check_evidence_on_a_missing_directory_does_not_report_success(tmp_path):
    with pytest.raises(FileNotFoundError):
        obs_mod.check_evidence(tmp_path / "does_not_exist")
