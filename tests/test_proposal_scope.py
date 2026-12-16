"""Path classes: what a round's diff touched, and the two consequences the review half draws from it."""

from __future__ import annotations

import proposal_fixtures  # noqa: F401

from proposal import scope

CLASSES = scope.load_classes()


def test_the_classes_come_in_their_fixed_order():
    assert [name for name, _ in CLASSES] == [
        "measuring_stick", "engine", "cost", "workload", "behavior", "tests", "docs",
    ]


def test_the_first_matching_class_wins():
    assert scope.classify("srl/simulator/measure.py", CLASSES) == "measuring_stick"
    assert scope.classify("srl/telemetry/writer.py", CLASSES) == "measuring_stick"
    assert scope.classify("srl/component/rollout/engine_cpp/engine.cpp", CLASSES) == "engine"
    assert scope.classify("srl/cost/rollout/composed.py", CLASSES) == "cost"
    assert scope.classify("srl/workload/trace.py", CLASSES) == "workload"
    assert scope.classify("srl/policy/router.py", CLASSES) == "behavior"
    assert scope.classify("tests/test_x.py", CLASSES) == "tests"
    assert scope.classify("tests/conftest.py", CLASSES) == "measuring_stick"
    assert scope.classify("README.md", CLASSES) == "docs"
    assert scope.classify("workflow/validate/SKILL.md", CLASSES) == "measuring_stick"
    assert scope.classify("examples/simulate/run.sh", CLASSES) == "other"


def test_a_measuring_stick_change_is_flagged():
    report = scope.report(["srl/policy/router.py", "srl/telemetry/writer.py"], CLASSES)
    assert report["measuring_stick"] and report["classes"] == ["behavior", "measuring_stick"], report


def test_engine_sources_and_the_binary_change_together():
    assert scope.report(["srl/component/rollout/engine_cpp/a.cpp"], CLASSES)["problems"]
    assert scope.report(["srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so"], CLASSES)["problems"]
    both = ["srl/component/rollout/engine_cpp/a.cpp", "srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so"]
    assert scope.report(both, CLASSES)["problems"] == []


def test_an_ordinary_change_has_no_problem():
    report = scope.report(["srl/policy/router.py", "tests/test_router.py"], CLASSES)
    assert report["problems"] == [] and not report["measuring_stick"], report
