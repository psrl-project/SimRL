"""The two rollout engines present one face, and one function builds the fleet.

`RolloutBackend` is the written-down version of a contract that until now only
existed as behavior: `examples/analysis/diff_backends.py` catches the two
engines *disagreeing*, but a member renamed on one side only fails as an
`AttributeError` thirteen minutes into a test run. These checks catch that in
seconds, which is why they exist as something other than a type annotation.
"""

from __future__ import annotations

import pytest

from srl.component.rollout.backend import (
    BACKENDS,
    RolloutBackend,
    build_rollout_fleet,
    python_engine_only_components,
)
from srl.component.rollout.engine import PythonRolloutInstance, Request
from srl.cost.rollout import UnifiedRoofline
from srl.simulator import SimConfig

try:
    from srl._engine_cpp import CppRequest, CppRolloutInstance  # noqa: F401

    HAS_CPP = True
except ImportError:
    HAS_CPP = False

requires_cpp = pytest.mark.skipif(not HAS_CPP, reason="the C++ engine is not built")


def _cost():
    return UnifiedRoofline(F=1e-4, W=0.0, G=0.0, A_p=0.0, A_d=0.0, b=16)


class TestBothEnginesSatisfyTheProtocol:
    def test_native(self):
        fleet, _, _ = build_rollout_fleet(SimConfig(n_instances=1), _cost(), "native")
        assert isinstance(fleet[0], RolloutBackend)

    @requires_cpp
    def test_cpp(self):
        fleet, _, _ = build_rollout_fleet(SimConfig(n_instances=1), _cost(), "cpp")
        assert isinstance(fleet[0], RolloutBackend)


class TestTheTwoDeliberateAsymmetries:
    """Both are excluded from the protocol on purpose. Pinned here so that an
    engine growing the missing half is a decision rather than a surprise."""

    @requires_cpp
    def test_run_until_is_native_only(self):
        native, _, _ = build_rollout_fleet(SimConfig(n_instances=1), _cost(), "native")
        cpp, _, _ = build_rollout_fleet(SimConfig(n_instances=1), _cost(), "cpp")
        assert hasattr(native[0], "run_until")
        assert not hasattr(cpp[0], "run_until")

    @requires_cpp
    def test_set_eviction_is_cpp_only(self):
        """The Python engine takes its eviction strategy as a constructor
        argument; the C++ constructor cannot, so it is attached afterward.
        `build_rollout_fleet` is where that difference is hidden."""
        native, _, _ = build_rollout_fleet(SimConfig(n_instances=1), _cost(), "native")
        cpp, _, _ = build_rollout_fleet(SimConfig(n_instances=1), _cost(), "cpp")
        assert not hasattr(native[0], "set_eviction")
        assert hasattr(cpp[0], "set_eviction")


class TestBuildRolloutFleet:
    def test_builds_n_instances_with_dense_ids(self):
        fleet, _, _ = build_rollout_fleet(SimConfig(n_instances=4), _cost(), "native")
        assert [inst.instance_id for inst in fleet] == [0, 1, 2, 3]

    def test_native_reports_the_python_request_class(self):
        _, request_class, resolved = build_rollout_fleet(
            SimConfig(n_instances=1), _cost(), "native"
        )
        assert request_class is Request
        assert resolved == "native"

    @requires_cpp
    def test_cpp_reports_its_own_request_class(self):
        _, request_class, resolved = build_rollout_fleet(
            SimConfig(n_instances=1), _cost(), "cpp"
        )
        assert request_class is CppRequest
        assert resolved == "cpp"

    def test_an_unknown_backend_is_refused_by_name(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            build_rollout_fleet(SimConfig(n_instances=1), _cost(), "quantum")

    def test_auto_resolves_to_one_of_the_real_backends(self):
        _, _, resolved = build_rollout_fleet(SimConfig(n_instances=1), _cost(), "auto")
        assert resolved in ("native", "cpp")
        assert resolved != "auto", "the caller stores this, so it must be resolved"

    def test_auto_falls_back_to_native_for_a_python_only_strategy(self):
        cfg = SimConfig(n_instances=1, routing_strategy="slack_lane")
        assert python_engine_only_components(cfg) == ["slack_lane"]
        fleet, request_class, resolved = build_rollout_fleet(cfg, _cost(), "auto")
        assert resolved == "native"
        assert request_class is Request
        assert isinstance(fleet[0], PythonRolloutInstance)

    def test_cpp_refuses_a_python_only_strategy_rather_than_downgrading(self):
        """"auto" may choose for the caller; an explicit "cpp" must not be
        silently reinterpreted."""
        cfg = SimConfig(n_instances=1, eviction_strategy="latest_deadline")
        with pytest.raises(ValueError, match="latest_deadline"):
            build_rollout_fleet(cfg, _cost(), "cpp")

    def test_every_accepted_backend_name_builds_or_refuses_for_a_stated_reason(self):
        for name in BACKENDS:
            fleet, _, resolved = build_rollout_fleet(SimConfig(n_instances=1), _cost(), name)
            assert len(fleet) == 1
            assert resolved in ("native", "cpp")
