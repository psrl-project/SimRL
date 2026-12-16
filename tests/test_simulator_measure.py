"""The gated values of a run, computed in srl so a manifest can carry them."""

import importlib.util
import sys
from pathlib import Path

from test_agentic_session_scheduler import _agentic_sim, _two_turn_trajectory

from srl.simulator.measure import GATED_KEYS, gated_values

ROOT = Path(__file__).resolve().parents[1]


def _collect():
    path = ROOT / "workflow" / "validate" / "scripts" / "collect.py"
    spec = importlib.util.spec_from_file_location("collect_for_measure_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["collect_for_measure_test"] = module
    spec.loader.exec_module(module)
    return module


def test_gated_values_carry_exactly_the_gated_keys_and_agree_with_collect():
    sim = _agentic_sim([_two_turn_trajectory(), _two_turn_trajectory()], n_instances=2)
    result = sim.run()
    values = gated_values(sim, result, 2)
    assert tuple(values) == GATED_KEYS
    measured = _collect().measure(sim, result, 2)
    assert {key: measured[key] for key in GATED_KEYS} == values
    assert values["span"] == result.sim_time and values["consumed_groups"] == 1
    consumed = sim.inv.consumed
    assert values["consumed_tokens"] == sum(req.generated for req in consumed)
    assert values["tokens_per_group"] == values["consumed_tokens"] / values["consumed_groups"]
    assert values["preemptions"] == sum(req.num_preemptions for req in consumed)
    assert values["versions_done"] == result.versions_done
    assert values["dropped"] == len(result.dropped)
