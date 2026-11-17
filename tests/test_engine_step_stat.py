"""Post-step occupancy on `StepStat`.

The admission ramp is only visible if a step's row carries the queue lengths
*after* its own promotions. Recording them before `_engine_step`'s
`finished_prefill` loop moves the requests would make every admission step look
like nothing entered.
"""

from srl.component.rollout.engine import PythonRolloutInstance, Request
from srl.cost.rollout import UnifiedRoofline


def _instance(**kwargs) -> PythonRolloutInstance:
    cost = UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)
    return PythonRolloutInstance(
        cost,
        token_budget=kwargs.pop("token_budget", 8192),
        kv_blocks=kwargs.pop("kv_blocks", 10_000),
        block_size=16,
        instance_id=0,
        **kwargs,
    )


def _request(rid: int) -> Request:
    return Request(rid=rid, prompt_len=64, target_len=32, v_traj=0, admit_time=0.0)


def test_mixed_step_counts_promoted_requests_as_running():
    inst = _instance()
    for rid in range(4):
        inst.add_request(_request(rid), 0.0)

    inst.advance_one_event(0)

    stat = inst.step_stats[-1]
    assert stat.phase == "mixed"
    # All four were admitted and fully prefilled inside this one step.
    assert stat.n_running_after == 4
    assert stat.n_waiting_after == 0


def test_mixed_step_leaves_unadmitted_requests_in_waiting():
    # A budget of one prompt's worth admits one request and stops.
    inst = _instance(token_budget=64)
    for rid in range(4):
        inst.add_request(_request(rid), 0.0)

    inst.advance_one_event(0)

    stat = inst.step_stats[-1]
    assert stat.n_running_after + stat.n_waiting_after == 4
    assert stat.n_waiting_after > 0


def test_decode_segment_reports_the_batch_it_ran():
    inst = _instance()
    for rid in range(2):
        inst.add_request(_request(rid), 0.0)
    inst.advance_one_event(0)  # admit both in one mixed step
    inst.advance_one_event(0)  # then a decode segment

    stat = inst.step_stats[-1]
    if stat.phase == "decode":
        assert stat.n_running_after == 2
        assert stat.n_waiting_after == 0
