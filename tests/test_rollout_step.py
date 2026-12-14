"""The immutable step batch snapshot."""

from __future__ import annotations

import pytest

from srl.cost.rollout.program.step import RequestSpan, StepBatch


def _request(phase: str = "decode") -> RequestSpan:
    return RequestSpan(
        rid="r0",
        version=1,
        phase=phase,
        query_len=0 if phase == "decode" else 1024,
        pre_step_kv=1024,
        state_slot=0,
        token_span=(0, 1),
    )


def test_a_mixed_batch_splits_prefill_and_decode_requests():
    batch = StepBatch(
        instance_id="i0",
        step_id=0,
        requests=(
            _request("prefill"),
            _request("decode"),
            _request("mixed"),
        ),
    )
    assert batch.prefill() == (_request("prefill"), _request("mixed"))
    assert batch.decode() == (_request("decode"), _request("mixed"))


def test_a_request_rejects_an_unknown_phase():
    with pytest.raises(ValueError, match="phase"):
        _request("generate")


def test_a_request_rejects_an_empty_token_span():
    with pytest.raises(ValueError, match="token span"):
        RequestSpan(
            rid="r0", version=0, phase="decode", query_len=0, pre_step_kv=1024, state_slot=0, token_span=(1, 1)
        )


def test_a_batch_rejects_an_empty_instance_id():
    with pytest.raises(ValueError, match="Instance id"):
        StepBatch(instance_id="", step_id=0, requests=())
