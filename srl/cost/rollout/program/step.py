"""The immutable batch snapshot the workflow layer records before the engine advances state.

A generate call can span many batches and a batch can serve many calls, so the snapshot
carries, per request, the token span this step produced. The cost and graph layers read only
this snapshot, never the live engine state, so a prediction is a pure function of what was
actually scheduled.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestSpan:
    """One request's share of a step.

    Args:
        rid (str): The request id.
        version (int): The policy version this request reads.
        phase (str): ``"prefill"``, ``"decode"`` or ``"mixed"``.
        query_len (int): Prompt tokens computed this step, zero on a pure decode step.
        pre_step_kv (int): KV depth before this step's token is appended.
        state_slot (int): The recurrent-state slot this request reads and writes.
        token_span (tuple[int, int]): The half-open token interval this step produced for
            this request, used to map a training sample back to the batch and version.
    """

    rid: str
    version: int
    phase: str
    query_len: int
    pre_step_kv: int
    state_slot: int
    token_span: tuple[int, int]

    def __post_init__(self) -> None:
        if not self.rid:
            raise ValueError("Request id must be a non-empty string.")
        if self.version < 0:
            raise ValueError(f"Request version must be non-negative, got {self.version!r}.")
        if self.phase not in ("prefill", "decode", "mixed"):
            raise ValueError(f"Request phase must be prefill, decode or mixed, got {self.phase!r}.")
        if self.query_len < 0 or self.pre_step_kv < 0 or self.state_slot < 0:
            raise ValueError("Request lengths and slot must be non-negative.")
        start, end = self.token_span
        if start < 0 or end <= start:
            raise ValueError(f"Request token span must be a positive half-open interval, got {self.token_span!r}.")


@dataclass(frozen=True)
class StepBatch:
    """One immutable step the engine is about to execute.

    Args:
        instance_id (str): The instance that produced this batch.
        step_id (int): The instance-local step ordinal.
        requests (tuple[RequestSpan, ...]): The requests this step selected, in no required
            order. A mixed batch keeps its prefill and decode requests side by side.
    """

    instance_id: str
    step_id: int
    requests: tuple[RequestSpan, ...]

    def __post_init__(self) -> None:
        if not self.instance_id:
            raise ValueError("Instance id must be a non-empty string.")
        if self.step_id < 0:
            raise ValueError(f"Step id must be non-negative, got {self.step_id!r}.")

    def prefill(self) -> tuple[RequestSpan, ...]:
        """Return the requests that run a context kernel this step."""
        return tuple(r for r in self.requests if r.phase in ("prefill", "mixed"))

    def decode(self) -> tuple[RequestSpan, ...]:
        """Return the requests that generate a token this step."""
        return tuple(r for r in self.requests if r.phase in ("decode", "mixed"))
