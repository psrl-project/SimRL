"""Release independent calibration requests in waves through the normal vLLM scheduler."""

import json
import os
from collections import deque

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class CalibrationScheduler(AsyncScheduler):
    """
    Stage arrivals only. The engine chooses tokens, KV placement, dispatch and physical work.

    One synchronous client call supplies a complete wave list. Queue incoming requests
    until the call is complete, then release one wave per nonempty scheduling round.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._groups = deque(json.loads(os.environ["SIMRL_CALIBRATION_WAVES"]))
        self._pending = deque()
        self._ready = deque()

    def add_request(self, request):
        if not self._groups or self._ready:
            raise ValueError("Requests do not match the independent calibration plan.")
        self._pending.append(request)
        if len(self._pending) == sum(self._groups[0]):
            self._ready.extend(self._groups.popleft())

    def has_requests(self):
        return bool(self._ready) or super().has_requests()

    def schedule(self, *args, **kwargs):
        if self._ready:
            for _ in range(self._ready.popleft()):
                super().add_request(self._pending.popleft())
        return super().schedule(*args, **kwargs)
