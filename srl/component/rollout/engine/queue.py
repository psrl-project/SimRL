"""
The engine's waiting queue, in vLLM's shape.

Port of `vllm/v1/core/sched/request_queue.py`. The scheduling policy is a
property of the queue object, not an `if` inside the scheduler. `FCFS` is a
deque. `PRIORITY` is a heap ordered by `(priority, arrival_time, rid)`.
"""

from __future__ import annotations

import heapq
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterable, Iterator
from enum import Enum

from .request import Request


class SchedulingPolicy(Enum):
    """The order in which a `RequestQueue` serves waiting requests."""

    FCFS = "fcfs"
    PRIORITY = "priority"


class RequestQueue(ABC):
    """Abstract base class for waiting queues.

    Both concrete queues implement the same surface so the scheduler calls one
    object regardless of policy.
    """

    @abstractmethod
    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to the policy."""

    @abstractmethod
    def pop_request(self) -> Request:
        """Remove and return the next request to serve."""

    @abstractmethod
    def peek_request(self) -> Request:
        """Return the next request to serve without removing it."""

    @abstractmethod
    def prepend_request(self, request: Request) -> None:
        """Put a request back at the front of the queue."""

    @abstractmethod
    def prepend_requests(self, requests: RequestQueue | Iterable[Request]) -> None:
        """Put several requests back at the front of the queue."""

    @abstractmethod
    def remove_request(self, request: Request) -> None:
        """Remove one specific request from the queue."""

    @abstractmethod
    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove several specific requests from the queue."""

    @abstractmethod
    def list(self) -> list[Request]:
        """Requests in service order. For read-only readers and undo snapshots."""

    @abstractmethod
    def __bool__(self) -> bool:
        """Return whether the queue holds any request."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of queued requests."""

    @abstractmethod
    def __iter__(self) -> Iterator[Request]:
        """Iterate over queued requests in service order."""


class FCFSRequestQueue(deque[Request], RequestQueue):
    """A first-come-first-served queue backed by a deque."""

    def __init__(self, iterable: Iterable[Request] = ()) -> None:
        super().__init__(iterable)

    def add_request(self, request: Request) -> None:
        """Append a request at the tail."""
        self.append(request)

    def pop_request(self) -> Request:
        """Remove and return the head. Raises `IndexError` when empty."""
        return self.popleft()

    def peek_request(self) -> Request:
        """Return the head without removing it. Raises `IndexError` when empty."""
        if not self:
            raise IndexError("peek from an empty queue")
        return self[0]

    def prepend_request(self, request: Request) -> None:
        """Insert a request at the head."""
        self.appendleft(request)

    def prepend_requests(self, requests: RequestQueue | Iterable[Request]) -> None:
        """Insert requests at the head in reverse iteration order, as `deque.extendleft` does."""
        self.extendleft(requests)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request, keeping the order of the rest."""
        self.remove(request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove specific requests, keeping the order of the rest."""
        doomed = set(requests)
        kept = [req for req in self if req not in doomed]
        self.clear()
        self.extend(kept)

    def list(self) -> list[Request]:
        """Requests in queue order."""
        return list(self)

    def __bool__(self) -> bool:
        return len(self) > 0

    def __len__(self) -> int:
        return super().__len__()

    def __iter__(self) -> Iterator[Request]:
        return super().__iter__()


class PriorityRequestQueue(RequestQueue):
    """A queue ordered by `(priority, arrival_time, rid)`.

    Lower `priority` values are served first. Ties break on the earlier
    `arrival_time`, then on the smaller `rid`.
    """

    def __init__(self, iterable: Iterable[Request] = ()) -> None:
        self._heap: list[tuple[int, float, int, Request]] = []
        for req in iterable:
            self.add_request(req)

    @staticmethod
    def _key(req: Request) -> tuple[int, float, int, Request]:
        # NOTE(claude): `rid` is unique per request object, so the tuple is totally
        # ordered before the unorderable `Request` is ever compared. `Request` is built
        # only at `srl/simulator/simulator.py:977`, and preemption, reroute, abort and
        # resume all reuse that same object rather than cloning it.
        return (req.priority, req.arrival_time, req.rid, req)

    def add_request(self, request: Request) -> None:
        """Push a request onto the heap."""
        heapq.heappush(self._heap, self._key(request))

    def pop_request(self) -> Request:
        """Remove and return the smallest key. Raises `IndexError` when empty."""
        if not self._heap:
            raise IndexError("pop from empty heap")
        return heapq.heappop(self._heap)[3]

    def peek_request(self) -> Request:
        """Return the smallest key without removing it. Raises `IndexError` when empty."""
        if not self._heap:
            raise IndexError("peek from empty heap")
        return self._heap[0][3]

    def prepend_request(self, request: Request) -> None:
        """Insert a request. A priority queue has no front, so this is an add."""
        self.add_request(request)

    def prepend_requests(self, requests: RequestQueue | Iterable[Request]) -> None:
        """Insert several requests. A priority queue has no front, so this is an add."""
        for request in requests:
            self.add_request(request)

    def remove_request(self, request: Request) -> None:
        """Remove the first entry matching `request` by identity.

        Raises:
            ValueError: If `request` is not in the queue.
        """
        for index, entry in enumerate(self._heap):
            if entry[3] is request:
                del self._heap[index]
                heapq.heapify(self._heap)
                return
        raise ValueError(f"{request!r} is not in queue")

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove specific requests by identity and restore the heap invariant."""
        doomed = {id(r) for r in requests}
        self._heap = [e for e in self._heap if id(e[3]) not in doomed]
        heapq.heapify(self._heap)

    def list(self) -> list[Request]:
        """Requests in service order."""
        return [e[3] for e in sorted(self._heap)]

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def __iter__(self) -> Iterator[Request]:
        return iter(self.list())


def create_request_queue(policy: SchedulingPolicy | str) -> RequestQueue:
    """Build the queue a policy asks for. Accepts the config string `"fcfs"` or `"priority"`."""
    if isinstance(policy, str):
        policy = SchedulingPolicy(policy)
    if policy is SchedulingPolicy.PRIORITY:
        return PriorityRequestQueue()
    if policy is SchedulingPolicy.FCFS:
        return FCFSRequestQueue()
    raise ValueError(f"Unknown scheduling policy: {policy!r}")
