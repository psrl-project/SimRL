"""What an event must register so it can be reversed.

The simulator advances each instance to its next event and discards the events
it does not commit, so every mutation an event performs must be reversible.

A mutating method takes a `Recorder` and registers the specific things it is
about to overwrite. There is no per-subsystem field list here, which is what
lets a new subsystem become undoable without editing this file: it implements
`Undoable` for whatever it owns and registers that.
"""

from __future__ import annotations

from .request import Request
from .undo import Recorder, TruncateList

_REQUEST_FIELDS = (
    "prefilled",
    "generated",
    "status",
    "complete_time",
    "num_preemptions",
    "num_aborts",
    "reprefill_tokens",
    "prefix_hit_tokens",
    "shared_prefix_boundary",
)
"""What an *event* mutates, and therefore what must roll back.

Router-owned fields (`instance_id`, `num_reroutes`, `router_enqueue_time`) are
deliberately absent: the router only ever runs after an event commits, so no
undecided event can touch them. If that ever changes, the assertion in
`Router.dispatch` fires before this list becomes wrong.
"""


def record_request(req: Request, recorder: Recorder) -> None:
    """Register one request's mutable state, once per event.

    `segments` is append-only except for its last entry, which is incremented in
    place, so the length alone is not enough. The tail's value needs its own
    captured entry too.
    """
    recorder.record_attrs_once(("req", id(req)), req, *_REQUEST_FIELDS)
    recorder.record_once(("segs", id(req)), lambda: TruncateList.capture(req.segments))
    if req.segments:
        recorder.record_attrs_once(("seg_tail", id(req)), req.segments[-1], "tokens")
