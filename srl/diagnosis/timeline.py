"""Reconstruct each request's phase timeline from the telemetry streams.

The `instance_detail/N` stream records a resident's `generated`, `ctx` and
`prefilled` at every committed change on that instance, so consecutive records
bracket an interval whose kind is decided by the state at its start. A run
without per-resident detail (any `telemetry.level` below `full`) cannot
be reconstructed and says so. `prefilled < ctx` means context is still being
computed, `prefilled >= ctx` with `generated` rising means decoding, and a drop
of `prefilled` back below `ctx` after tokens already existed means an abort or
a preemption discarded the cache.

The `request` stream is the backbone. `_consume_requests` opens one timeline per
consumed request and reads its `rid`, `group_id`, `prompt_len`, `target_len`,
`generated`, `admit_time`, `complete_time`, `num_aborts`, `num_preemptions` and
`reprefill_tokens` straight from that stream. `instance_detail` then fills in the
phase intervals those totals do not carry, not the other way round.

A request that parks between agent turns has several generations. The `request`
stream's `park`, `hold` and `resume` rows cut its life into turns and tool waits, and
each turn is reconstructed from the instance records inside its own window, so the
first computation of every turn is a `prefill` and only a computation repeated within
a turn is a `reprefill`. The wait between a `park` and its `resume` is a `tool_wait`,
or a `tool_wait` followed by a `hang` when a session scheduler held the session back
after its tool returned, which is what a `hold` row marks.

The phases are finally compared back against the `request` totals that were never
used to build them (`_checks`), so a silent mismatch becomes a failed `Check`
rather than a plausible-looking number.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import pairwise

from ..telemetry.offline import offline_windows

PHASE_KINDS = (
    "router_queue",
    "engine_wait",
    "prefill",
    "reprefill",
    "decode",
    "weight_load",
    "offline",
    "tool_wait",
    "hang",
)


@dataclass(frozen=True)
class Phase:
    """One contiguous interval of a request's life, with a single kind."""

    kind: str
    t0: float
    t1: float
    instance_id: int | None
    tokens: int
    ctx0: int
    attempt: int
    turn: int = 0
    """Which generation of the request this phase belongs to. Zero for a request that never parked."""
    emitted: int = 0
    """Tokens generated during a `prefill` or `reprefill` phase. Almost always zero, since finishing a prefill
    emits nothing, but one step in twenty thousand on the 7B SWE-gym trace emits the first token with it."""

    @property
    def duration(self) -> float:
        return self.t1 - self.t0


@dataclass(frozen=True)
class Turn:
    """One generation of a request, as the `request` stream bounds it.

    A request that never parks has exactly one, from admission to completion.
    """

    index: int
    start: float
    end: float
    new_tokens: int
    """Tokens this turn brought that were never computed before: the prompt, or what the tool returned."""
    decode_tokens: int
    """Tokens the turn generated, from the `generated` counter at its two ends."""
    end_generated: int
    """The `generated` counter when the turn ended, which a decode that leaves its instance is checked against."""


@dataclass(frozen=True)
class Check:
    """One cross-source agreement test and its outcome."""

    name: str
    ok: bool
    detail: str


@dataclass
class RequestTimeline:
    """A request's phases plus the `request`-stream facts they are checked against."""

    rid: int
    group_id: int
    prompt_len: int
    target_len: int
    generated: int
    admit_time: float
    complete_time: float
    num_aborts: int
    num_preemptions: int
    reprefill_tokens: int
    turns: list[Turn] = field(default_factory=list)
    phases: list[Phase] = field(default_factory=list)

    def generated_tokens(self) -> int:
        """Return every token the phases account for, which for a clean request equals what its turns decoded."""
        return sum(p.tokens if p.kind == "decode" else p.emitted for p in self.phases)

    def seconds_in(self, kind: str) -> float:
        """Return total seconds this request spent in phases of `kind`."""
        if kind not in PHASE_KINDS:
            raise ValueError(f"Unknown phase kind {kind!r}, expected one of {PHASE_KINDS}.")
        return sum(phase.duration for phase in self.phases if phase.kind == kind)

    def tokens_in(self, kind: str) -> int:
        """Return total tokens attributed to phases of `kind`."""
        return sum(phase.tokens for phase in self.phases if phase.kind == kind)

    def fresh_fraction(self, turn: int) -> float:
        """Return the share of a turn's first computation that was new tokens, the rest being recomputed.

        A resumed turn whose context was evicted while it waited computes the whole context again, not
        just what the tool returned. The tokens beyond the new ones are recompute, and a solo run, whose
        cache nobody evicts, would not pay for them.
        """
        computed = sum(p.tokens for p in self.phases if p.kind == "prefill" and p.turn == turn)
        new = self.turns[turn].new_tokens
        return 1.0 if computed <= 0 else min(1.0, new / computed)

    @property
    def instance_ids(self) -> tuple[int, ...]:
        seen = {phase.instance_id for phase in self.phases if phase.instance_id is not None}
        return tuple(sorted(seen))


def _turns(line: RequestTimeline, parks: list[dict], resumes: list[dict]) -> list[Turn]:
    """Cut one request's life into generations at its `park` and `resume` rows."""
    if len(parks) != len(resumes):
        raise ValueError(
            f"Request {line.rid} has {len(parks)} parks but {len(resumes)} resumes, so it ended while parked."
        )
    if not parks:
        return [Turn(0, line.admit_time, line.complete_time, line.prompt_len, line.generated, line.generated)]
    out = []
    start, gen0, new = line.admit_time, 0, line.prompt_len
    for k in range(len(parks) + 1):
        last = k == len(parks)
        end = line.complete_time if last else parks[k]["t"]
        end_generated = line.generated if last else parks[k]["generated"]
        out.append(Turn(k, start, end, new, end_generated - gen0, end_generated))
        if not last:
            start, gen0 = resumes[k]["t"], resumes[k]["generated"]
            new = gen0 - parks[k]["generated"]
    return out


def _tool_waits(line: RequestTimeline, parks: list[dict], holds: list[dict], resumes: list[dict]) -> list[Phase]:
    """Return a request's parked stretches as `tool_wait`, then `hang` when a scheduler held it after its tool."""
    out = []
    for k, (park, resume) in enumerate(zip(parks, resumes)):
        held = next((h["t"] for h in holds if park["t"] <= h["t"] <= resume["t"]), None)
        split = resume["t"] if held is None else held
        if split > park["t"]:
            out.append(Phase("tool_wait", park["t"], split, None, 0, 0, 0, k))
        if held is not None and resume["t"] > held:
            out.append(Phase("hang", held, resume["t"], None, 0, 0, 0, k))
    return out


def _consume_requests(store) -> tuple[dict[int, RequestTimeline], dict[int, list[Phase]]]:
    """Build one timeline shell per consumed request, and its tool waits, from the `request` stream."""
    out: dict[int, RequestTimeline] = {}
    rows: dict[int, dict[str, list[dict]]] = {}
    for rec in store.iter("request"):
        if rec["event"] in ("park", "hold", "resume"):
            rows.setdefault(rec["rid"], {"park": [], "hold": [], "resume": []})[rec["event"]].append(rec)
        elif rec["event"] == "consume":
            out[rec["rid"]] = RequestTimeline(
                rid=rec["rid"],
                group_id=rec["group_id"],
                prompt_len=rec["prompt_len"],
                target_len=rec["target_len"],
                generated=rec["generated"],
                admit_time=rec["admit_time"],
                complete_time=rec["complete_time"],
                num_aborts=rec["num_aborts"],
                num_preemptions=rec["num_preemptions"],
                reprefill_tokens=rec["reprefill_tokens"],
            )
    waits: dict[int, list[Phase]] = {}
    for rid, line in out.items():
        mine = rows.get(rid, {"park": [], "hold": [], "resume": []})
        line.turns = _turns(line, mine["park"], mine["resume"])
        waits[rid] = _tool_waits(line, mine["park"], mine["hold"], mine["resume"])
    return out, waits


_DETAIL_PREFIX = "instance_detail/"


def _detail_streams(store) -> list[str]:
    return [name for name in store.list_streams() if name.startswith(_DETAIL_PREFIX)]


def _engine_phases(store, timelines: dict[int, RequestTimeline]) -> dict[int, list[Phase]]:
    """Walk each `instance_detail` stream, turning consecutive record pairs into phases.

    A record is written only when committed state changed, so the interval
    between two consecutive records has one kind throughout, decided by the
    state at its start. Queue membership alone does not decide the kind: a
    queued resident whose `prefilled` still lags `ctx` is being (re)computed
    just as much as a running one, so only a resident already fully prefilled
    while queued is genuinely idle. A resident missing from the later record
    on this instance either completed (the `request` stream's `complete_time`
    lines up with this interval's end) or moved to another instance, which
    that instance's own stream accounts for separately.
    """
    wanted = set(timelines)
    ends = {rid: [(turn.end, turn.end_generated) for turn in line.turns] for rid, line in timelines.items()}
    resume_times = {rid: [turn.start for turn in line.turns[1:]] for rid, line in timelines.items()}
    phases: dict[int, list[Phase]] = {rid: [] for rid in wanted}
    attempt: dict[int, int] = dict.fromkeys(wanted, 0)
    prefill_done: dict[tuple[int, int], bool] = {}
    in_reprefill: dict[tuple[int, int], bool] = {}

    streams = _detail_streams(store)
    if not streams:
        raise ValueError(
            "Phase reconstruction reads `instance_detail/*`, but this run wrote none. "
            "Re-run at telemetry.level=full."
        )
    for stream in streams:
        for earlier, later in pairwise(store.iter(stream)):
            t0, t1 = earlier["t"], later["t"]
            if t1 <= t0:
                continue
            instance_id = earlier["instance_id"]
            for queue in ("waiting_len", "running_len"):
                for rid_text, info in earlier[queue].items():
                    rid = int(rid_text)
                    if rid not in phases:
                        continue
                    ctx0 = info["ctx"]
                    prefilled = info["prefilled"]
                    nxt = later["running_len"].get(rid_text) or later["waiting_len"].get(rid_text)
                    # A resumed turn computes its context afresh, so what counts as a repeat is a
                    # computation after the first one of the same turn.
                    turn = bisect_right(resume_times[rid], t0 + 1e-9)
                    key = (rid, turn)
                    if prefilled < ctx0:
                        kind = "reprefill" if prefill_done.get(key) else "prefill"
                        if kind == "reprefill" and not in_reprefill.get(key):
                            attempt[rid] += 1
                            in_reprefill[key] = True
                        computed = (nxt["prefilled"] if nxt is not None else ctx0) - prefilled
                        emitted = max(0, nxt["generated"] - info["generated"]) if nxt is not None else 0
                        phases[rid].append(
                            Phase(kind, t0, t1, instance_id, max(0, computed), ctx0, attempt[rid], turn, emitted)
                        )
                        if nxt is not None and nxt["prefilled"] >= nxt["ctx"]:
                            prefill_done[key] = True
                        continue
                    in_reprefill[key] = False
                    if queue == "waiting_len":
                        phases[rid].append(
                            Phase("engine_wait", t0, t1, instance_id, 0, ctx0, attempt[rid], turn)
                        )
                        continue
                    if nxt is not None:
                        decoded = nxt["generated"] - info["generated"]
                    else:
                        # Gone from this instance with no trace, so either this
                        # interval ends where a turn is known to end, or the
                        # resident moved on and generated nothing on the hop.
                        ended = next(
                            (generated for end, generated in ends[rid] if abs(t1 - end) <= 1e-9), None
                        )
                        decoded = 0 if ended is None else ended - info["generated"]
                    prefill_done[key] = True
                    phases[rid].append(
                        Phase("decode", t0, t1, instance_id, max(0, decoded), ctx0, attempt[rid], turn)
                    )
    for rid in phases:
        phases[rid].sort(key=lambda p: p.t0)
    return phases


def _paused_windows(store) -> dict[int, list[tuple[float, float, str]]]:
    """Per instance, every `[start, end]` the system kept work off it, with the phase it counts as.

    An instance that slept for a step is `offline` from routing closing to its wake completing.
    An instance that stayed awake while loading new weights is `weight_load` for that pause.
    Both are per instance: under a partial overlap the fleet has no single answer.
    """
    windows: dict[int, list[tuple[float, float, str]]] = {}
    for window in offline_windows(store):
        windows.setdefault(window.instance_id, []).append((window.start, window.end, "offline"))
    for rec in store.iter("transition"):
        if rec.get("reason") != "publish" or rec.get("weight_load_until") is None:
            continue
        for resource in rec.get("weight_load", ()):
            role, _, index = str(resource).partition(":")
            if role != "rollout":
                continue
            windows.setdefault(int(index), []).append(
                (rec["t"], rec["weight_load_until"], "weight_load")
            )
    return windows


def _windows_for(
    windows: dict[int, list[tuple[float, float, str]]],
    instance_id: int | None,
) -> list[tuple[float, float, str]]:
    """The paused windows that belong to the instance a gap is attributed to."""
    return windows.get(instance_id, []) if instance_id is not None else []


def _fill_gaps(
    line: RequestTimeline,
    windows: dict[int, list[tuple[float, float, str]]],
) -> list[Phase]:
    """Cover a request's lifetime completely, labelling uncovered stretches.

    An uncovered stretch is time the request was admitted and unfinished while on no instance,
    which is router queueing, except where it overlaps a pause of the instance it was waiting
    for. A gap is attributed to the instance of the next phase when there is one, since that is
    the one whose capacity the request was waiting on, and to the previous instance otherwise.
    """
    out = list(line.phases)
    cursor = line.admit_time
    previous_instance = None
    for phase in sorted(line.phases, key=lambda p: p.t0):
        if phase.t0 > cursor + 1e-12:
            target = phase.instance_id if phase.instance_id is not None else previous_instance
            out.extend(_label_gap(cursor, phase.t0, _windows_for(windows, target), phase.attempt))
        cursor = max(cursor, phase.t1)
        if phase.instance_id is not None:
            previous_instance = phase.instance_id
    if line.complete_time > cursor + 1e-12:
        last_attempt = max((p.attempt for p in line.phases), default=0)
        out.extend(
            _label_gap(
                cursor,
                line.complete_time,
                _windows_for(windows, previous_instance),
                last_attempt,
            )
        )
    out.sort(key=lambda p: p.t0)
    return out


def _label_gap(t0: float, t1: float, windows: list[tuple[float, float, str]], attempt: int) -> list[Phase]:
    """Split `[t0, t1)` into router-queue pieces and the paused pieces `windows` label."""
    cuts = sorted({t0, t1} | {bound for start, end, _ in windows for bound in (start, end) if t0 < bound < t1})
    pieces = []
    for left, right in zip(cuts, cuts[1:]):
        middle = (left + right) / 2.0
        kind = next((kind for start, end, kind in windows if start <= middle <= end), "router_queue")
        pieces.append(Phase(kind, left, right, None, 0, 0, attempt))
    return pieces


def _checks(timelines: dict[int, RequestTimeline]) -> list[Check]:
    """Compare the reconstruction against facts it did not read."""
    clean = [
        line
        for line in timelines.values()
        if line.num_aborts == 0 and line.num_preemptions == 0
    ]
    token_bad = [
        (line.rid, line.generated_tokens(), sum(turn.decode_tokens for turn in line.turns))
        for line in clean
        if line.generated_tokens() != sum(turn.decode_tokens for turn in line.turns)
    ]
    time_bad = [
        (line.rid, max((p.t1 for p in line.phases), default=line.admit_time), line.complete_time)
        for line in timelines.values()
        if abs(max((p.t1 for p in line.phases), default=line.admit_time) - line.complete_time) > 1e-6
    ]
    abort_bad = [
        (line.rid, max((p.attempt for p in line.phases), default=0), line.num_aborts + line.num_preemptions)
        for line in timelines.values()
        if max((p.attempt for p in line.phases), default=0) > line.num_aborts + line.num_preemptions
    ]
    reprefill_bad = [
        line.rid
        for line in timelines.values()
        if line.reprefill_tokens > 0 and line.seconds_in("reprefill") <= 0.0
    ]
    return [
        Check(
            "decode_tokens_match",
            not token_bad,
            f"{len(token_bad)} of {len(clean)} uninterrupted requests disagree: {token_bad[:5]}",
        ),
        Check(
            "completion_time_match",
            not time_bad,
            f"{len(time_bad)} requests end at a time other than complete_time: {time_bad[:5]}",
        ),
        Check(
            "abort_count_match",
            not abort_bad,
            f"{len(abort_bad)} requests show more attempts than aborts plus preemptions: {abort_bad[:5]}",
        ),
        Check(
            "reprefill_present",
            not reprefill_bad,
            f"{len(reprefill_bad)} requests charged reprefill tokens but show no reprefill phase: {reprefill_bad[:5]}",
        ),
    ]


def request_phases(store) -> tuple[dict[int, RequestTimeline], list[Check]]:
    """
    Reconstruct every consumed request's phase timeline, with cross-source checks.

    Args:
        store (JsonlStore): A finished run's log store, opened for reading.

    Returns:
        tuple[dict[int, RequestTimeline], list[Check]]: Timelines by request id,
            and the agreement checks. A failed check means the reconstruction
            and the `request` stream disagree, which is a defect to fix rather
            than a tolerance to widen.
    """
    timelines, waits = _consume_requests(store)
    if not timelines:
        return {}, [Check("has_consumed_requests", False, "The request stream holds no consume events.")]
    engine = _engine_phases(store, timelines)
    windows = _paused_windows(store)
    for rid, line in timelines.items():
        line.phases = [*engine.get(rid, []), *waits[rid]]
        line.phases = _fill_gaps(line, windows)
    return timelines, _checks(timelines)
