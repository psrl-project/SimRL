"""Preserve request geometry until the selected physical regions have been bound."""

from dataclasses import dataclass, replace
from itertools import product

from srl.cost.graph.semantic.bind import Binding

from .guards import dispatch
from .replica_steps import dispatch_key, joint_features, with_logits


def valid_arrivals(path):
    """Only an interior round can advance live requests without admitting a new prompt."""
    return (
        isinstance(path, (list, tuple))
        and bool(path)
        and all(type(n) is int and n >= 0 for n in path)
        and path[0] > 0
        and path[-1] > 0
    )


def _partitions(width, gap, limit):
    # Each request can join the current wave or start one after zero through `gap` decode rounds.
    paths = 1
    for _ in range(width - 1):
        paths *= gap + 2
        if 2 * paths - 1 > limit:
            raise ValueError("Supply explicit arrival waves or increase the admission prefix limit.")
    for cuts in product(range(gap + 2), repeat=width - 1):
        path = [1]
        for cut in reversed(cuts):
            if cut:
                path.extend([0] * (cut - 1))
                path.append(1)
            else:
                path[-1] += 1
        yield path


def admission_prefixes(prompt_tokens, waves=None, *, max_decode_gap=0, max_prefixes=1024):
    """Enumerate whole prompt arrivals in submission order, retaining each live decode age."""
    width = len(prompt_tokens)
    if not width or any(type(p) is not int or p <= 0 for p in prompt_tokens):
        raise ValueError("Supply positive prompt lengths in scheduler order.")
    if type(max_prefixes) is not int or max_prefixes <= 0:
        raise ValueError("The admission prefix limit must be positive.")
    if type(max_decode_gap) is not int or max_decode_gap < 0 or (waves is not None and max_decode_gap):
        raise ValueError("Use either explicit waves or a nonnegative decode gap limit.")
    if waves is None:
        waves = _partitions(width, max_decode_gap, max_prefixes)
    elif not waves:
        raise ValueError("Expected at least one arrival sequence.")
    prefixes = {}
    for path in waves:
        if not valid_arrivals(path) or sum(path) != width:
            raise ValueError("Each arrival sequence must partition the prompt lengths.")
        rows = []
        for i, count in enumerate(path, 1):
            start = len(rows)
            rows = [(c + q, p, 1) for c, p, q in rows]
            rows.extend((0, p, p) for p in prompt_tokens[start : start + count])
            prefixes[tuple(path[:i])] = rows
            if len(prefixes) > max_prefixes:
                raise ValueError("Too many distinct admission prefixes.")
    return prefixes


@dataclass(frozen=True)
class RankLayout:
    """
    Store the scheduled prefix, prompt boundary and query length of each request.

    The scheduler owns the order. The optional state slots identify the individual
    sequences without making request identifiers part of a reuse key.
    """

    mode: str
    padded: int
    rows: tuple[tuple[int, int, int], ...]
    slots: tuple = ()
    logits: int | None = None
    idle: bool = False

    def __post_init__(self):
        if (
            not self.mode
            or type(self.padded) is not int
            or self.padded <= 0
            or bool(self.rows) == self.idle
            or (self.slots and len(self.slots) != len(self.rows))
            or any(
                len(row) != 3 or any(type(v) is not int for v in row) or row[0] < 0 or row[1] <= 0 or row[2] <= 0
                for row in self.rows
            )
            or self.padded < self.tokens
        ):
            raise ValueError("Invalid real scheduler layout or dispatched shape.")
        if self.logits is not None and (type(self.logits) is not int or not 0 <= self.logits <= self.padded):
            raise ValueError("Invalid logit count.")

    @classmethod
    def from_step(cls, step):
        mode, padded = step["dispatch"]
        return cls(
            mode,
            padded,
            tuple(tuple(row) for row in step["layout"]),
            tuple(step.get("state_slots", step.get("request_ids", ()))),
            step.get("logits_tokens"),
            bool(step.get("dummy")),
        )

    @property
    def tokens(self):
        return sum(q for _, _, q in self.rows)

    @property
    def prefill_count(self):
        return sum(c < p for c, p, _ in self.rows)

    @property
    def logit_rows(self):
        if self.logits is not None:
            return self.logits
        return sum(c + q >= p for c, p, q in self.rows)

    @property
    def phase(self):
        if self.idle:
            return "idle"
        pre = self.prefill_count
        return "decode" if not pre else "prefill" if pre == len(self.rows) else "mixed"

    def features(self):
        base = (
            self.mode,
            self.phase,
            self.padded,
            len(self.rows),
            self.tokens,
            sum(q * c + q * (q + 1) // 2 for c, _, q in self.rows),
            max((c + q for c, _, q in self.rows), default=0),
        )
        return with_logits(base, self.logit_rows)

    def signature(self):
        # Decode context growth is a pricing coordinate. A prompt chunk changes the attention plan.
        return (
            self.mode,
            self.padded,
            self.logit_rows,
            tuple((c, q, c + q >= p) if c < p else (-1, q, True) for c, p, q in self.rows),
        )

    def dispatch(self, candidates):
        """Choose the first compatible backend descriptor for ordinary single-replica execution."""
        if self.idle:
            raise ValueError("Resolve idle padding jointly with the other replicas.")
        queries = {q for _, _, q in self.rows}
        uniform = next(iter(queries)) if len(queries) == 1 else None
        return dispatch(candidates, self.tokens, len(self.rows), uniform)

    def binding(self):
        return Binding(
            dict(
                tokens=self.tokens,
                padded=self.padded,
                requests=len(self.rows),
                prefill_requests=self.prefill_count,
                prefill_tokens=sum(min(q, max(0, p - c)) for c, p, q in self.rows),
                decode_tokens=sum(max(0, q - max(0, p - c)) for c, p, q in self.rows),
                logits=self.logit_rows,
                kv_work=self.features()[5],
                extent=self.features()[6],
            )
        )


@dataclass(frozen=True)
class StepLayout:
    """A joint step with one physical layout per rank and one representative per replica."""

    ranks: tuple[RankLayout, ...]
    representatives: tuple[int, ...] = ()

    def __post_init__(self):
        if not self.ranks or all(r.idle for r in self.ranks):
            raise ValueError("A step requires active requests.")
        if self.representatives:
            if len(set(self.representatives)) != len(self.representatives) or any(
                r < 0 or r >= len(self.ranks) for r in self.representatives
            ):
                raise ValueError("Invalid replica representatives.")
        elif any(r != self.ranks[0] for r in self.ranks[1:]):
            raise ValueError("TP participants disagree on request layout.")

    @classmethod
    def from_step(cls, step, tp=1):
        if "ranks" in step:
            return cls(tuple(RankLayout.from_step(r) for r in step["ranks"]), tuple(step["representatives"]))
        return cls((RankLayout.from_step(step),) * tp)

    @classmethod
    def from_batch(cls, batch, *, prompt_lengths, dispatch, tp):
        """Bind a simulator StepBatch without guessing prompt ends from chunk lengths."""
        rows = []
        slots = []
        for span in batch.requests:
            prompt = prompt_lengths[span.rid]
            start, end = span.token_span
            q = span.query_len if span.phase == "prefill" else end - start
            if span.phase == "mixed":
                if span.pre_step_kv + span.query_len != prompt:
                    raise ValueError("Mixed span does not reach its prompt boundary.")
                q += span.query_len
            elif span.phase == "prefill" and span.pre_step_kv + q > prompt:
                raise ValueError("Prefill span crosses the prompt boundary.")
            elif span.phase == "decode" and span.query_len:
                raise ValueError("Decode span contains prompt queries.")
            if (span.phase == "decode") != (span.pre_step_kv >= prompt):
                raise ValueError("Request phase disagrees with its prompt boundary.")
            rows.append((span.pre_step_kv, prompt, q))
            slots.append(span.state_slot)
        return cls.from_step(dict(layout=rows, state_slots=slots, dispatch=dispatch), tp)

    @property
    def features(self):
        if self.representatives:
            return joint_features(dict(ranks=self.ranks, representatives=self.representatives), RankLayout.features)
        return self.ranks[0].features()

    @property
    def dispatch(self):
        return dispatch_key(self.features)

    def geometry(self):
        """Remove sequence identity only after validating the original state bindings."""
        if not any(r.slots for r in self.ranks):
            return self
        return StepLayout(tuple(replace(r, slots=()) for r in self.ranks), self.representatives)

    @property
    def signature(self):
        if self.representatives:
            return tuple(r.signature() for r in self.ranks)
        return self.ranks[0].signature()
