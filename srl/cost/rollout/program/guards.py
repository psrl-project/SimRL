"""Resolve externally visible backend decisions from offline evidence."""

from __future__ import annotations

from collections import defaultdict

from .coverage import MissingGraph, NeedCalibration, request


class DispatchGuards:
    """Use the backend's ordered descriptors or an unambiguous observed decision.

    A missing worker table cannot establish a launch mode. In a complete
    dispatcher table the backend default for an unmatched request is NONE.
    """

    def __init__(self, policy, size):
        if policy is not None and (len(policy) != size or any(not isinstance(t, dict) for t in policy)):
            raise ValueError("A dispatch policy must describe every worker.")
        self.policy = policy
        self.observed = defaultdict(set)
        self.joint = defaultdict(set)

    def register(self, layout):
        if layout.representatives:
            self.joint[self._joint_key(layout.ranks)].add(tuple((r.mode, r.padded) for r in layout.ranks))
            return
        mode, phase, padded, n, actual = layout.features[:5]
        self.observed[phase, n, actual].add((mode, padded))

    @staticmethod
    def _joint_key(ranks):
        return tuple((r.idle, *r.signature()[2:]) for r in ranks)

    def resolve_joint(self, ranks):
        """Look up a coordinated decision, including empty replicas, without a target trace."""
        matches = self.joint.get(self._joint_key(ranks), ())
        if len(matches) != 1:
            raise NeedCalibration(
                "No unique coordinated dispatch for this set of replica layouts.",
                [request("dispatch", replicas=self._joint_key(ranks))],
            )
        return next(iter(matches))

    def known(self, phase, count, tokens):
        choices = self.observed.get((phase, count, tokens), ())
        if len(choices) != 1:
            raise MissingGraph(f"Supply the backend dispatch for {phase}/{count}/{tokens}.")
        return next(iter(choices))

    def resolve(self, rank):
        if self.policy is None:
            return self.known(rank.phase, len(rank.rows), rank.tokens)
        decisions = {rank.dispatch(table) for table in self.policy}
        if len(decisions) != 1:
            raise MissingGraph("Backend participants disagree on dispatch.")
        return decisions.pop()

    def check(self, layout):
        # Replica coordination may pad idle ranks. Validate these as a joint
        # layout against the program index instead of dispatching them locally.
        if self.policy is None or layout.representatives:
            return
        rank = layout.ranks[0]
        predicted = self.resolve(rank)
        if (rank.mode, rank.padded) != predicted:
            raise NeedCalibration(
                "The supplied dispatch conflicts with the captured policy.",
                [request("dispatch", expected=predicted, actual=(rank.mode, rank.padded))],
            )

    def decode_buckets(self):
        """Enumerate finite, one-token dispatch cases without allocating any tokens."""
        if self.policy is None:
            return {
                n: next(iter(choices))
                for (phase, n, tokens), choices in sorted(self.observed.items())
                if phase == "decode" and tokens == n and len(choices) == 1
            }
        widths = sorted({int(k) for t in self.policy for k in t if int(k) > 0})
        buckets = {}
        for n in widths:
            decisions = {dispatch(t, n, n, 1) for t in self.policy}
            if len(decisions) != 1:
                raise MissingGraph(f"Backend participants disagree on decode width {n!r}.")
            mode, padded = decisions.pop()
            if mode != "NONE":
                buckets[n] = (mode, padded)
        return buckets


def dispatch(candidates, tokens, count, uniform):
    for mode, padded, capacity, expected in candidates.get(str(tokens), ()):
        if padded >= tokens and (capacity is None or capacity >= count) and (expected is None or expected == uniform):
            return mode, padded
    return "NONE", tokens
