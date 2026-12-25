"""What a probe is, and how one is attached to a running simulation.

A probe records an observation the built-in telemetry does not. It is the write side of
diagnosis, as a reader is the read side: it is called after a fixed set of simulator events, reads
the run through a `RunSnapshot`, and writes records to its own stream `probe/<name>`.

Three things make a probe unable to change the run it watches. It receives frozen snapshots, never
the simulator's own objects. It writes only through an `emit` bound to its own stream. And it is
attached by wrapping methods on the simulator instance, after the original returns, so it runs
after a state change and never before or in place of one. None of this proves a probe harmless: a
probe can still reach the simulator through `RunSnapshot.raw`. The proof is that the re-run with the
probe attached reproduces the original sweep row on every gated field.

Adding a probe is adding a file under `srl/diagnosis/probes/`, which is imported without an edit to
any existing file.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

HOOKS: dict[str, str] = {
    "run_engine": "_run_engine",
    "publish_weights": "_publish_weights",
    "finish_training": "_finish_training",
    "collect": "_collect",
    "consume_batch": "_consume_batch",
    "emit_inventory": "_emit_inventory",
    "admit_group": "_admit_group",
    "dispatch_router": "_dispatch_router",
    "stage": "_stage",
    "start_training": "_start_training",
    "discard": "_discard",
    "result": "_result",
}
"""Event name -> the simulator method it fires after.

Each method either returns a value the loop acts on or changes state the loop then relies on, and a
probe fires after it returns, so the event sees the state the loop will see next. Methods that
decide something (placing a request, taking a batch, reshaping the fleet) are absent on purpose:
wrapping one is a decision point, not an observation point.
"""

RESERVED_FIELDS = frozenset({"event", "t"})
"""Fields every record carries, added by the bus. A probe may not set them."""


@dataclass(frozen=True)
class RequestSnapshot:
    """A frozen copy of the fields of one request a probe may read, as of the moment it was taken."""

    rid: int
    group_id: int
    source_group_id: int
    prompt_len: int
    target_len: int
    generated: int
    admit_time: float
    complete_time: float | None
    v_traj: int
    instance_id: int | None
    consume_version: int | None
    num_aborts: int
    num_preemptions: int


@dataclass(frozen=True)
class InstanceSnapshot:
    """A frozen copy of one rollout instance's occupancy."""

    instance_id: int
    tp: int
    t_local: float
    n_running: int
    """The engine's running queue: the decode batch plus every in-flight prefill, as vLLM counts it."""
    n_waiting: int
    """Requests not admitted yet, plus the ones preemption sent back. None of them holds a block."""
    blocks_used: int
    kv_blocks: int


def _request_snapshot(req: Any) -> RequestSnapshot:
    return RequestSnapshot(
        rid=req.rid,
        group_id=req.group_id,
        source_group_id=req.source_group_id,
        prompt_len=req.prompt_len,
        target_len=req.target_len,
        generated=req.generated,
        admit_time=req.admit_time,
        complete_time=req.complete_time,
        v_traj=req.v_traj,
        instance_id=req.instance_id,
        consume_version=req.consume_version,
        num_aborts=req.num_aborts,
        num_preemptions=req.num_preemptions,
    )


class RunSnapshot:
    """A read-only handle on a simulation, taken at one coherent moment.

    The handle itself holds the simulator and reads it when an accessor is called, so a probe that
    keeps one and calls it later sees the later state. Every accessor returns frozen copies, so
    nothing a probe holds can alter the run. Keep the copies, not the handle. `raw` is the
    exception, kept for the observation the accessors do not cover. A probe that uses it is
    trusted only as far as its re-run reproduces the sweep row.
    """

    def __init__(self, sim: Any) -> None:
        self._sim = sim

    @property
    def raw(self) -> Any:
        """The simulator itself. Reading through it is fine, writing through it breaks the run."""
        return self._sim

    @property
    def t(self) -> float:
        """Return the simulated clock."""
        return self._sim.t

    @property
    def train_version(self) -> int:
        """Return the number of training steps completed."""
        return self._sim.train_version

    def instances(self) -> tuple[InstanceSnapshot, ...]:
        """Return one occupancy snapshot per rollout instance."""
        return tuple(
            InstanceSnapshot(
                instance_id=inst.instance_id,
                tp=inst.tp,
                t_local=inst.t_local,
                n_running=inst.n_running,
                n_waiting=inst.n_waiting,
                blocks_used=inst.blocks_used(),
                kv_blocks=inst.kv_blocks,
            )
            for inst in self._sim.instances
        )

    def staged(self) -> dict[int, tuple[RequestSnapshot, ...]]:
        """Return groups visible to the router but not yet admitted, by group id."""
        return {gid: tuple(map(_request_snapshot, group)) for gid, group in self._sim.inv.staged.items()}

    def inflight(self) -> tuple[RequestSnapshot, ...]:
        """Return requests admitted and not yet finished."""
        return tuple(map(_request_snapshot, self._sim.inv.inflight))

    def pending(self) -> dict[int, tuple[RequestSnapshot, ...]]:
        """Return finished requests whose group is incomplete, by group id."""
        return {gid: tuple(map(_request_snapshot, group)) for gid, group in self._sim.inv.pending.items()}

    def ready(self) -> tuple[RequestSnapshot, ...]:
        """Return finished requests whose group is complete and not yet consumed."""
        return tuple(map(_request_snapshot, self._sim.inv.ready))

    def consumed(self) -> tuple[RequestSnapshot, ...]:
        """Return every request a training step has consumed."""
        return tuple(map(_request_snapshot, self._sim.inv.consumed))


class Probe:
    """One observation.

    Subclass it, set `events` to the names in `HOOKS` it wants to hear, implement `sample`, and
    register it with `register_probe`. `sample` is called after each such event with a `RunSnapshot` of the
    run and an `emit` that writes one record to `probe/<name>`.
    """

    name: str = ""
    events: tuple[str, ...] = ()

    def sample(self, event: str, snapshot: RunSnapshot, emit: Callable[..., None]) -> None:
        """Record what this probe observes. Call `emit(field=value, ...)` once per record."""
        raise NotImplementedError(f"Probe {self.name!r} does not implement sample.")


PROBE_REGISTRY: dict[str, Callable[..., Probe]] = {}
"""Probe name -> constructor. Populated by `register_probe`."""


def register_probe(name: str) -> Callable[[type[Probe]], type[Probe]]:
    """Class decorator adding a probe to the registry under `name`.

    Raises:
        ValueError: If `name` is taken, if the probe subscribes to no event, or if it subscribes to
            an event that is not in `HOOKS`.
    """

    def wrap(cls: type[Probe]) -> type[Probe]:
        if name in PROBE_REGISTRY:
            raise ValueError(f"Probe {name!r} is already registered.")
        if not cls.events:
            raise ValueError(f"Probe {name!r} subscribes to no event.")
        unknown = sorted(set(cls.events) - set(HOOKS))
        if unknown:
            raise ValueError(f"Probe {name!r} subscribes to unknown events {unknown}. Available: {sorted(HOOKS)}.")
        PROBE_REGISTRY[name] = cls
        cls.name = name
        return cls

    return wrap


def build_probe(name: str, **kwargs: Any) -> Probe:
    """Construct the registered probe called `name`.

    Raises:
        KeyError: If no probe is registered under that name, listing the ones that are.
    """
    if name not in PROBE_REGISTRY:
        raise KeyError(f"Unknown probe {name!r}. Available: {sorted(PROBE_REGISTRY)}.")
    return PROBE_REGISTRY[name](**kwargs)


class ProbeBus:
    """The probes attached to one simulation, and the records they have written."""

    def __init__(self, sim: Any, probes: Sequence[Probe]) -> None:
        self._sim = sim
        self._event = ""
        self._by_event: dict[str, list[Probe]] = {}
        self.records: dict[str, int] = {probe.name: 0 for probe in probes}
        self._emitters: dict[str, Callable[..., None]] = {}
        for probe in probes:
            for event in probe.events:
                self._by_event.setdefault(event, []).append(probe)
            self._emitters[probe.name] = self._emitter(probe.name)

    def _emitter(self, name: str) -> Callable[..., None]:
        stream = f"probe/{name}"

        def emit(**fields: Any) -> None:
            clash = sorted(set(fields) & RESERVED_FIELDS)
            if clash:
                raise ValueError(f"Probe {name!r} set reserved fields {clash}.")
            self._sim.telemetry.store.write(stream, event=self._event, t=self._sim.t, **fields)
            self.records[name] += 1

        return emit

    def events(self) -> list[str]:
        """Return the events at least one attached probe listens to."""
        return list(self._by_event)

    def fire(self, event: str) -> None:
        """Call every probe subscribed to `event` with a new `RunSnapshot` of the run."""
        self._event = event
        snapshot = RunSnapshot(self._sim)
        for probe in self._by_event.get(event, ()):
            probe.sample(event, snapshot, self._emitters[probe.name])


def attach_probes(sim: Any, probes: Sequence[Probe]) -> ProbeBus:
    """
    Wrap the simulator methods the probes listen to, so each fires its probes after it returns.

    Args:
        sim (Any): A built, not yet run `Simulator`, of any subclass.
        probes (Sequence[Probe]): The probes to attach. Each must have a registered name.

    Returns:
        ProbeBus: Its `records` counts what each probe has written so far.

    Raises:
        ValueError: When probes are already attached, a probe has no name, or a probe's stream
            would be silently dropped because the run keeps no real store or excludes the stream.
    """
    if getattr(sim, "_probe_bus", None) is not None:
        raise ValueError("Probes are already attached to this simulator.")
    store = sim.telemetry.store
    if store is None or not sim.telemetry.enabled:
        raise ValueError(
            "Probes need a real telemetry store, but this run keeps none, so every record would be dropped."
        )
    for probe in probes:
        if not probe.name:
            raise ValueError(f"Probe {type(probe).__name__} has no name. Register it with register_probe.")
        if store.excluded(f"probe/{probe.name}"):
            raise ValueError(f"The store excludes probe/{probe.name}, so its records would be dropped.")

    bus = ProbeBus(sim, probes)
    for event in bus.events():
        setattr(sim, HOOKS[event], _hook(getattr(sim, HOOKS[event]), event, bus))
    sim._probe_bus = bus
    return bus


def _hook(original: Callable[..., Any], event: str, bus: ProbeBus) -> Callable[..., Any]:
    """Return `original` followed by a fire of `event`, passing arguments and result through unchanged."""

    @functools.wraps(original)
    def hooked(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        bus.fire(event)
        return result

    return hooked
