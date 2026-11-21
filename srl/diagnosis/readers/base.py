"""What a diagnosis reader is, and how one is looked up by name.

A reader turns one finished run's telemetry into named sections of `diagnosis.json`. It reads the
streams and the context built from them, and it never writes a stream or touches the simulator, so
a reader cannot change what it measures. Writing new observations is a separate seam, in
`srl.telemetry.probe`.

Adding a reader is adding a file. `readers/__init__.py` imports every module in this package, so a
new reader needs no edit to any existing file. That is deliberate: it is what lets the analysis
agent extend diagnosis without changing code that is already trusted.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from ..critical_path import StepWait, steps
from ..pricer import SoloPricer
from ..timeline import Check, RequestTimeline, request_phases

if TYPE_CHECKING:
    from ...simulator.config import SimConfig
    from ...telemetry.store import JsonlStore

RESERVED_KEYS = frozenset({"checks", "readers", "row_id", "selected_because", "row", "figures_skipped"})
"""Top-level keys of `diagnosis.json` that no reader may claim."""


class MissingTelemetry(ValueError):
    """A reader needs a stream the run did not write. The reader is skipped, with this message as the reason."""


class CrossSourceCheckError(RuntimeError):
    """A reconstruction disagrees with a stream it did not read, so nothing built on it can be trusted."""


class ReaderContext:
    """Everything a reader may read, built once per run.

    The reconstruction of requests into phases (`timelines`, `steps_`, `checks`) is built on first
    use, not when the context is. A reader that only reads a stream never pays for it, and a run that
    wrote no `instance_detail` can still be read by every reader that does not need it. Building it
    runs the cross-source checks, and it fails if any does not pass, so a reader never sees a
    reconstruction known to be wrong. A failure is cached too, so a second reader that needs the
    reconstruction sees the same failure immediately rather than paying to rebuild it.
    """

    def __init__(
        self,
        *,
        store: JsonlStore,
        pricer: SoloPricer,
        tp_by_instance: dict[int, int],
        staleness_horizon: int,
        cfg: SimConfig | None,
    ) -> None:
        self.store = store
        self.pricer = pricer
        self.tp_by_instance = tp_by_instance
        self.staleness_horizon = staleness_horizon
        self.cfg = cfg
        self._reconstruction: tuple[dict[int, RequestTimeline], list[StepWait], list[Check]] | None = None
        self._reconstruction_error: Exception | None = None

    def _reconstruct(self) -> tuple[dict[int, RequestTimeline], list[StepWait], list[Check]]:
        if self._reconstruction_error is not None:
            raise self._reconstruction_error
        if self._reconstruction is None:
            if not any(stream.startswith("instance_detail") for stream in self.store.list_streams()):
                error = MissingTelemetry(
                    "Phase reconstruction reads instance_detail/*, but this run wrote none. "
                    "Re-run at telemetry.level=full."
                )
                self._reconstruction_error = error
                raise error
            try:
                timelines, checks = request_phases(self.store)
                _raise_if_failed(checks)
            except Exception as error:
                self._reconstruction_error = error
                raise
            self._reconstruction = (timelines, steps(self.store, timelines), checks)
        return self._reconstruction

    @property
    def timelines(self) -> dict[int, RequestTimeline]:
        """Each request's reconstructed phases. Needs the run's `instance_detail` streams."""
        return self._reconstruct()[0]

    @property
    def steps_(self) -> list[StepWait]:
        """The training steps and the request that bound each. Needs `timelines`."""
        return self._reconstruct()[1]

    @property
    def checks(self) -> list[Check]:
        """The cross-source checks of the reconstruction. Needs `timelines`."""
        return self._reconstruct()[2]

    @property
    def reconstructed(self) -> bool:
        """Whether the reconstruction has been built yet."""
        return self._reconstruction is not None


def _raise_if_failed(checks: Sequence[Check]) -> None:
    bad = [check for check in checks if not check.ok]
    if bad:
        raise CrossSourceCheckError(
            "Cross-source checks failed, so the reconstruction disagrees with the streams: "
            + ", ".join(f"{check.name}: {check.detail}" for check in bad)
        )


def build_context(
    store: JsonlStore,
    *,
    rollout_cost: Any,
    tp_by_instance: dict[int, int],
    block_size: int,
    staleness_horizon: int,
    cfg: SimConfig | None = None,
) -> ReaderContext:
    """
    Gather what every reader needs. The reconstruction itself is built lazily.

    Args:
        store (JsonlStore): The finished run's telemetry.
        rollout_cost (Any): The cost model the engine priced with, so solo prices match it.
        tp_by_instance (dict[int, int]): Tensor-parallel degree per instance id.
        block_size (int): KV block size the run used.
        staleness_horizon (int): The run's staleness horizon, with `None` already mapped to 0.
        cfg (SimConfig | None): The run's configuration, for readers that need a field of it.

    Returns:
        ReaderContext: The context. Reading `timelines`, `steps_` or `checks` builds the
            reconstruction, and raises `CrossSourceCheckError` if a cross-source check fails.
    """
    return ReaderContext(
        store=store,
        pricer=SoloPricer({tp: rollout_cost for tp in set(tp_by_instance.values())}, block_size),
        tp_by_instance=tp_by_instance,
        staleness_horizon=staleness_horizon,
        cfg=cfg,
    )


class Reader:
    """One section of a diagnosis.

    Subclass it, set `keys` to every top-level key `read` returns, set `requires` to the stream
    prefixes the reader cannot work without, and register it with `register_reader`.
    """

    name: str = ""
    keys: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()

    def unavailable_reason(self, ctx: ReaderContext) -> str | None:
        """Return why this reader cannot run on `ctx`, or None when it can.

        The default is a stream test: every prefix in `requires` must name a stream that exists.
        Override it for a dependency a stream test cannot see, such as an optional package.
        """
        present = ctx.store.list_streams()
        missing = [
            prefix
            for prefix in self.requires
            if not any(stream == prefix or stream.startswith(f"{prefix}/") for stream in present)
        ]
        return f"streams not written: {missing}" if missing else None

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        """Return this reader's sections as JSON-serializable values, keyed by `keys`."""
        raise NotImplementedError(f"Reader {self.name!r} does not implement read.")

    def checks(self, ctx: ReaderContext) -> list[Check]:
        """Return cross-source checks of this reader's own numbers. Any failure stops the diagnosis."""
        return []


READER_REGISTRY: dict[str, Callable[[], Reader]] = {}
"""Reader name -> constructor. Populated by `register_reader`."""

_KEY_OWNER: dict[str, str] = {}


def register_reader(name: str) -> Callable[[type[Reader]], type[Reader]]:
    """Class decorator adding a reader to the registry under `name`.

    Raises:
        ValueError: If `name` is taken, if the reader declares no keys, or if a key is reserved or
            already owned by another reader, so two readers cannot silently overwrite a section.
    """

    def wrap(cls: type[Reader]) -> type[Reader]:
        if name in READER_REGISTRY:
            raise ValueError(f"Reader {name!r} is already registered.")
        if not cls.keys:
            raise ValueError(f"Reader {name!r} declares no keys.")
        reserved = sorted(set(cls.keys) & RESERVED_KEYS)
        if reserved:
            raise ValueError(f"Reader {name!r} claims reserved keys {reserved}.")
        clashes = {key: _KEY_OWNER[key] for key in cls.keys if key in _KEY_OWNER}
        if clashes:
            raise ValueError(f"Reader {name!r} claims keys already owned by another reader: {clashes}.")
        READER_REGISTRY[name] = cls
        _KEY_OWNER.update({key: name for key in cls.keys})
        cls.name = name
        return cls

    return wrap


def build_reader(name: str) -> Reader:
    """Construct the registered reader called `name`.

    Raises:
        KeyError: If no reader is registered under that name, listing the ones that are.
    """
    if name not in READER_REGISTRY:
        raise KeyError(f"Unknown reader {name!r}. Available: {sorted(READER_REGISTRY)}.")
    return READER_REGISTRY[name]()


@dataclass(frozen=True)
class ReaderRun:
    """The outcome of running a list of readers on one context."""

    sections: dict[str, Any]
    ran: list[str]
    skipped: dict[str, str]
    checks: list[Check]


def run_readers(ctx: ReaderContext, names: Sequence[str]) -> ReaderRun:
    """
    Run the named readers in order and merge their sections.

    Args:
        ctx (ReaderContext): The reconstruction to read.
        names (Sequence[str]): Registered reader names, in the order to run them.

    Returns:
        ReaderRun: Merged sections, which readers ran, which were skipped and why, and every check.

    Raises:
        KeyError: When a name is not registered.
        ValueError: When a reader returns a key it did not declare.
        CrossSourceCheckError: When any reader's own check fails.
    """
    sections: dict[str, Any] = {}
    ran: list[str] = []
    skipped: dict[str, str] = {}
    checks: list[Check] = []
    for name in names:
        reader = build_reader(name)
        reason = reader.unavailable_reason(ctx)
        if reason is not None:
            skipped[name] = reason
            continue
        try:
            section = reader.read(ctx)
        except MissingTelemetry as error:
            skipped[name] = str(error)
            continue
        undeclared = sorted(set(section) - set(reader.keys))
        if undeclared:
            raise ValueError(f"Reader {name!r} returned undeclared keys {undeclared}.")
        sections.update(section)
        checks.extend(reader.checks(ctx))
        ran.append(name)
    _raise_if_failed(checks)
    return ReaderRun(sections=sections, ran=ran, skipped=skipped, checks=checks)
