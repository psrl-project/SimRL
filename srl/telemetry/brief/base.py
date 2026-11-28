"""One BriefSection per component, registered by name. The same shape as `srl.diagnosis.readers`'
`Reader`, deliberately: both are "turn telemetry into a named piece of a report," one at the
reconstruction's cost, one at a stream's. `srl.telemetry.brief` does not import `srl.diagnosis`.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from ..offline import TrainingWindow, instance_offline_spans, training_windows
from .segments import EventList, Segment

if TYPE_CHECKING:
    from ..store import JsonlStore
    from .windows import TrainWindow

_EVENTS_CACHE: "weakref.WeakKeyDictionary[Any, dict[tuple, Any]]" = weakref.WeakKeyDictionary()


def cached_per_store(store: "JsonlStore", key: tuple, build: Callable[[], Any]) -> Any:
    """Memoize one store's `build()` result under `key`, for that store's lifetime.

    `run_brief_sections` calls every section's `read()` once per training window, and several
    sections otherwise rebuild one stream's whole derived data from scratch on every one of
    those calls, turning a run with many windows into that many redundant passes over the same
    data. This caches the first call's result per store (weakly, so an entry is dropped once the
    store itself is, never growing unbounded across unrelated builds) and per section-chosen
    key (e.g. the section's name and an instance id, for a section with one list per instance),
    so only the first window pays the cost and every later one reuses it.
    """
    per_store = _EVENTS_CACHE.setdefault(store, {})
    if key not in per_store:
        per_store[key] = build()
    return per_store[key]


def cached_events(store: "JsonlStore", key: tuple, build: Callable[[], list[dict]]) -> EventList:
    """`cached_per_store` for an event list, held as an `EventList` so `integrate`, `peak` and
    `delta` sort it once for every window that reuses it."""
    return cached_per_store(store, key, lambda: EventList(build()))


def cached_training_windows(store: "JsonlStore") -> tuple["TrainingWindow", ...]:
    """`cached_per_store` for the training steps' handovers, held as a tuple."""
    return cached_per_store(store, ("training_windows",), lambda: tuple(training_windows(store)))


def cached_instance_offline(store: "JsonlStore", instance_id: int) -> tuple[tuple[float, float], ...]:
    """`cached_per_store` for one instance's offline spans, held as a tuple for bisecting."""
    return cached_per_store(
        store,
        ("offline", instance_id),
        lambda: instance_offline_spans(store, instance_id),
    )


def segment_to_dict(segment: Segment) -> dict:
    """A `Segment` as a JSON-serialisable dict, for a section's own `segments` list."""
    return {
        "t0": segment.t0,
        "t1": segment.t1,
        "bands": list(segment.bands),
        "label": segment.label,
        "numbers": segment.numbers,
    }


class BriefSection:
    """One component's slice of one window's brief: its own stream(s), bands, and numbers."""

    name: str = ""
    requires: tuple[str, ...] = ()

    def unavailable_reason(self, store: JsonlStore) -> str | None:
        """Default: every prefix in `requires` must name a stream the store actually has."""
        present = store.list_streams()
        missing = [
            prefix for prefix in self.requires
            if not any(stream == prefix or stream.startswith(f"{prefix}/") for stream in present)
        ]
        return f"streams not written: {missing}" if missing else None

    def read(self, store: JsonlStore, window: TrainWindow, thresholds: dict) -> dict:
        """Return `{"segments": [...], "bins": [...]}` plus whatever else this section adds."""
        raise NotImplementedError(f"BriefSection {self.name!r} does not implement read.")


BRIEF_SECTION_REGISTRY: dict[str, Callable[[], BriefSection]] = {}


def register_brief_section(name: str) -> Callable[[type[BriefSection]], type[BriefSection]]:
    """Class decorator adding a `BriefSection` to the registry under `name`."""

    def wrap(cls: type[BriefSection]) -> type[BriefSection]:
        if name in BRIEF_SECTION_REGISTRY:
            raise ValueError(f"Brief section {name!r} is already registered.")
        BRIEF_SECTION_REGISTRY[name] = cls
        cls.name = name
        return cls

    return wrap


def run_brief_sections(
    store: JsonlStore, window: TrainWindow, thresholds: dict, names: Sequence[str]
) -> tuple[dict[str, Any], dict[str, str]]:
    """
    Run the named sections against one window.

    Returns:
        tuple: `(sections, skipped)`. `sections[name]` is that section's own `read()` result.
            `skipped[name]` is the reason, for a section whose stream the run never wrote.

    Raises:
        KeyError: If a name is not registered.
    """
    sections: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for name in names:
        if name not in BRIEF_SECTION_REGISTRY:
            raise KeyError(f"Unknown brief section {name!r}. Available: {sorted(BRIEF_SECTION_REGISTRY)}.")
        section = BRIEF_SECTION_REGISTRY[name]()
        reason = section.unavailable_reason(store)
        if reason is not None:
            skipped[name] = reason
            continue
        sections[name] = section.read(store, window, thresholds)
    return sections, skipped
