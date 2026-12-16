"""Independent prices for whole operators, with one column per external slot."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .operators import OperatorGraph


@dataclass(frozen=True)
class JointPrices:
    """Each row is one simultaneous scenario across the entire fragment."""

    durations: np.ndarray
    unit: str
    missing: tuple[int, ...]
    topology: str | None
    earliest: np.ndarray | None = None

    def finish_ms(self, order: OperatorGraph) -> list[float]:
        """Evaluate a single released scenario without consulting its internal launches."""
        if self.topology != order.identity:
            raise ValueError("Operator prices are bound to a different execution order.")
        if self.missing or self.durations.shape != (1, len(order.parents)):
            raise ValueError("An operator price is absent or has incompatible dimensions.")
        prices = self.durations[0].tolist()
        minimum = self.earliest[0].tolist() if self.earliest is not None else prices
        scale = 1000 if self.unit == "us" else 0.001
        return [t / scale for t in order.finish_times(zip(prices, minimum, strict=True))]


class OperatorCostTable:
    """Keep the ordered operator contract separate from scenario and shape coordinates.

    The owner selects a compatible deployment and the appropriate coordinate
    axes. Missing columns stay explicit until an independent probe fills them.
    """

    def __init__(self, columns, trials, *, unit, topology=None):
        self.topology = topology
        if unit not in ("s", "us"):
            raise ValueError("Specify a supported service time unit.")
        self.unit = unit
        self.columns = tuple(columns)
        if not self.columns or len(set(self.columns)) != len(self.columns) or type(trials) is not int or trials <= 0:
            raise ValueError("A price table requires distinct operators and simultaneous observations.")
        self.shape = (trials, len(self.columns))
        self._rows = {}

    def add(self, coordinate, durations, *, earliest=None):
        if coordinate in self._rows:
            raise ValueError("Duplicate operator price coordinate.")
        row = self.row(durations, earliest=earliest)
        self._rows[coordinate] = row
        return row

    def row(self, durations, *, earliest=None):
        """Validate an operator vector without retaining a transient workload coordinate."""
        values = np.asarray(durations, dtype=np.float64)
        if values.shape != self.shape or np.isinf(values).any() or np.any(values < 0):
            raise ValueError("Invalid operator prices or incomplete participant set.")
        missing = tuple(map(int, np.flatnonzero(np.isnan(values).any(axis=0))))
        if earliest is not None:
            earliest = np.asarray(earliest, dtype=np.float64)
            if (
                earliest.shape != self.shape
                or not np.isfinite(earliest).all()
                or np.any(earliest < values)
                or np.any(earliest < 0)
            ):
                raise ValueError("Invalid operator completion bound.")
            earliest.setflags(write=False)
        values.setflags(write=False)
        return JointPrices(values, self.unit, missing, self.topology, earliest)

    def __getitem__(self, coordinate):
        return self._rows[coordinate]

    def __contains__(self, coordinate):
        return coordinate in self._rows

    def lookup(self, coordinate, *, position=None):
        """Read the exact coordinate, including the position when supplied."""
        key = coordinate if position is None else (coordinate, position)
        row = self._rows[key]
        if row.missing:
            raise ValueError(f"Unpriced operator columns {row.missing!r}.")
        return row.durations
