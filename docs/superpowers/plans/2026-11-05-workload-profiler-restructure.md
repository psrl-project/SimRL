# Workload and Profiler Restructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganize `srl/workload/` into shared, single-turn, agentic, and collection modules, and move the prefix-cache probe and the two framework-specific search spaces into `srl/profiler/adapters/`, with no behaviour change.

**Architecture:** A generic `GroupedSequence` owns the group-ordered cycling container, and `GroupedWorkload`/`AgenticWorkload` delegate to it. Shared trace-envelope, statistics, serialization, and continuous-fit helpers move into focused modules. Agentic modules become a subpackage. Real-vLLM collection becomes a `collect/` subpackage, and its server launcher becomes a shared private module. The profiler keeps its `adapters/` grouping and loses two modules that belong under a specific adapter.

**Tech Stack:** Python 3.12, pytest, ruff, numpy, scipy (deferred), Hydra.

## Global Constraints

- Run every command after `source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh`.
- This is a structural change. Simulator behaviour, JSON artifact fields and values, `kind` strings, Hydra workload group names, and `srl-workload` CLI flags must not change.
- Do not add compatibility shims or old-path re-exports for moved deep modules. Update every call site in the same change.
- Stage only the files named in each task. The working tree contains unrelated modifications from another task.
- After a `git mv`, the old path no longer exists, so `git add <old> <new>` fails with exit 128. Stage only the new path. `git mv` has already staged the deletion and the rename.
- Every task ends with a green test run before its commit.
- Match the existing code style. Docstrings use complete sentences and backticked identifiers. Comments carry no history or measurements.

---

### Task 1: Shared summary statistics

**Files:**
- Create: `srl/workload/stats.py`
- Create: `tests/test_workload_stats.py`
- Modify: `srl/workload/trace.py:1-44`
- Modify: `srl/workload/agentic_trace.py:1-53` and `:246-262`

**Interfaces:**
- Consumes: nothing.
- Produces: `summary_stats(values, *, n_bins=20, empty_ok=False, integral_bounds=False) -> dict[str, Any]`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_workload_stats.py`:

```python
"""Shared summary statistics for both workload trace formats."""

from __future__ import annotations

import pytest

from srl.workload.stats import summary_stats


def test_integral_bounds_preserve_the_joint_trace_header_types():
    stats = summary_stats([10, 20, 30, 40, 50], n_bins=5, integral_bounds=True)
    assert stats["mean"] == 30.0
    assert stats["median"] == 30.0
    assert stats["min"] == 10
    assert stats["max"] == 50
    assert isinstance(stats["min"], int)
    assert isinstance(stats["max"], int)
    assert len(stats["histogram"]["counts"]) == 5


def test_empty_ok_returns_an_empty_mapping():
    assert summary_stats([], n_bins=5, empty_ok=True) == {}


def test_empty_without_empty_ok_raises():
    with pytest.raises(ValueError, match="at least one value"):
        summary_stats([], n_bins=5)
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
pytest tests/test_workload_stats.py -q
```

Expected: `ModuleNotFoundError: No module named 'srl.workload.stats'`.

- [ ] **Step 3: Implement `srl/workload/stats.py`**

```python
"""Summary statistics shared by the joint and agentic workload traces."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def summary_stats(
    values: Sequence[float] | Sequence[int],
    *,
    n_bins: int = 20,
    empty_ok: bool = False,
    integral_bounds: bool = False,
) -> dict[str, Any]:
    """Summarize a series as one histogram plus five scalars.

    Args:
        values: The series to summarize.
        n_bins: Histogram bins.
        empty_ok: Return `{}` for an empty series instead of raising. An agentic
            axis can have no observation when no trajectory has a turn.
        integral_bounds: Cast `min` and `max` to `int`. Joint trace lengths are
            integers and its header records them as such.

    Returns:
        `mean`, `median`, `p95`, `min`, `max`, and a `histogram` with `bin_edges`
        and `counts`.

    Raises:
        ValueError: The series is empty and `empty_ok` is false.
    """
    if len(values) == 0:
        if empty_ok:
            return {}
        raise ValueError("summary_stats needs at least one value.")
    array = np.asarray(values, dtype=np.float64)
    counts, bin_edges = np.histogram(array, bins=n_bins)
    bound = int if integral_bounds else float
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "min": bound(array.min()),
        "max": bound(array.max()),
        "histogram": {
            "bin_edges": [float(edge) for edge in bin_edges],
            "counts": [int(count) for count in counts],
        },
    }
```

- [ ] **Step 4: Run the new test**

```bash
pytest tests/test_workload_stats.py -q
```

Expected: 3 passed.

- [ ] **Step 5: Rewire `srl/workload/trace.py`**

Remove `import numpy as np` and replace the body of `compute_length_stats` with a call:

```python
from .stats import summary_stats


def compute_length_stats(lengths: list[int], n_bins: int = 20) -> dict[str, Any]:
    """Compute summary statistics and a histogram for a list of lengths.

    Args:
        lengths (list[int]): Token lengths to summarize.
        n_bins (int): Number of histogram bins.

    Returns:
        dict[str, Any]: `mean`, `median`, `p95`, `min`, `max`, and a
        `histogram` with `bin_edges`/`counts`.
    """
    return summary_stats(lengths, n_bins=n_bins, integral_bounds=True)
```

- [ ] **Step 6: Rewire `srl/workload/agentic_trace.py`**

Remove `import numpy as np` and the private `_stats` function. Add this import next to the other relative imports:

```python
from .stats import summary_stats
```

Replace each `_stats(...)` call in `compute_agentic_stats` with `summary_stats(..., empty_ok=True)`:

```python
    return {
        "n_groups": len(groups),
        "n_trajectories": len(trajectories),
        "turns_per_trajectory": summary_stats(turn_counts, n_bins=n_bins, empty_ok=True),
        "tool_tokens": summary_stats(tool_tokens, n_bins=n_bins, empty_ok=True),
        "tool_latency": summary_stats(tool_latency, n_bins=n_bins, empty_ok=True),
        "next_gen_len": summary_stats(next_gen_len, n_bins=n_bins, empty_ok=True),
    }
```

- [ ] **Step 7: Run the affected tests**

```bash
pytest tests/test_workload_stats.py tests/test_workload_trace_groups.py tests/test_workload_agentic_trace.py -q
```

Expected: all passed.

- [ ] **Step 8: Commit**

```bash
git add srl/workload/stats.py srl/workload/trace.py srl/workload/agentic_trace.py tests/test_workload_stats.py
git commit -m "refactor(workload): share summary statistics across both trace formats"
```

---

### Task 2: Shared JSONL trace envelope and serialization helpers

**Files:**
- Create: `srl/workload/trace_io.py`
- Create: `tests/test_workload_trace_io.py`
- Modify: `srl/workload/trace.py` (`write_group_trace`, `read_group_trace`, new helpers)
- Modify: `srl/workload/agentic.py` (`write_agentic_trace`, `read_agentic_trace`, new helpers)
- Modify: `srl/workload/fit.py` (`to_dict`, `from_dict`)
- Modify: `srl/workload/agentic_fit.py` (`to_dict`, `from_dict`)

**Interfaces:**
- Consumes: `srl.workload.stats` from Task 1.
- Produces:
  - `write_jsonl_trace(path, header, records) -> Path`
  - `iter_trace_records(path) -> Iterator[dict[str, Any]]`
  - `workload.trace.group_to_dict`, `workload.trace.group_from_dict`
  - `workload.agentic.turn_to_dict`, `trajectory_to_dict`, `trajectory_from_dict`,
    `group_to_dict`, `group_from_dict`

- [ ] **Step 1: Write the failing test**

Create `tests/test_workload_trace_io.py`:

```python
"""The JSONL envelope shared by both trace formats."""

from __future__ import annotations

import json

from srl.workload.trace_io import iter_trace_records, write_jsonl_trace


def test_round_trip_writes_the_header_first_and_skips_it_on_read(tmp_path):
    path = write_jsonl_trace(
        tmp_path / "trace.jsonl",
        {"n_groups": 2, "note": "x"},
        [{"group_id": 0}, {"group_id": 1}],
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0]) == {"_meta": True, "n_groups": 2, "note": "x"}
    assert list(iter_trace_records(path)) == [{"group_id": 0}, {"group_id": 1}]


def test_iter_skips_blank_lines(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text('{"_meta": true}\n\n{"group_id": 0}\n', encoding="utf-8")
    assert list(iter_trace_records(path)) == [{"group_id": 0}]
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
pytest tests/test_workload_trace_io.py -q
```

Expected: `ModuleNotFoundError: No module named 'srl.workload.trace_io'`.

- [ ] **Step 3: Implement `srl/workload/trace_io.py`**

```python
"""The JSONL envelope shared by the joint and agentic trace formats.

A trace file is one `_meta` JSON object followed by one record per group. The two
formats differ in their header fields and record payloads, not in this envelope.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def write_jsonl_trace(
    path: str | Path,
    header: dict[str, Any],
    records: Iterable[dict[str, Any]],
) -> Path:
    """Write a `_meta` header line followed by one JSON line per record.

    Args:
        path: Destination JSONL path. Parents are created.
        header: Header fields merged after `"_meta": True`.
        records: JSON-compatible records in file order.

    Returns:
        Path: The path written.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"_meta": True, **header}) + "\n")
        for record in records:
            fh.write(json.dumps(record) + "\n")
    return output


def iter_trace_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield every non-header record in a trace, skipping blank lines.

    Args:
        path: Trace JSONL path.

    Yields:
        dict[str, Any]: One parsed record at a time.
    """
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "_meta" in record:
                continue
            yield record
```

- [ ] **Step 4: Run the new test**

```bash
pytest tests/test_workload_trace_io.py -q
```

Expected: 2 passed.

- [ ] **Step 5: Rewire `srl/workload/trace.py`**

Add `from .trace_io import iter_trace_records, write_jsonl_trace` and add the two
serialization helpers after `RequestGroup`:

```python
def group_to_dict(group: RequestGroup) -> dict[str, Any]:
    """Convert one group to its JSONL record."""
    return {
        "group_id": group.group_id,
        "prompt_len": group.prompt_len,
        "output_lens": list(group.output_lens),
    }


def group_from_dict(record: dict[str, Any]) -> RequestGroup:
    """Build one group from its JSONL record."""
    return RequestGroup(
        group_id=int(record["group_id"]),
        prompt_len=int(record["prompt_len"]),
        output_lens=tuple(int(value) for value in record["output_lens"]),
    )
```

In `write_group_trace`, remove `"_meta": True` from `header` and replace the file-writing
block with:

```python
    return write_jsonl_trace(output_path, header, (group_to_dict(group) for group in groups))
```

In `read_group_trace`, replace the file loop with:

```python
    groups: list[RequestGroup] = []
    for record in iter_trace_records(path):
        if "output_lens" not in record:
            continue
        groups.append(group_from_dict(record))
        if n_groups and len(groups) >= n_groups:
            break
    return groups
```

- [ ] **Step 6: Rewire `srl/workload/agentic.py`**

Add `from .trace_io import iter_trace_records, write_jsonl_trace`. Rename the existing
`_turn_to_dict` to `turn_to_dict`, `_trajectory_to_dict` to `trajectory_to_dict`, and add
`trajectory_from_dict` and `group_to_dict`/`group_from_dict`:

```python
def turn_to_dict(turn: ToolTurn) -> dict[str, Any]:
    return {
        "tool_tokens": turn.tool_tokens,
        "tool_latency": turn.tool_latency,
        "next_gen_len": turn.next_gen_len,
    }


def trajectory_to_dict(trajectory: AgenticTrajectory) -> dict[str, Any]:
    return {
        "first_gen_len": trajectory.first_gen_len,
        "turns": [turn_to_dict(turn) for turn in trajectory.turns],
    }


def trajectory_from_dict(value: dict[str, Any]) -> AgenticTrajectory:
    return AgenticTrajectory(
        first_gen_len=int(value["first_gen_len"]),
        turns=tuple(
            ToolTurn(
                tool_tokens=int(turn["tool_tokens"]),
                tool_latency=float(turn["tool_latency"]),
                next_gen_len=int(turn["next_gen_len"]),
            )
            for turn in value["turns"]
        ),
    )


def group_to_dict(group: AgenticGroup) -> dict[str, Any]:
    return {
        "group_id": group.group_id,
        "prompt_len": group.prompt_len,
        "trajectories": [trajectory_to_dict(trajectory) for trajectory in group.trajectories],
    }


def group_from_dict(value: dict[str, Any]) -> AgenticGroup:
    return AgenticGroup(
        group_id=int(value["group_id"]),
        prompt_len=int(value["prompt_len"]),
        trajectories=tuple(trajectory_from_dict(item) for item in value["trajectories"]),
    )
```

In `write_agentic_trace`, remove `"_meta": True` from `header` and replace the file-writing
block with:

```python
    return write_jsonl_trace(output_path, header, (group_to_dict(group) for group in groups))
```

In `read_agentic_trace`, replace the file loop with:

```python
    groups: list[AgenticGroup] = []
    for record in iter_trace_records(path):
        if "trajectories" not in record:
            continue
        groups.append(group_from_dict(record))
        if n_groups and len(groups) >= n_groups:
            break
    return groups
```

- [ ] **Step 7: Use the same serialization helpers in both fit artifacts**

In `srl/workload/trace.py`, the helpers are already public. In `srl/workload/fit.py`, import
`group_from_dict` and `group_to_dict` from `.trace` and replace the inline dict construction:

```python
            "real_groups": [group_to_dict(group) for group in self.real_groups],
```

```python
            real_groups=tuple(group_from_dict(group) for group in value["real_groups"]),
```

In `srl/workload/agentic_fit.py`, import `group_from_dict` and `group_to_dict` from
`.agentic`, delete the private `_trajectory_from_dict` and `_group_from_dict`, and replace:

```python
            "real_groups": [group_to_dict(group) for group in self.real_groups],
```

```python
            real_groups=tuple(group_from_dict(group) for group in value["real_groups"]),
```

The private `_trajectory_to_dict` call inside the old inline construction disappears with the
inline construction.

- [ ] **Step 8: Run the trace and fit tests**

```bash
pytest tests/test_workload_trace_io.py tests/test_workload_trace_groups.py \
    tests/test_workload_agentic.py tests/test_workload_fit.py \
    tests/test_workload_agentic_fit.py tests/test_workload_sharding.py -q
```

Expected: all passed.

- [ ] **Step 9: Commit**

```bash
git add srl/workload/trace_io.py srl/workload/trace.py srl/workload/agentic.py \
    srl/workload/fit.py srl/workload/agentic_fit.py tests/test_workload_trace_io.py
git commit -m "refactor(workload): share the trace envelope and serialization helpers"
```

---

### Task 3: Generic grouped sequence and delegating workloads

**Files:**
- Create: `srl/workload/sequence.py`
- Create: `tests/test_workload_sequence.py`
- Modify: `srl/workload/grouped.py:17-135`
- Modify: `srl/workload/agentic.py:58-145`

**Interfaces:**
- Consumes: nothing.
- Produces: `GroupedSequence(groups, *, payload_attr, unit_noun, owner_label)` with
  `groups`, `n_groups`, `n_requests`, `group_size`, `mean_prompt_len`, and `request(index)`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_workload_sequence.py`:

```python
"""The group-ordered cycling container shared by both workload shapes."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from srl.workload.sequence import GroupedSequence


@dataclass(frozen=True)
class _Group:
    group_id: int
    prompt_len: int
    items: tuple[int, ...]


def _sequence() -> GroupedSequence[_Group, int]:
    return GroupedSequence(
        [_Group(0, 10, (1, 2)), _Group(1, 30, (3, 4))],
        payload_attr="items",
        unit_noun="items",
        owner_label="A test workload",
    )


def test_flattens_in_group_order_and_wraps_on_a_group_boundary():
    sequence = _sequence()
    assert [sequence.request(index) for index in range(5)] == [
        (0, 10, 1),
        (0, 10, 2),
        (1, 30, 3),
        (1, 30, 4),
        (0, 10, 1),
    ]


def test_properties_weight_groups_by_their_payload_count():
    sequence = _sequence()
    assert sequence.n_groups == 2
    assert sequence.n_requests == 4
    assert sequence.group_size == 2
    assert sequence.mean_prompt_len == 20.0


def test_empty_workload_raises():
    with pytest.raises(ValueError, match="at least one group"):
        GroupedSequence(
            [], payload_attr="items", unit_noun="items", owner_label="A test workload"
        )


def test_ragged_groups_raise():
    with pytest.raises(ValueError, match="same number of items"):
        GroupedSequence(
            [_Group(0, 10, (1,)), _Group(1, 20, (2, 3))],
            payload_attr="items",
            unit_noun="items",
            owner_label="A test workload",
        )


def test_zero_payload_group_raises():
    with pytest.raises(ValueError, match="same number of items"):
        GroupedSequence(
            [_Group(0, 10, ())],
            payload_attr="items",
            unit_noun="items",
            owner_label="A test workload",
        )
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
pytest tests/test_workload_sequence.py -q
```

Expected: `ModuleNotFoundError: No module named 'srl.workload.sequence'`.

- [ ] **Step 3: Implement `srl/workload/sequence.py`**

```python
"""An ordered, cycling sequence of groups shared by both workload shapes.

DAPO samples N responses per prompt, so a group is the unit the simulator admits and
consumes together. Both workload shapes differ only in what one response carries: a
single-turn response is an output length, an agentic response is a trajectory plan.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Generic, TypeVar

G = TypeVar("G")
P = TypeVar("P")


class GroupedSequence(Generic[G, P]):
    """An ordered, cycling sequence of groups.

    A group exposes `group_id`, `prompt_len`, and a tuple of payloads named by
    `payload_attr`. Every group must carry the same number of payloads. Indices
    beyond the sequence wrap around, and because the sequence is group-ordered and
    complete, wraparound restarts on a group boundary.
    """

    def __init__(
        self,
        groups: Sequence[G],
        *,
        payload_attr: str,
        unit_noun: str,
        owner_label: str,
    ) -> None:
        if not groups:
            raise ValueError(f"{owner_label} needs at least one group.")
        self.groups: list[G] = list(groups)
        self.group_size = len(getattr(self.groups[0], payload_attr))
        if self.group_size == 0:
            raise ValueError(
                f"Every group must hold the same number of {unit_noun}, expected "
                f"{self.group_size}."
            )
        for group in self.groups:
            size = len(getattr(group, payload_attr))
            if size != self.group_size:
                raise ValueError(
                    f"Every group must hold the same number of {unit_noun}, expected "
                    f"{self.group_size}, got {size}."
                )
        self._requests: list[tuple[int, int, P]] = [
            (group.group_id, group.prompt_len, payload)
            for group in self.groups
            for payload in getattr(group, payload_attr)
        ]

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def n_requests(self) -> int:
        return len(self._requests)

    @property
    def mean_prompt_len(self) -> float:
        """Mean prompt length per request, so larger groups weigh more."""
        return sum(prompt_len for _, prompt_len, _ in self._requests) / len(self._requests)

    def request(self, index: int) -> tuple[int, int, P]:
        """Return `(group_id, prompt_len, payload)` for an index, wrapping."""
        return self._requests[index % len(self._requests)]
```

- [ ] **Step 4: Run the new test**

```bash
pytest tests/test_workload_sequence.py -q
```

Expected: 5 passed.

- [ ] **Step 5: Rewrite `srl/workload/grouped.py` to delegate**

Add `from .sequence import GroupedSequence` and replace the `GroupedWorkload` class body with:

```python
class GroupedWorkload:
    """An ordered, cycling sequence of requests grouped by shared prompt."""

    def __init__(self, groups: list[RequestGroup]):
        self._sequence = GroupedSequence(
            groups,
            payload_attr="output_lens",
            unit_noun="responses",
            owner_label="A grouped workload",
        )

    @classmethod
    def from_groups(cls, groups: list[RequestGroup]) -> "GroupedWorkload":
        """
        Build from explicit groups.

        Args:
            groups (list[RequestGroup]): Groups in the order requests are issued.

        Returns:
            GroupedWorkload: The workload over those groups.
        """
        return cls(list(groups))

    @classmethod
    def from_lengths(
        cls,
        prompt_lengths: list[int],
        output_lengths: list[int],
    ) -> "GroupedWorkload":
        """
        Build a workload of single-response groups from two length lists.

        An ungrouped workload is a workload whose groups hold one response each.
        The two lists are sampled into `max(len(prompt_lengths), len(output_lengths))`
        groups, with each list cycling modulo its own length. The workload then repeats
        with that same period.

        Args:
            prompt_lengths (list[int]): Prompt lengths to cycle.
            output_lengths (list[int]): Response lengths to cycle.

        Returns:
            GroupedWorkload: One group per request.
        """
        if not prompt_lengths or not output_lengths:
            raise ValueError("Both prompt_lengths and output_lengths must be non-empty.")
        n = max(len(prompt_lengths), len(output_lengths))
        return cls(
            [
                RequestGroup(
                    group_id=i,
                    prompt_len=int(prompt_lengths[i % len(prompt_lengths)]),
                    output_lens=(int(output_lengths[i % len(output_lengths)]),),
                )
                for i in range(n)
            ]
        )

    @classmethod
    def from_trace(cls, path: str | Path, n_groups: int = 0) -> "GroupedWorkload":
        """
        Build from a joint group trace artifact.

        Args:
            path (str | Path): JSONL trace written by `write_group_trace`.
            n_groups (int): Cap on groups read. 0 reads every group.

        Returns:
            GroupedWorkload: The workload over the trace's groups.
        """
        return cls(read_group_trace(path, n_groups=n_groups))

    @property
    def groups(self) -> list[RequestGroup]:
        return self._sequence.groups

    @property
    def n_groups(self) -> int:
        return self._sequence.n_groups

    @property
    def n_requests(self) -> int:
        return self._sequence.n_requests

    @property
    def group_size(self) -> int:
        return self._sequence.group_size

    @property
    def mean_prompt_len(self) -> float:
        """Mean prompt length per request, so larger groups weigh more."""
        return self._sequence.mean_prompt_len

    def request(self, index: int) -> tuple[int, int, int]:
        """
        Return `(group_id, prompt_len, output_len)` for a request index.

        Indices beyond the workload wrap around. Because the sequence is
        group-ordered and complete, wraparound restarts at a group boundary.

        Args:
            index (int): Zero-based request index, unbounded above.

        Returns:
            tuple[int, int, int]: The group id and the paired lengths.
        """
        return self._sequence.request(index)
```

- [ ] **Step 6: Rewrite `srl/workload/agentic.py` to delegate**

Add `from .sequence import GroupedSequence` and replace the `AgenticWorkload` class body with:

```python
class AgenticWorkload:
    """An ordered, cycling sequence of agentic trajectories grouped by shared prompt."""

    def __init__(self, groups: list[AgenticGroup]):
        self._sequence = GroupedSequence(
            groups,
            payload_attr="trajectories",
            unit_noun="trajectories",
            owner_label="An agentic workload",
        )

    @classmethod
    def from_groups(cls, groups: list[AgenticGroup]) -> "AgenticWorkload":
        """
        Build from explicit groups.

        Args:
            groups (list[AgenticGroup]): Groups in the order requests are issued.

        Returns:
            AgenticWorkload: The workload over those groups.
        """
        return cls(list(groups))

    @classmethod
    def from_trace(cls, path: str | Path, n_groups: int = 0) -> "AgenticWorkload":
        """
        Build from an agentic trace artifact.

        Args:
            path (str | Path): JSONL trace written by `write_agentic_trace`.
            n_groups (int): Cap on groups read. 0 reads every group.

        Returns:
            AgenticWorkload: The workload over the trace's groups.
        """
        return cls(read_agentic_trace(path, n_groups=n_groups))

    @property
    def groups(self) -> list[AgenticGroup]:
        return self._sequence.groups

    @property
    def n_groups(self) -> int:
        return self._sequence.n_groups

    @property
    def n_requests(self) -> int:
        return self._sequence.n_requests

    @property
    def group_size(self) -> int:
        return self._sequence.group_size

    @property
    def mean_prompt_len(self) -> float:
        """Mean prompt length per request, so larger groups weigh more."""
        return self._sequence.mean_prompt_len

    def request(self, index: int) -> tuple[int, int, AgenticTrajectory]:
        """
        Return `(group_id, prompt_len, trajectory)` for a request index.

        Indices beyond the workload wrap around. Because the sequence is
        group-ordered and complete, wraparound restarts at a group boundary.

        Args:
            index (int): Zero-based request index, unbounded above.

        Returns:
            tuple[int, int, AgenticTrajectory]: The group id, the prompt
            length, and the trajectory's turn plan.
        """
        return self._sequence.request(index)
```

- [ ] **Step 7: Run the workload and simulator tests**

```bash
pytest tests/test_workload_sequence.py tests/test_workload_grouped.py \
    tests/test_workload_agentic.py tests/test_config.py tests/test_e2e.py -q
```

Expected: all passed.

- [ ] **Step 8: Commit**

```bash
git add srl/workload/sequence.py srl/workload/grouped.py srl/workload/agentic.py \
    tests/test_workload_sequence.py
git commit -m "refactor(workload): compose both workloads over one grouped sequence"
```

---

### Task 4: Public continuous-fit core

**Files:**
- Create: `srl/workload/fit_core.py`
- Create: `tests/test_workload_fit_core.py`
- Modify: `srl/workload/fit.py:48-161`, `:193-472`
- Modify: `srl/workload/agentic_fit.py:85-93`, and every use of the renamed helpers
- Modify: `tests/test_workload_fit.py:10-14` and every use
- Modify: `tests/test_workload_agentic_fit.py:12` and `:200`

**Interfaces:**
- Consumes: nothing.
- Produces: `AxisMode`, `ContinuousFit`, `fit_continuous_family`,
  `sample_continuous_family`, `capped_fraction`, `round_length`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_workload_fit_core.py`:

```python
"""The public continuous-fit core shared by both workload fits."""

from __future__ import annotations

import numpy as np

from srl.workload.fit_core import (
    ContinuousFit,
    capped_fraction,
    fit_continuous_family,
    round_length,
    sample_continuous_family,
)


def test_lognormal_fit_round_trips_its_transform():
    values = np.exp(np.random.default_rng(0).normal(5.0, 0.3, size=500))
    fit = fit_continuous_family(values)
    assert isinstance(fit, ContinuousFit)
    samples = sample_continuous_family(fit, 1000, np.random.default_rng(1))
    assert samples.shape == (1000,)
    assert samples.min() > 0


def test_capped_fraction_counts_values_at_the_cap():
    assert capped_fraction([100, 200, 300], max_output_tokens=200) == 2 / 3


def test_round_length_floors_at_one_and_caps():
    assert round_length(0.2) == 1
    assert round_length(999.0, cap=100) == 100
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
pytest tests/test_workload_fit_core.py -q
```

Expected: `ModuleNotFoundError: No module named 'srl.workload.fit_core'`.

- [ ] **Step 3: Implement `srl/workload/fit_core.py`**

```python
"""Continuous-family fitting shared by the single-turn and agentic workload fits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np

AxisMode: TypeAlias = Literal["exact", "fit"]

_SKEW_THRESHOLD = 0.5  # Bulmer's rule of thumb magnitude for "skewed."


@dataclass(frozen=True)
class ContinuousFit:
    """One fitted 1-D continuous family: lognormal (possibly reflected) or normal.

    A lognormal cannot fit data that includes non-positive values, so whenever
    `family == "lognormal"`, the data was first mapped onto a strictly positive series
    `y` by one affine transform, and the lognormal was fit to `y`, not to the original
    values:

        y = anchor - values   if reflected else   values - anchor

    `anchor` and `reflected` together record that transform so
    `sample_continuous_family` can invert it exactly. For a `family == "normal"` fit,
    `anchor` is unused (always 0.0) and `reflected` is always False: no transform was
    needed.
    """

    family: Literal["lognormal", "normal"]
    params: tuple[float, float]
    anchor: float
    reflected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "params": [float(p) for p in self.params],
            "anchor": float(self.anchor),
            "reflected": bool(self.reflected),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ContinuousFit":
        return cls(
            family=value["family"],
            params=(float(value["params"][0]), float(value["params"][1])),
            anchor=float(value["anchor"]),
            reflected=bool(value["reflected"]),
        )


def fit_continuous_family(values: np.ndarray) -> ContinuousFit:
    """
    Select and fit one of {lognormal, reflected lognormal, normal} by skewness.

    `values` may be signed (pooled log-residuals, centered near zero) or strictly positive
    (prompt lengths). See `ContinuousFit` for how a signed series is made positive before a
    lognormal fit. A near-zero-variance `values` (e.g. every residual is exactly 0, which
    happens when `group_size == 1`) makes `scipy.stats.skew` return `nan`, so both
    comparisons below are False and this falls through to the normal branch, which fits
    `(mu, sigma=0)` and samples the constant exactly.

    Args:
        values (np.ndarray): A 1-D sample with at least one element.

    Returns:
        ContinuousFit: the selected family and its parameters.
    """
    # Deferred because only workload fitting needs scipy, and every other workload
    # source should not pay its import.
    from scipy import stats  # noqa: PLC0415

    values = np.asarray(values, dtype=np.float64)
    skewness = float(stats.skew(values))
    if skewness < -_SKEW_THRESHOLD:
        anchor = float(np.max(values)) + 1.0
        y = anchor - values
        shape, _loc, scale = stats.lognorm.fit(y, floc=0)
        return ContinuousFit(
            family="lognormal",
            params=(float(shape), float(scale)),
            anchor=anchor,
            reflected=True,
        )
    if skewness > _SKEW_THRESHOLD:
        anchor = min(0.0, float(np.min(values)) - 1.0)
        y = values - anchor
        shape, _loc, scale = stats.lognorm.fit(y, floc=0)
        return ContinuousFit(
            family="lognormal",
            params=(float(shape), float(scale)),
            anchor=anchor,
            reflected=False,
        )
    mu, sigma = stats.norm.fit(values)
    return ContinuousFit(
        family="normal", params=(float(mu), float(sigma)), anchor=0.0, reflected=False
    )


def sample_continuous_family(
    fit: ContinuousFit, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw `n` samples from a `ContinuousFit`, inverting its fit-time transform."""
    # Deferred: see fit_continuous_family.
    from scipy import stats  # noqa: PLC0415

    if fit.family == "normal":
        mu, sigma = fit.params
        return stats.norm.rvs(loc=mu, scale=sigma, size=n, random_state=rng)
    shape, scale = fit.params
    y = stats.lognorm.rvs(shape, loc=0, scale=scale, size=n, random_state=rng)
    return (fit.anchor - y) if fit.reflected else (y + fit.anchor)


def capped_fraction(lengths: list[int], max_output_tokens: int) -> float:
    """Fraction of `lengths` at or above `max_output_tokens` (`p_cap`)."""
    lengths = list(lengths)
    if not lengths:
        raise ValueError("capped_fraction needs at least one length.")
    return sum(1 for value in lengths if value >= max_output_tokens) / len(lengths)


def round_length(value: float, *, cap: int | None = None) -> int:
    """Round a continuous length to a valid positive integer token count."""
    rounded = max(1, int(round(value)))
    if cap is not None:
        rounded = min(cap, rounded)
    return rounded
```

- [ ] **Step 4: Run the new test**

```bash
pytest tests/test_workload_fit_core.py -q
```

Expected: 3 passed.

- [ ] **Step 5: Rewire `srl/workload/fit.py`**

Remove the moved definitions (`AxisMode`, `_SKEW_THRESHOLD`, `_ContinuousFit`,
`_fit_continuous_family`, `_sample_continuous_family`, `_capped_fraction`, `_round_len`).
Keep `_group_center`, `_validate_groups`, `_KIND`, and `_ARTIFACT_VERSION`. Add:

```python
from .fit_core import (
    AxisMode,
    ContinuousFit,
    capped_fraction,
    fit_continuous_family,
    round_length,
    sample_continuous_family,
)
```

Apply these renames everywhere in the rest of the file, including docstrings:

- `_ContinuousFit` becomes `ContinuousFit`
- `_fit_continuous_family` becomes `fit_continuous_family`
- `_sample_continuous_family` becomes `sample_continuous_family`
- `_capped_fraction` becomes `capped_fraction`
- `_round_len` becomes `round_length`

- [ ] **Step 6: Rewire `srl/workload/agentic_fit.py`**

Change the import block:

```python
from .agentic import AgenticGroup, AgenticTrajectory, ToolTurn
from .fit_core import (
    AxisMode,
    ContinuousFit,
    capped_fraction,
    fit_continuous_family,
    round_length,
    sample_continuous_family,
)
```

Apply the same five renames everywhere in the file, including docstrings. Delete nothing
else: `_AxisFit`, `_round_count`, and `_clip_value` stay here.

- [ ] **Step 7: Update the existing test imports and names**

In `tests/test_workload_fit.py`:

```python
from srl.workload.fit import WorkloadFit
from srl.workload.fit_core import (
    capped_fraction,
    fit_continuous_family,
    sample_continuous_family,
)
```

Replace every `_fit_continuous_family` with `fit_continuous_family`, every
`_sample_continuous_family` with `sample_continuous_family`, and every `_capped_fraction`
with `capped_fraction` in that file.

In `tests/test_workload_agentic_fit.py`:

```python
from srl.workload.fit_core import ContinuousFit
```

Replace its one `_ContinuousFit(...)` use with `ContinuousFit(...)`.

- [ ] **Step 8: Run the fit tests**

```bash
pytest tests/test_workload_fit_core.py tests/test_workload_fit.py     tests/test_workload_agentic_fit.py tests/test_config.py -q
```

Expected: all passed.

- [ ] **Step 9: Commit**

```bash
git add srl/workload/fit_core.py srl/workload/fit.py srl/workload/agentic_fit.py     tests/test_workload_fit_core.py tests/test_workload_fit.py     tests/test_workload_agentic_fit.py
git commit -m "refactor(workload): promote the shared continuous-fit core to a public module"
```

---

### Task 5: The `agentic/` subpackage

**Files:**
- Create: `srl/workload/agentic/__init__.py`
- Create: `srl/workload/agentic/trace.py`
- Move: `srl/workload/agentic.py` to `srl/workload/agentic/source.py`
- Move: `srl/workload/agentic_trace.py` to `srl/workload/agentic/collect.py`
- Move: `srl/workload/agentic_fit.py` to `srl/workload/agentic/fit.py`
- Modify: `srl/workload/__init__.py`
- Modify: `srl/cli/main.py:50-51`
- Modify: `tests/test_workload_agentic_fit.py`, `tests/test_workload_agentic_trace.py`

**Interfaces:**
- Consumes: `GroupedSequence`, `trace_io`, `fit_core`, and the serialization helpers.
- Produces: `srl.workload.agentic` re-exports `ToolTurn`, `AgenticTrajectory`,
  `AgenticGroup`, `AgenticWorkload`, `read_agentic_trace`, `write_agentic_trace`.
  `srl.workload.agentic.collect` exports `parse_batch_rollout` and
  `compute_agentic_stats`. `srl.workload.agentic.fit` exports `AgenticWorkloadFit`.

- [ ] **Step 1: Move the files**

```bash
mkdir -p srl/workload/agentic
git mv srl/workload/agentic.py srl/workload/agentic/source.py
git mv srl/workload/agentic_trace.py srl/workload/agentic/collect.py
git mv srl/workload/agentic_fit.py srl/workload/agentic/fit.py
```

- [ ] **Step 2: Split `source.py` and create `trace.py`**

In `agentic/source.py`, keep only the dataclasses and `AgenticWorkload`. Change the import
block to:

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..sequence import GroupedSequence
```

Replace `AgenticWorkload.from_trace` with a lazy import so `source.py` does not import
`trace.py` at module scope:

```python
    @classmethod
    def from_trace(cls, path: str | Path, n_groups: int = 0) -> "AgenticWorkload":
        from .trace import read_agentic_trace

        return cls(read_agentic_trace(path, n_groups=n_groups))
```

Remove the trace I/O and serialization functions from `source.py`. Create
`agentic/trace.py`:

```python
"""Trace artifact I/O for agentic workloads.

The JSONL file contains a `_meta` header followed by one record per `AgenticGroup`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..trace_io import iter_trace_records, write_jsonl_trace
from .source import AgenticGroup, AgenticTrajectory, ToolTurn


def turn_to_dict(turn: ToolTurn) -> dict[str, Any]:
    return {
        "tool_tokens": turn.tool_tokens,
        "tool_latency": turn.tool_latency,
        "next_gen_len": turn.next_gen_len,
    }


def trajectory_to_dict(trajectory: AgenticTrajectory) -> dict[str, Any]:
    return {
        "first_gen_len": trajectory.first_gen_len,
        "turns": [turn_to_dict(turn) for turn in trajectory.turns],
    }


def trajectory_from_dict(value: dict[str, Any]) -> AgenticTrajectory:
    return AgenticTrajectory(
        first_gen_len=int(value["first_gen_len"]),
        turns=tuple(
            ToolTurn(
                tool_tokens=int(turn["tool_tokens"]),
                tool_latency=float(turn["tool_latency"]),
                next_gen_len=int(turn["next_gen_len"]),
            )
            for turn in value["turns"]
        ),
    )


def group_to_dict(group: AgenticGroup) -> dict[str, Any]:
    return {
        "group_id": group.group_id,
        "prompt_len": group.prompt_len,
        "trajectories": [trajectory_to_dict(item) for item in group.trajectories],
    }


def group_from_dict(value: dict[str, Any]) -> AgenticGroup:
    return AgenticGroup(
        group_id=int(value["group_id"]),
        prompt_len=int(value["prompt_len"]),
        trajectories=tuple(trajectory_from_dict(item) for item in value["trajectories"]),
    )


def write_agentic_trace(
    groups: list[AgenticGroup],
    output_path: str | Path,
    metadata: dict[str, Any],
) -> Path:
    """
    Write an agentic trace artifact.

    Args:
        groups (list[AgenticGroup]): Groups to write, one JSONL line each.
        output_path (str | Path): Destination JSONL path. Parents are created.
        metadata (dict[str, Any]): Provenance merged into the `_meta` header.

    Returns:
        Path: The path written to.

    Raises:
        ValueError: `groups` is empty or ragged.
    """
    if not groups:
        raise ValueError("An agentic trace needs at least one group.")
    group_size = len(groups[0].trajectories)
    if any(len(group.trajectories) != group_size for group in groups):
        raise ValueError(
            f"Every group must hold the same number of trajectories, expected {group_size}."
        )
    header = {
        "n_groups": len(groups),
        "group_size": group_size,
        **metadata,
    }
    return write_jsonl_trace(output_path, header, (group_to_dict(group) for group in groups))


def read_agentic_trace(path: str | Path, n_groups: int = 0) -> list[AgenticGroup]:
    """
    Read an agentic trace artifact.

    Args:
        path (str | Path): JSONL trace written by `write_agentic_trace`.
        n_groups (int): Cap on groups read. 0 reads every group.

    Returns:
        list[AgenticGroup]: Groups in file order.
    """
    groups: list[AgenticGroup] = []
    for record in iter_trace_records(path):
        if "trajectories" not in record:
            continue
        groups.append(group_from_dict(record))
        if n_groups and len(groups) >= n_groups:
            break
    return groups
```

Create `agentic/__init__.py`:

```python
"""Multi-turn agentic workload source."""

from .source import AgenticGroup, AgenticTrajectory, AgenticWorkload, ToolTurn
from .trace import read_agentic_trace, write_agentic_trace

__all__ = [
    "AgenticGroup",
    "AgenticTrajectory",
    "AgenticWorkload",
    "ToolTurn",
    "read_agentic_trace",
    "write_agentic_trace",
]
```

- [ ] **Step 3: Fix `agentic/collect.py` imports and move `compute_agentic_stats` input**

Change:

```python
from srl.workload.agentic import AgenticGroup, AgenticTrajectory, ToolTurn
```

to:

```python
from .source import AgenticGroup, AgenticTrajectory, ToolTurn
```

Change `from .._logging import srl_logger` to `from ..._logging import srl_logger`.
Add `from ..stats import summary_stats`, remove `import numpy as np`, delete `_stats`, and
replace the four `_stats(...)` calls in `compute_agentic_stats` with
`summary_stats(..., empty_ok=True)` exactly as in Task 1 Step 6.
Remove the now-unused `Any` import only if it has no other use in the file. Update the
module docstring references from `srl/workload/agentic.py` to
`srl/workload/agentic/source.py`.

- [ ] **Step 4: Fix `agentic/fit.py` imports**

Change the import block to:

```python
from .source import AgenticGroup, AgenticTrajectory, ToolTurn
from .trace import group_from_dict, group_to_dict
from ..fit_core import (
    AxisMode,
    ContinuousFit,
    capped_fraction,
    fit_continuous_family,
    round_length,
    sample_continuous_family,
)
```

Delete `_trajectory_from_dict` and `_group_from_dict`. Use `group_to_dict` in `to_dict`
and `group_from_dict` in `from_dict`. Delete the `from .agentic import ...` and
`from .fit import ...` blocks. Update the module docstring references from
`srl/workload/agentic.py` to `srl/workload/agentic/source.py`.

- [ ] **Step 5: Update the callers**

In `srl/cli/main.py`:

```python
from ..workload.agentic import AgenticWorkload, read_agentic_trace
from ..workload.agentic.fit import AgenticWorkloadFit
```

In `tests/test_workload_agentic_fit.py`:

```python
from srl.workload.agentic.fit import AgenticWorkloadFit, _AxisFit, _fit_axis, _sample_axis
```

In `tests/test_workload_agentic_trace.py`:

```python
from srl.workload.agentic.collect import compute_agentic_stats, parse_batch_rollout
```

The remaining `from srl.workload.agentic import ...` imports keep working through the
package `__init__`.

Finally, replace `srl/workload/__init__.py` with the source-facing public API:

```python
"""Workload sources for the simulator."""

from .agentic import (
    AgenticGroup,
    AgenticTrajectory,
    AgenticWorkload,
    ToolTurn,
    read_agentic_trace,
    write_agentic_trace,
)
from .distributions import bimodal, fixed, lognormal, normal, powerlaw, uniform
from .grouped import GroupedWorkload
from .trace import RequestGroup, read_group_trace, write_group_trace

__all__ = [
    "AgenticGroup",
    "AgenticTrajectory",
    "AgenticWorkload",
    "GroupedWorkload",
    "RequestGroup",
    "ToolTurn",
    "bimodal",
    "fixed",
    "lognormal",
    "normal",
    "powerlaw",
    "read_agentic_trace",
    "read_group_trace",
    "uniform",
    "write_agentic_trace",
    "write_group_trace",
]
```

- [ ] **Step 6: Run the agentic, simulator, and telemetry tests**

```bash
pytest tests/test_workload_agentic.py tests/test_workload_agentic_fit.py \
    tests/test_workload_agentic_trace.py tests/test_agentic_simulator.py \
    tests/test_psrl_log.py tests/test_config.py tests/test_e2e.py -q
```

Expected: all passed.

- [ ] **Step 7: Commit**

```bash
git add srl/workload/agentic srl/workload/agentic.py srl/workload/agentic_trace.py \
    srl/workload/agentic_fit.py srl/workload/__init__.py srl/cli/main.py \
    tests/test_workload_agentic_fit.py tests/test_workload_agentic_trace.py
git commit -m "refactor(workload): group the agentic source, trace, collection, and fit"
```

---

### Task 6: The `collect/` subpackage and the shared vLLM server

**Files:**
- Create: `srl/_vllm_server.py`
- Create: `srl/workload/collect/__init__.py`
- Move: `srl/workload/inference.py` to `srl/workload/collect/vllm.py`
- Move: `srl/workload/sharding.py` to `srl/workload/collect/sharding.py`
- Modify: `srl/cli/workload.py:13,41,57,65,72`
- Modify: `srl/cli/main.py:55`
- Modify: `tests/test_workload_group_driver.py`, `tests/test_workload_group_collection.py`,
  `tests/test_workload_sharding.py`

**Interfaces:**
- Consumes: `srl.workload.trace`.
- Produces: `srl._vllm_server.VLLMServer`, `srl.workload.collect.vllm.collect_group_trace`,
  and the existing `srl.workload.collect.sharding` functions.

- [ ] **Step 1: Move the modules**

```bash
mkdir -p srl/workload/collect
git mv srl/workload/inference.py srl/workload/collect/vllm.py
git mv srl/workload/sharding.py srl/workload/collect/sharding.py
```

- [ ] **Step 2: Extract `VLLMServer`**

Create `srl/_vllm_server.py` with the `_VLLMServer` class from `inference.py:94-186`,
renamed to `VLLMServer`, plus its two module constants:

```python
"""Lifecycle management for one `vllm serve` subprocess."""

from __future__ import annotations

import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ._logging import srl_logger

_POLL_INTERVAL_S = 2.0
_TERMINATE_TIMEOUT_S = 30.0


class VLLMServer:
    """Manages the lifecycle of one `vllm serve` subprocess."""

    def __init__(
        self,
        model_path: str,
        port: int,
        tp: int,
        extra_serve_args: dict[str, Any],
        ready_timeout: int,
        log_path: Path,
        gpu: int | None = None,
    ):
        self.model_path = model_path
        self.port = port
        self.tp = tp
        self.extra_serve_args = extra_serve_args
        self.ready_timeout = ready_timeout
        self.log_path = log_path
        self.gpu = gpu
        self.process: subprocess.Popen[bytes] | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _command(self) -> list[str]:
        command = [
            "vllm",
            "serve",
            self.model_path,
            "--port",
            str(self.port),
            "--tensor-parallel-size",
            str(self.tp),
        ]
        for key, value in self.extra_serve_args.items():
            option = f"--{str(key).replace('_', '-')}"
            if isinstance(value, bool):
                if value:
                    command.append(option)
                continue
            command.extend((option, str(value)))
        return command

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.ready_timeout
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            assert self.process is not None, "vLLM server process was not started."
            return_code = self.process.poll()
            if return_code is not None:
                raise RuntimeError(
                    f"vLLM server exited early with code {return_code}. See log at "
                    f"{self.log_path}."
                )
            try:
                with urllib.request.urlopen(health_url, timeout=5):  # noqa: S310
                    srl_logger.info(f"vLLM server is ready at {self.base_url!r}.")
                    return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(_POLL_INTERVAL_S)
        raise TimeoutError(
            f"vLLM server did not become ready within {self.ready_timeout}s."
        )

    def __enter__(self) -> "VLLMServer":
        command = self._command()
        srl_logger.info(f"Launching vLLM server: {' '.join(command)}")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = self.log_path.open("w", encoding="utf-8")
        env = None
        if self.gpu is not None:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(self.gpu)}
        self.process = subprocess.Popen(
            command,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=env,
        )
        self._log_handle = log_handle
        self._wait_until_ready()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self.process is None:
            return
        srl_logger.info("Shutting down vLLM server...")
        self.process.terminate()
        try:
            self.process.wait(timeout=_TERMINATE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            srl_logger.warning("vLLM server did not exit in time, killing it.")
            self.process.kill()
            self.process.wait()
        self._log_handle.close()
```

In `srl/workload/collect/vllm.py`:

- Remove `import os`, `import subprocess`, `import time`, `urllib.error`, `urllib.request`.
- Remove `_POLL_INTERVAL_S`, `_TERMINATE_TIMEOUT_S`, and the old class.
- Add `from ..._vllm_server import VLLMServer`.
- Rename the `_VLLMServer(...)` use in `collect_group_trace` to `VLLMServer(...)`.
- Change `from .trace import RequestGroup, write_group_trace` to
  `from ..trace import RequestGroup, write_group_trace`.
- Change `from .._logging import srl_logger` to `from ..._logging import srl_logger`.
- Keep `from .sharding import shard_indices` unchanged.

Create `srl/workload/collect/__init__.py`:

```python
"""Collection of workload traces from real engines."""
```

- [ ] **Step 3: Update the CLI and tests**

In `srl/cli/workload.py`, replace every `..workload.inference` with
`..workload.collect.vllm` and every `..workload.sharding` with
`..workload.collect.sharding`.

In `srl/cli/main.py`:

```python
from ..workload.collect.sharding import read_trace_header
```

In `tests/test_workload_group_driver.py`, replace the three lazy
`from srl.workload.inference import collect_group_trace` imports and the module-level one
with `srl.workload.collect.vllm`; replace `srl.workload.sharding` with
`srl.workload.collect.sharding`.

In `tests/test_workload_group_collection.py`:

```python
from srl.workload.collect.vllm import build_completion_payload, parse_group_response
```

In `tests/test_workload_sharding.py`:

```python
from srl.workload.collect.sharding import (...)
```

- [ ] **Step 4: Run the collection and CLI tests**

```bash
pytest tests/test_workload_group_driver.py tests/test_workload_group_collection.py \
    tests/test_workload_sharding.py tests/test_workload_grouped.py -q
```

Expected: all passed.

- [ ] **Step 5: Verify the simulator CLI stays torch-free**

```bash
python -c "import sys, srl.cli.main; assert 'torch' not in sys.modules, 'torch imported'"
```

Expected: exit 0.

- [ ] **Step 6: Commit**

```bash
git add srl/_vllm_server.py srl/workload/collect srl/cli/workload.py srl/cli/main.py \
    tests/test_workload_group_driver.py tests/test_workload_group_collection.py \
    tests/test_workload_sharding.py
git commit -m "refactor(workload): group real-engine collection and share the vLLM server"
```

---

### Task 7: Move the prefix-cache probe under the vLLM adapter

**Files:**
- Create: `srl/profiler/adapters/vllm/prefix_cache/__init__.py`
- Move: `srl/workload/prefix_probe.py` to
  `srl/profiler/adapters/vllm/prefix_cache/counters.py`
- Move: `srl/workload/prefix_probe_run.py` to
  `srl/profiler/adapters/vllm/prefix_cache/probe.py`
- Move: `tests/test_prefix_probe.py` to `tests/test_prefix_cache.py`
- Modify: `examples/profile/vllm/prefix_cache_probe.sh:23`
- Modify: `tests/test_kv_scenarios.py` docstring

**Interfaces:**
- Consumes: `srl._vllm_server.VLLMServer` from Task 6.
- Produces: `srl.profiler.adapters.vllm.prefix_cache.counters` and
  `srl.profiler.adapters.vllm.prefix_cache.probe`.

- [ ] **Step 1: Move the files**

```bash
mkdir -p srl/profiler/adapters/vllm/prefix_cache
git mv srl/workload/prefix_probe.py srl/profiler/adapters/vllm/prefix_cache/counters.py
git mv srl/workload/prefix_probe_run.py srl/profiler/adapters/vllm/prefix_cache/probe.py
git mv tests/test_prefix_probe.py tests/test_prefix_cache.py
```

Create `srl/profiler/adapters/vllm/prefix_cache/__init__.py`:

```python
"""Prefix-cache conformance probe for the simulated KV block pool."""
```

- [ ] **Step 2: Fix `probe.py` imports**

Replace:

```python
from .._logging import setup_logging, srl_logger
from .inference import _VLLMServer
from .prefix_probe import PrefixCacheCounters, read_prefix_cache_counters
```

with:

```python
from srl._logging import setup_logging, srl_logger
from srl._vllm_server import VLLMServer

from .counters import PrefixCacheCounters, read_prefix_cache_counters
```

Replace the one `_VLLMServer(` construction with `VLLMServer(`.

- [ ] **Step 3: Update the test and the harness**

In `tests/test_prefix_cache.py`:

```python
from srl.profiler.adapters.vllm.prefix_cache.counters import (
    PrefixCacheCounters,
    parse_prefix_cache_counters,
)
```

In `examples/profile/vllm/prefix_cache_probe.sh`, change:

```bash
python -m srl.workload.prefix_probe_run \
```

to:

```bash
python -m srl.profiler.adapters.vllm.prefix_cache.probe \
```

In `tests/test_kv_scenarios.py`, update the docstring reference from
`srl/workload/prefix_probe_run.py` to
`srl/profiler/adapters/vllm/prefix_cache/probe.py`.

- [ ] **Step 4: Run the probe import and unit tests**

```bash
pytest tests/test_prefix_cache.py tests/test_kv_scenarios.py -q
python -m srl.profiler.adapters.vllm.prefix_cache.probe --help
```

Expected: tests pass, and `--help` prints the four arguments without starting a server.

- [ ] **Step 5: Commit**

```bash
git add srl/profiler/adapters/vllm/prefix_cache tests/test_prefix_cache.py \
    examples/profile/vllm/prefix_cache_probe.sh tests/test_kv_scenarios.py
git commit -m "refactor(profiler): move the prefix-cache probe under the vLLM adapter"
```

---

### Task 8: Move both search spaces under their adapters and pin the import boundary

**Files:**
- Move: `srl/profiler/search_space.py` to `srl/profiler/adapters/megatron/search_space.py`
- Move: `srl/profiler/fsdp_search_space.py` to `srl/profiler/adapters/fsdp/search_space.py`
- Modify: `srl/profiler/adapters/megatron/{collect,execute,prepare}.py`
- Modify: `srl/profiler/adapters/fsdp/{collect,execute,prepare}.py`
- Modify: `srl/profiler/adapters/megatron/__init__.py`
- Modify: `srl/profiler/adapters/fsdp/__init__.py`
- Modify: `srl/profiler/__init__.py`
- Modify: `srl/cli/profile.py:42-49`
- Create: `tests/test_profiler_import_boundaries.py`
- Modify: `tests/test_fsdp_prepare.py`, `tests/test_fsdp_collect.py`,
  `tests/test_fsdp_search_space.py`, `tests/test_hf_model.py`,
  `tests/test_megatron_launch.py`, `tests/test_profile_adapters.py`,
  `tests/test_profiling_cli.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: `srl.profiler.adapters.megatron` exports `ModelConstraints`,
  `TrainingCandidate`, `enumerate_training_candidates`.
  `srl.profiler.adapters.fsdp` exports `FsdpCandidate`, `enumerate_fsdp_candidates`.
  `srl.profiler` no longer exports the training-search names.

- [ ] **Step 1: Move the modules and fix their internal imports**

```bash
git mv srl/profiler/search_space.py srl/profiler/adapters/megatron/search_space.py
git mv srl/profiler/fsdp_search_space.py srl/profiler/adapters/fsdp/search_space.py
```

In both moved files, change `from .schema import ...` to `from ...schema import ...`.

In `srl/profiler/adapters/megatron/{collect,execute,prepare}.py`, change
`from ...search_space import TrainingCandidate` to `from .search_space import TrainingCandidate`.

In `srl/profiler/adapters/fsdp/{collect,execute,prepare}.py`, change
`from ...fsdp_search_space import FsdpCandidate` to `from .search_space import FsdpCandidate`.

- [ ] **Step 2: Export the moved names from their adapters**

In `srl/profiler/adapters/megatron/__init__.py`, add:

```python
from .search_space import (
    ModelConstraints,
    TrainingCandidate,
    enumerate_training_candidates,
)
```

and add the three names to `__all__`.

In `srl/profiler/adapters/fsdp/__init__.py`, add:

```python
from .search_space import FsdpCandidate, enumerate_fsdp_candidates
```

and add the two names to `__all__`.

- [ ] **Step 3: Remove the training-search names from the profiler root**

In `srl/profiler/__init__.py`, delete:

```python
from .search_space import (
    ModelConstraints,
    TrainingCandidate,
    enumerate_training_candidates,
)
```

and delete `"ModelConstraints"`, `"TrainingCandidate"`, and
`"enumerate_training_candidates"` from `__all__`. Nothing else in that file changes.

- [ ] **Step 4: Update the profile CLI**

In `srl/cli/profile.py`:

```python
from ..profiler.adapters.fsdp.search_space import enumerate_fsdp_candidates
from ..profiler.adapters.megatron.search_space import (
    ModelConstraints,
    TrainingCandidate,
    enumerate_training_candidates,
)
```

- [ ] **Step 5: Update the tests**

Replace `srl.profiler.fsdp_search_space` with
`srl.profiler.adapters.fsdp.search_space` in `tests/test_fsdp_prepare.py`,
`tests/test_fsdp_collect.py`, and `tests/test_fsdp_search_space.py`.

Replace `srl.profiler.search_space` with `srl.profiler.adapters.megatron.search_space` in
`tests/test_hf_model.py`, `tests/test_megatron_launch.py`,
`tests/test_profile_adapters.py`, and `tests/test_profiling_cli.py`.

- [ ] **Step 6: Write the import-boundary test**

Create `tests/test_profiler_import_boundaries.py`:

```python
"""The profiler's light import boundary.

`srl.cost.training` imports `srl.profiler.schema`, which executes
`srl/profiler/__init__.py`. That package must not reach `adapters/`, whose FSDP adapter
imports torch at module scope. `srl.cli.main` imports the KV capacity probe at module
scope, so it must stay torch-free as well.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

_HEAVY_ROOTS = ("torch", "vllm", "transformer_engine", "flashinfer")


def _assert_light_import(module: str) -> None:
    code = (
        f"import {module}, sys\n"
        f"loaded = sorted(m for m in sys.modules if m.split('.')[0] in {_HEAVY_ROOTS!r})\n"
        f"assert not loaded, '{module} pulled in ' + ', '.join(loaded)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("module", ["srl.profiler", "srl.cli.main"])
def test_the_light_import_paths_stay_torch_free(module: str):
    _assert_light_import(module)


def test_the_profiler_root_no_longer_exports_training_search():
    import srl.profiler as profiler

    for gone in ("ModelConstraints", "TrainingCandidate", "enumerate_training_candidates"):
        assert not hasattr(profiler, gone), f"{gone} should live under adapters.megatron."
```

- [ ] **Step 7: Run the profiler tests and the boundary test**

```bash
pytest tests/test_profiler_import_boundaries.py tests/test_fsdp_prepare.py \
    tests/test_fsdp_collect.py tests/test_fsdp_search_space.py tests/test_hf_model.py \
    tests/test_megatron_launch.py tests/test_profile_adapters.py \
    tests/test_profiling_cli.py -q
```

Expected: all passed.

- [ ] **Step 8: Commit**

```bash
git add srl/profiler/adapters srl/profiler/__init__.py srl/cli/profile.py \
    tests/test_profiler_import_boundaries.py tests/test_fsdp_prepare.py \
    tests/test_fsdp_collect.py tests/test_fsdp_search_space.py tests/test_hf_model.py \
    tests/test_megatron_launch.py tests/test_profile_adapters.py tests/test_profiling_cli.py
git commit -m "refactor(profiler): colocate each search space with its adapter"
```

---

### Task 9: Documentation and full verification

**Files:**
- Modify: `.claude/codebase-map.md`
- Modify: `docs/development/architecture.md`
- Modify: `docs/development/adapters-and-cost-models.md`
- Modify: `docs/pipeline/workload/index.md`
- Modify: `docs/pipeline/workload/trace-collection.md`
- Modify: `docs/development/testing.md`
- Modify: `srl/workload/fit.py`
- Modify: `srl/simulator/config.py`
- Modify: `srl/config/schema.py`
- Modify: `srl/config/defaults/workload/agentic_trace.yaml`
- Modify: `srl/workload/agentic/source.py`
- Modify: `srl/workload/agentic/fit.py`
- Modify: `examples/workload/collect_joint_trace.sh`
- Modify: `tests/conftest.py`

**Interfaces:**
- Consumes: every previous task.
- Produces: documentation that matches the new tree, and a full verification.

- [ ] **Step 1: Remove the stale psrl stub**

The real `psrl.workers.ps.staleness` module is installed. `tests/conftest.py` unconditionally
shadows it with hand-built stub classes, which leaves six test files unable to collect and
fails 15 e2e tests. Replace the whole file with:

```python
"""Shared test fixtures."""
```

- [ ] **Step 2: Update the codebase map**

In `.claude/codebase-map.md`, update the workload tree and the profiler tree:

- `workload/` gains `sequence.py`, `trace_io.py`, `stats.py`, `fit_core.py`, the
  `agentic/` package, and the `collect/` package.
- `profiler/adapters/fsdp/` gains `search_space.py`.
- `profiler/adapters/megatron/` gains `search_space.py`.
- `profiler/adapters/vllm/` gains `prefix_cache/`.
- The `srl/` tree gains `_vllm_server.py`.

Also retarget these stale lines:

- `:205-206`, `:474`: the agentic search-space and profiler references.
- `:257-258`, `:432`, `:459-460`: replace the old `inference` and `sharding` names with
  `collect.vllm` and `collect.sharding`, change the `workload.agentic_fit` dependency to
  `workload.agentic.fit`/`workload.fit_core`, and add `_vllm_server.py` to the dependency
  order.

- [ ] **Step 3: Update the architecture and workload docs**

In `docs/development/architecture.md`, update the multi-turn agentic section's paths
(`:77-78` and the section body): `srl/workload/agentic.py` stays the package path, but
`agentic_fit` becomes `srl/workload/agentic/fit.py`, and the trace I/O lives in
`srl/workload/agentic/trace.py`.

In `docs/development/adapters-and-cost-models.md:27-28`, replace the old
`srl.profiler.search_space` references with the two adapter-local paths.

In `docs/pipeline/workload/index.md`, replace the sentence that names
`srl.workload.agentic_trace.parse_batch_rollout` with
`srl.workload.agentic.collect.parse_batch_rollout`.

In `docs/pipeline/workload/trace-collection.md`, replace any `srl.workload.inference` or
`srl.workload.sharding` reference with `srl.workload.collect.vllm` or
`srl.workload.collect.sharding`.

Fix the stale path references left by the moves:

- `srl/workload/fit.py:29`: point the agentic-trace reference at
  `srl/workload/agentic/source.py`.
- `srl/simulator/config.py:276`: same retarget.
- `srl/config/schema.py:133`: same retarget.
- `srl/config/defaults/workload/agentic_trace.yaml:3`: replace
  `srl.workload.agentic_trace.parse_batch_rollout` with
  `srl.workload.agentic.collect.parse_batch_rollout`.
- `srl/workload/agentic/source.py:3`: write `srl/workload/grouped.py` and
  `srl/workload/trace.py` instead of bare `grouped.py`/`trace.py`.
- `srl/workload/agentic/fit.py:3-34`: write `srl/workload/fit.py` instead of bare `fit.py`
  where the text refers to the single-turn module.
- `examples/workload/collect_joint_trace.sh:67`: replace `_VLLMServer._command` with
  `VLLMServer._command`.

- [ ] **Step 4: Update the testing doc**

In `docs/development/testing.md`, change the final table row from
`test_workload_*`, `test_prefix_probe.py` to `test_workload_*`, `test_prefix_cache.py`,
and add `test_profiler_import_boundaries.py` to the row that covers import boundaries.
Also update the sentence that names `srl/workload/prefix_probe_run.py` if it appears.

- [ ] **Step 5: Run the full suite**

```bash
pytest -q
```

Expected: all passed. If `tests/test_training_cost.py::test_fitted_training_cost_integrates_with_simulator`
still fails with a simulator livelock, confirm it fails identically on a clean export of the
branch's base commit (`dcf1874`). Record it as a pre-existing failure in the report, not a
regression from this refactor.

- [ ] **Step 6: Run ruff on every changed path**

```bash
ruff check \
  srl/workload/stats.py srl/workload/trace_io.py srl/workload/sequence.py \
  srl/workload/fit_core.py srl/workload/trace.py srl/workload/grouped.py \
  srl/workload/agentic srl/workload/collect srl/workload/fit.py \
  srl/_vllm_server.py srl/profiler/adapters/vllm/prefix_cache \
  srl/profiler/adapters/fsdp/search_space.py srl/profiler/adapters/megatron/search_space.py \
  srl/profiler/__init__.py srl/profiler/adapters/fsdp/__init__.py \
  srl/profiler/adapters/megatron/__init__.py srl/cli/main.py srl/cli/workload.py \
  srl/cli/profile.py srl/simulator/config.py srl/config/schema.py \
  tests/test_workload_stats.py tests/test_workload_trace_io.py \
  tests/test_workload_sequence.py tests/test_workload_fit_core.py \
  tests/test_workload_group_driver.py tests/test_workload_group_collection.py \
  tests/test_workload_sharding.py tests/test_prefix_cache.py \
  tests/test_kv_scenarios.py tests/test_workload_agentic_fit.py \
  tests/test_workload_agentic_trace.py tests/test_profiler_import_boundaries.py \
  tests/test_fsdp_prepare.py tests/test_fsdp_collect.py tests/test_fsdp_search_space.py \
  tests/test_hf_model.py tests/test_megatron_launch.py tests/test_profile_adapters.py \
  tests/test_profiling_cli.py
```

Expected: `All checks passed`. Repo-wide `ruff check .` has pre-existing errors in unrelated
files, so the gate is the changed paths, not the whole tree. If the moved
`srl/profiler/adapters/megatron/search_space.py` still carries its pre-existing E501 docstring
line, wrap that line. It is a docstring-only edit and keeps the scoped gate honest.

- [ ] **Step 7: Run the import smoke tests**

```bash
python -c "import srl.workload, srl.workload.agentic"
python -c "import srl.profiler.adapters.vllm.prefix_cache.counters"
python -c "import sys, srl.profiler; assert 'torch' not in sys.modules"
python -c "import sys, srl.cli.main; assert 'torch' not in sys.modules"
python -m srl.profiler.adapters.vllm.prefix_cache.probe --help
```

Expected: every command exits 0.

- [ ] **Step 8: Run the Hydra composition smoke tests**

```bash
srl --cfg job workload=agentic_trace >/dev/null
srl --cfg job workload=fitted_trace >/dev/null
srl --cfg job workload=agentic_fitted_trace >/dev/null
```

Expected: every command exits 0.

- [ ] **Step 9: Commit**

```bash
git add .claude/codebase-map.md docs/development/architecture.md \
    docs/development/adapters-and-cost-models.md \
    docs/pipeline/workload/index.md docs/pipeline/workload/trace-collection.md \
    docs/development/testing.md srl/workload/fit.py srl/simulator/config.py \
    srl/config/schema.py srl/config/defaults/workload/agentic_trace.yaml \
    srl/workload/agentic/source.py srl/workload/agentic/fit.py \
    examples/workload/collect_joint_trace.sh tests/conftest.py
git commit -m "docs: update workload and profiler paths after the restructure"
```

---

## Self-Review

**Spec coverage:**

- Shared statistics: Task 1.
- Shared trace envelope and serialization: Task 2.
- Composition-based grouped sequence: Task 3.
- Public fit core: Task 4.
- Agentic subpackage: Task 5.
- Collection subpackage and shared vLLM server: Task 6.
- Prefix-cache probe under the vLLM adapter: Task 7.
- Search spaces under FSDP and Megatron adapters, profiler root API trimmed:
  Task 8.
- Import-boundary regression tests: Tasks 6 and 8.
- Documentation updates: Task 9.
- Behaviour, artifact format, config names, and CLI flags unchanged: enforced by the
  existing tests in every task and by the verification in Task 9.

**Placeholder scan:** No `TBD`, `TODO`, "implement later", or "similar to Task N" steps.
Every new module has its complete code. Every moved definition is named by its old symbol
and its new symbol, and every rename is listed.

**Type consistency:** `GroupedSequence(groups, *, payload_attr, unit_noun, owner_label)`
is used identically in Tasks 3 and 5. `ContinuousFit`, `fit_continuous_family`,
`sample_continuous_family`, `capped_fraction`, and `round_length` are the names used in
Tasks 4 and 5. `VLLMServer` is the single name in Task 6 and Task 7. `group_to_dict`,
`group_from_dict`, `trajectory_to_dict`, and `read_agentic_trace` are defined in Task 2
and reused in Task 5.
