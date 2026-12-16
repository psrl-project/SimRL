"""What a round's diff touched, by path class, and the two consequences the review half draws from it."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tier_check

ENGINE_BINARY = "srl/_engine_cpp*.so"
OTHER = "other"
"""The class of a path no glob of `proposal_scope` matches."""


def load_classes(permissions_path: Path = tier_check.PERMISSIONS) -> list[tuple[str, list[str]]]:
    """Return the path classes of `proposal_scope`, in their matching order, as `(class, globs)`."""
    entries = tier_check.load_permissions(permissions_path)["proposal_scope"]
    return [(entry["class"], list(entry["globs"])) for entry in entries]


def classify(path: str, classes: Sequence[tuple[str, list[str]]]) -> str:
    """Return the first class whose globs match `path`, or `OTHER`."""
    return next((name for name, globs in classes if tier_check.matches(path, globs)), OTHER)


def report(paths: Sequence[str], classes: Sequence[tuple[str, list[str]]]) -> dict[str, Any]:
    """
    Classify every path a round changed.

    Args:
        paths (Sequence[str]): Repository-relative paths.
        classes (Sequence[tuple[str, list[str]]]): From `load_classes`.

    Returns:
        dict: `paths` maps each path to its class, `classes` lists the classes touched, `measuring_stick` says
            whether any path is under it, and `problems` holds a sentence when engine sources and the compiled engine
            did not change together.
    """
    by_path = {path: classify(path, classes) for path in paths}
    engine = [path for path, name in by_path.items() if name == "engine"]
    binary = [path for path in engine if tier_check.matches(path, [ENGINE_BINARY])]
    sources = [path for path in engine if path not in binary]
    problems = []
    if bool(sources) != bool(binary):
        problems.append(
            "Engine sources and the compiled engine must change together, but only "
            f"{'the sources' if sources else 'the binary'} changed: {sources or binary}."
        )
    return {
        "paths": by_path,
        "classes": sorted(set(by_path.values())),
        "measuring_stick": "measuring_stick" in by_path.values(),
        "problems": problems,
    }
