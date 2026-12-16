"""The reviewer's code review document: eight items, each pass, fail or n/a with a location, and one verdict."""

from __future__ import annotations

from typing import Any

ITEMS = ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8")
ITEM_VERDICTS = ("pass", "fail", "n/a")
VERDICTS = ("pass", "revise")


def problems(review: Any) -> list[str]:
    """
    Return every reason `review` is not a usable `review.json`.

    A failed item names a `path:line`, and any failed item makes the verdict `revise`.

    Args:
        review (Any): The parsed `review.json`, `{"items": {"R1": {"verdict", "where", "note"}, ...}, "verdict"}`.

    Returns:
        list[str]: One sentence per problem, empty when there is none.
    """
    if not isinstance(review, dict) or set(review) != {"items", "verdict"} or not isinstance(review["items"], dict):
        return ["A review is an object holding items and a verdict."]
    found = []
    missing = [item for item in ITEMS if item not in review["items"]]
    extra = sorted(set(review["items"]) - set(ITEMS))
    if missing or extra:
        found.append(f"A review covers exactly {list(ITEMS)}, missing {missing}, extra {extra}.")
    failed = []
    for item in ITEMS:
        entry = review["items"].get(item)
        if entry is None:
            continue
        if not isinstance(entry, dict) or set(entry) != {"verdict", "where", "note"}:
            found.append(f"{item} must hold a verdict, where and a note.")
            continue
        if entry["verdict"] not in ITEM_VERDICTS:
            found.append(f"{item} has the verdict {entry['verdict']!r}, not one of {ITEM_VERDICTS}.")
        if entry["verdict"] == "fail":
            failed.append(item)
            if not (isinstance(entry["where"], str) and ":" in entry["where"]):
                found.append(f"{item} failed and needs a path:line.")
    if review["verdict"] not in VERDICTS:
        found.append(f"The verdict is {review['verdict']!r}, not one of {VERDICTS}.")
    elif (review["verdict"] == "revise") != bool(failed):
        found.append(f"The verdict must be revise exactly when an item failed, and {failed or 'none'} failed.")
    return found
