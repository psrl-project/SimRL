"""Compare two briefs. Pairing is by window position and by instance rank, never by wall-clock
time or instance id, so a sim run and a real run of different lengths and instance counts are
still comparable. Neither side says why a number differs.
"""

from __future__ import annotations

from collections import defaultdict


def _relative(a: float, b: float) -> float | None:
    if a == 0 and b == 0:
        return 0.0
    if a == 0:
        return None
    return (b - a) / a


def _run_diff(a: dict, b: dict) -> dict:
    keys = (set(a) & set(b)) - {"level"}
    return {
        key: {
            "a": a[key],
            "b": b[key],
            "relative": _relative(a[key], b[key]) if isinstance(a[key], (int, float)) else None,
        }
        for key in keys
    }


def _band_time(segments: list[dict]) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for seg in segments:
        out[seg["label"]] += seg["t1"] - seg["t0"]
    return dict(out)


def _diff_band_time(a_segments: list[dict], b_segments: list[dict]) -> dict:
    a_time, b_time = _band_time(a_segments), _band_time(b_segments)
    labels = set(a_time) | set(b_time)
    return {
        label: {
            "a": a_time.get(label, 0.0),
            "b": b_time.get(label, 0.0),
            "relative": _relative(a_time.get(label, 0.0), b_time.get(label, 0.0)),
        }
        for label in labels
    }


def _band_numbers(segments: list[dict]) -> dict[str, dict[str, float]]:
    """Duration-weighted mean of every numeric field, per band label. This is "the segment means"."""
    totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    widths: dict[str, float] = defaultdict(float)
    for seg in segments:
        width = seg["t1"] - seg["t0"]
        widths[seg["label"]] += width
        for key, value in seg["numbers"].items():
            if isinstance(value, (int, float)):
                totals[seg["label"]][key] += value * width
    return {
        label: {key: (total / widths[label] if widths[label] else 0.0) for key, total in fields.items()}
        for label, fields in totals.items()
    }


def _diff_band_numbers(a_segments: list[dict], b_segments: list[dict]) -> dict:
    a_means, b_means = _band_numbers(a_segments), _band_numbers(b_segments)
    out = {}
    for label in set(a_means) | set(b_means):
        a_fields, b_fields = a_means.get(label, {}), b_means.get(label, {})
        out[label] = {
            key: {"a": a_fields[key], "b": b_fields[key], "relative": _relative(a_fields[key], b_fields[key])}
            for key in set(a_fields) & set(b_fields)
        }
    return out


def _diff_bins(a_bins: list[dict], b_bins: list[dict]) -> list[dict]:
    out = []
    for a_bin, b_bin in zip(a_bins, b_bins):
        keys = (set(a_bin) & set(b_bin)) - {"t0", "t1"}
        out.append(
            {
                key: {"a": a_bin[key], "b": b_bin[key], "relative": _relative(a_bin[key], b_bin[key])}
                for key in keys
                if isinstance(a_bin.get(key), (int, float)) and isinstance(b_bin.get(key), (int, float))
            }
        )
    return out


def _flat_section_diff(a_section: dict, b_section: dict) -> dict:
    return {
        "band_time": _diff_band_time(a_section["segments"], b_section["segments"]),
        "band_numbers": _diff_band_numbers(a_section["segments"], b_section["segments"]),
        "bins": _diff_bins(a_section["bins"], b_section["bins"]),
    }


def _rank(per_instance_segments: dict[str, list[dict]], numbers_key: str) -> list[str]:
    def score(iid: str) -> float:
        segs = per_instance_segments[iid]
        return sum(seg["numbers"].get(numbers_key, 0.0) * (seg["t1"] - seg["t0"]) for seg in segs)

    return sorted(per_instance_segments, key=score, reverse=True)


def _rollout_section_diff(a_section: dict, b_section: dict) -> dict:
    a_segments, b_segments = a_section["segments"], b_section["segments"]
    if set(a_segments) == set(b_segments):
        pairs = [(iid, iid) for iid in sorted(a_segments)]
    else:
        a_rank, b_rank = _rank(a_segments, "mean_running"), _rank(b_segments, "mean_running")
        pairs = list(zip(a_rank, b_rank))
    return {
        f"{a_iid}~{b_iid}": _flat_section_diff(
            {"segments": a_segments[a_iid], "bins": a_section["bins"][a_iid]},
            {"segments": b_segments[b_iid], "bins": b_section["bins"][b_iid]},
        )
        for a_iid, b_iid in pairs
    }


def _window_diff(a_window: dict, b_window: dict) -> dict:
    sections = {}
    for name in set(a_window["sections"]) & set(b_window["sections"]):
        a_section, b_section = a_window["sections"][name], b_window["sections"][name]
        if name == "rollout":
            sections[name] = _rollout_section_diff(a_section, b_section)
        else:
            sections[name] = _flat_section_diff(a_section, b_section)
    return {"sections": sections}


def brief_diff(a: dict, b: dict) -> dict:
    """
    Compare two briefs.

    Args:
        a, b: `build_brief` output.

    Returns:
        dict: `run` (relative differences of every shared scalar `run` field), `windows` (paired by
            position, not wall time), `level_mismatch` (True when `run.level` differs and neither is
            `None`, since the level can change which engine path a sim run took).
    """
    level_mismatch = (
        a["run"]["level"] is not None and b["run"]["level"] is not None and a["run"]["level"] != b["run"]["level"]
    )
    return {
        "run": _run_diff(a["run"], b["run"]),
        "windows": [_window_diff(a_w, b_w) for a_w, b_w in zip(a["windows"], b["windows"])],
        "level_mismatch": level_mismatch,
    }
