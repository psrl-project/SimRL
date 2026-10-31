"""Plot the blog's Part III workload figure: prompt/response length histograms.

Reads the joint group trace used by every Part III experiment
(`qwen3_8b_dapo_38912_tp1/joint.jsonl`) directly, rather than its cached
`_meta` summary line, so the figure is regenerated from the trace data itself.

Usage:
    python plot_workload_histogram.py [--trace PATH] [--out PATH.svg]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_PROMPT_COLOR = "steelblue"
_RESPONSE_COLOR = "seagreen"
_MEAN_COLOR = "crimson"
_P95_COLOR = "darkorange"
_CAP_COLOR = "black"
_N_BINS = 20


def load_trace(path: Path) -> tuple[list[int], list[int], int]:
    """Read group records, skipping the `_meta` header line.

    Returns:
        (prompt_lens, response_lens, max_output_tokens)
    """
    prompt_lens: list[int] = []
    response_lens: list[int] = []
    max_output_tokens = 0
    with path.open() as f:
        for line in f:
            record = json.loads(line)
            if record.get("_meta"):
                max_output_tokens = int(record.get("max_output_tokens", 0))
                continue
            prompt_lens.append(int(record["prompt_len"]))
            response_lens.extend(int(x) for x in record["output_lens"])
    return prompt_lens, response_lens, max_output_tokens


def _panel(ax, values: list[int], color: str, title: str, cap: int | None) -> None:
    arr = np.asarray(values, dtype=float)
    mean = arr.mean()
    p95 = np.percentile(arr, 95)
    ax.hist(arr, bins=_N_BINS, color=color, edgecolor="white", linewidth=0.5)
    ax.axvline(mean, color=_MEAN_COLOR, linestyle="--", linewidth=1.8, label="mean")
    ax.axvline(p95, color=_P95_COLOR, linestyle=":", linewidth=1.8, label="p95")
    if cap:
        ax.axvline(cap, color=_CAP_COLOR, linestyle="-", linewidth=1.2, label=f"cap {cap}")
    ax.set_title(title)
    ax.set_xlabel("tokens")
    ax.set_ylabel("count")
    ax.legend()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "/apdcephfs_zwfy/share_303760348/lhy/blog_figures/blog_exp/workload/length_histograms.svg"
        ),
    )
    args = parser.parse_args()

    prompt_lens, response_lens, max_output_tokens = load_trace(args.trace)
    n_groups = len(prompt_lens)
    group_size = len(response_lens) // n_groups

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Qwen3-8B DAPO workload ({args.trace.parent.name}), "
        f"{n_groups} groups x {group_size} = {len(response_lens)} responses"
    )
    _panel(axes[0], prompt_lens, _PROMPT_COLOR, f"Prompt length (n={n_groups} groups)", cap=None)
    _panel(
        axes[1],
        response_lens,
        _RESPONSE_COLOR,
        f"Response length (n={len(response_lens)} trajectories)",
        cap=max_output_tokens,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, format="svg", bbox_inches="tight")
    plt.close(fig)

    truncated = sum(1 for x in response_lens if x >= max_output_tokens) / len(response_lens)
    print(f"Wrote {args.out}")
    print(f"  prompt:   mean={np.mean(prompt_lens):.2f} median={np.median(prompt_lens):.1f} "
          f"p95={np.percentile(prompt_lens, 95):.2f} min={min(prompt_lens)} max={max(prompt_lens)}")
    print(f"  response: mean={np.mean(response_lens):.2f} median={np.median(response_lens):.1f} "
          f"p95={np.percentile(response_lens, 95):.2f} min={min(response_lens)} max={max(response_lens)} "
          f"truncated_fraction={truncated:.4f}")


if __name__ == "__main__":
    main()
