"""Render every keyframe from the replay traces and write the manifest.

Refuses to draw from a trace whose replay did not pass: `verify()` must have
found no problem, the instrumented run must match the plain native run, and the
native run must match the C++ backend. A keyframe of a run nobody can reproduce
on both engines is not one to publish.

`python replay_stages.py` records `traces/stage-*.json`. `python render_demo.py`
reads them and writes the PNG and SVG frames and `manifest.json` into
`docs/_static/img/replay/`.
"""
from __future__ import annotations

import json
import sys

sys.dont_write_bytecode = True

import anim_common as A  # noqa: E402
import anim_fleet  # noqa: E402
import anim_fleet_story  # noqa: E402
import anim_stage1  # noqa: E402
import common  # noqa: E402


def stage_summary(trace):
    meta = trace["meta"]
    got = meta["checks"]["got"]
    return {
        "title": meta["title"],
        "simrl_commit": meta["simrl_commit"],
        "simulator_py_sha256": meta["simulator_py_sha256"],
        "config": meta["config"],
        "span": meta["sim_time"],
        "versions_done": meta["versions_done"],
        "consumed": meta["consumed"],
        "train_timestamps": meta["train_timestamps"],
        "preemptions": got["preemptions"],
        "prefix_hit_tokens": got["prefix_hit_tokens"],
        "parks": got["parks"],
        "tool_returns": got["tool_returns"],
        "fingerprints": meta["fingerprints"],
        "tracing_is_invisible": meta["tracing_is_invisible"],
        "backends_agree": meta["backends_agree"],
        "trace": f"docs/figures/replay/traces/stage-{meta['stage']}.json",
        "records": len(trace["records"]),
    }


def drop_stale(name, count):
    """Delete keyframes numbered past `count`, left by an earlier, longer story."""
    for path in common.DEMO.glob(f"{name}-k*.*"):
        n = path.stem.rsplit("-k", 1)[1]
        if n.isdigit() and int(n) > count:
            path.unlink()


def main():
    manifest = {"simrl_commit": common.COMMIT, "canvas_width_px": A.W,
                "png_scale": A.SlideCanvas.PNG_SCALE, "stages": {}}
    for stage in (1, 2, 3, 4):
        trace = A.load(stage)
        meta = trace["meta"]
        assert meta["simrl_commit"] == common.COMMIT, meta["simrl_commit"]
        assert not meta["checks"]["problems"], meta["checks"]["problems"]
        assert meta["tracing_is_invisible"], f"stage {stage}: tracing changed the run"
        assert meta["backends_agree"], f"stage {stage}: native and cpp disagree"
        if stage == 1:
            entries = anim_stage1.render(trace)
        elif stage == 2:
            entries = anim_fleet_story.render(trace)
            drop_stale(anim_fleet_story.NAME, len(entries))
        else:
            entries = anim_fleet.render(stage, trace)
            name = anim_fleet.NAMES[stage]
            drop_stale(name, len(entries))
        summary = stage_summary(trace)
        summary["keyframes"] = [
            {"file": e["file"], "svg": e["svg"], "trace_index": e["record"],
             "trace_op": e["op"], "clock": e["clock"], "caption": e["caption"]}
            for e in entries
        ]
        manifest["stages"][str(stage)] = summary
        for e in entries:
            print(f"stage {stage}  {e['file']:<16} record {e['record']:>3}  t = {A.num(e['clock'])}")
    out = common.DEMO / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
