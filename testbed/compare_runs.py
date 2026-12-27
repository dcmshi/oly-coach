"""Compare two folders of runs of the same clips, such as before and after a change of detector.

    uv run python testbed/compare_runs.py runs/before runs/after

Clips are matched by their folder relative to each root, reps by their order. Prints how many
clips changed lift type, rep count or scale source; how far events and peak speeds moved; which
findings only one side has; and the reps that changed most, which are the ones to look at on
the keyframe sheets. It says what changed, not which side is right.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def load(root: Path) -> dict[str, dict[str, Any]]:
    return {p.parent.relative_to(root).as_posix(): json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(root.rglob("analysis.json"))}  # fmt: skip


def compare(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]]) -> dict[str, Any]:
    clips, reps = [], []
    only_a: Counter[str] = Counter()
    only_b: Counter[str] = Counter()
    for run in sorted(set(a) & set(b)):
        x, y = a[run], b[run]
        clips.append({"run": run, "lift": (x.get("lift"), y.get("lift")), "reps": (len(x["reps"]), len(y["reps"])),
                      "failed": (sum(bool(r.get("failed")) for r in x["reps"]), sum(bool(r.get("failed")) for r in y["reps"])),
                      "scale": (x.get("scale_source"), y.get("scale_source")),
                      "m_per_px": (x.get("m_per_px"), y.get("m_per_px"))})  # fmt: skip
        if x.get("lift") != y.get("lift") or len(x["reps"]) != len(y["reps"]):
            continue
        for p, q in zip(x["reps"], y["reps"], strict=True):
            shifts = {k: q["events"][k] - p["events"][k] for k in p["events"]
                      if k in q["events"] and p["events"][k] is not None and q["events"][k] is not None}  # fmt: skip
            va, vb = p["metrics"].get("peak_velocity_mps"), q["metrics"].get("peak_velocity_mps")
            ca, cb = Counter(f["code"] for f in p["findings"]), Counter(f["code"] for f in q["findings"])
            only_a += ca - cb
            only_b += cb - ca
            reps.append({"run": run, "rep": p["index"], "lift": x.get("lift"), "shifts": shifts,
                         "speed": (va, vb), "only_a": sorted((ca - cb).elements()), "only_b": sorted((cb - ca).elements())})  # fmt: skip
    return {"clips": clips, "reps": reps, "only_a": only_a, "only_b": only_b,
            "missing_a": sorted(set(b) - set(a)), "missing_b": sorted(set(a) - set(b))}  # fmt: skip


def to_text(c: dict[str, Any], top: int = 12, frames: int = 3, speed: float = 0.15) -> str:
    clips, reps = c["clips"], c["reps"]
    lines = [f"{len(clips)} clips in both"
             + "".join(f", {len(c[k])} only in the {side}" for k, side in (("missing_b", "first"), ("missing_a", "second")) if c[k])]  # fmt: skip
    for key, name in (("lift", "lift type"), ("reps", "rep count"), ("failed", "failed attempts"), ("scale", "scale source")):
        off = [r for r in clips if r[key][0] != r[key][1]]
        lines.append(f"{name} differs: {len(off)}")
        lines += [f"  {r['run']}: {r[key][0]} -> {r[key][1]}" for r in off[:top]]
    ratio = [r["m_per_px"][1] / r["m_per_px"][0] for r in clips if r["m_per_px"][0] and r["m_per_px"][1]]
    if ratio:
        lines.append(f"scale, second over first: median {np.median(ratio):.3f}, from {min(ratio):.3f} to {max(ratio):.3f}")

    lines += ["", f"{len(reps)} reps matched (clips with the same lift type and rep count)"]
    shifts = [abs(s) for r in reps for s in r["shifts"].values()]
    if shifts:
        lines.append(f"events: {len(shifts)}, moved at all {sum(s > 0 for s in shifts)}, by more than {frames} frames "
                     f"{sum(s > frames for s in shifts)}, largest {max(shifts)}")  # fmt: skip
    dv = [(r["speed"][1] - r["speed"][0], r) for r in reps if r["speed"][0] is not None and r["speed"][1] is not None]
    if dv:
        d = np.array([x for x, _ in dv])
        lines.append(f"peak speed, second minus first: median {np.median(d):+.3f} m/s, median size {np.median(np.abs(d)):.3f}, "
                     f"more than {speed} m/s in {int((np.abs(d) > speed).sum())} reps")  # fmt: skip
    lines += ["", f"findings only in the first: {sum(c['only_a'].values())}, only in the second: {sum(c['only_b'].values())}"]
    for code in sorted(set(c["only_a"]) | set(c["only_b"]), key=lambda k: -(c["only_a"][k] + c["only_b"][k]))[:top]:
        lines.append(f"  {code}: {c['only_a'][code]} only first, {c['only_b'][code]} only second")

    worst = sorted(dv, key=lambda t: -abs(t[0]))[:top]
    if worst:
        lines += ["", "largest speed changes:"]
        lines += [f"  {r['run']} rep {r['rep']}: {r['speed'][0]:.2f} -> {r['speed'][1]:.2f} m/s" for _, r in worst]
    moved = sorted((r for r in reps if r["shifts"]), key=lambda r: -max(abs(s) for s in r["shifts"].values()))[:top]
    moved = [r for r in moved if max(abs(s) for s in r["shifts"].values()) > frames]
    if moved:
        lines += ["", "largest event shifts (frames):"]
        lines += [f"  {r['run']} rep {r['rep']}: " + ", ".join(f"{k} {s:+d}" for k, s in r["shifts"].items() if abs(s) > frames)
                  for r in moved]  # fmt: skip
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("first", type=Path, help="folder of run folders")
    ap.add_argument("second", type=Path, help="the same clips, run another way")
    ap.add_argument("--top", type=int, default=12, help="how many of the largest changes to list")
    ap.add_argument("--json", type=Path, help="also write every rep's changes here")
    args = ap.parse_args(argv)
    a, b = load(args.first), load(args.second)
    if not set(a) & set(b):
        print("no clip is in both folders")
        return 1
    c = compare(a, b)
    print(to_text(c, top=args.top))
    if args.json:
        args.json.write_text(json.dumps({"clips": c["clips"], "reps": c["reps"]}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
