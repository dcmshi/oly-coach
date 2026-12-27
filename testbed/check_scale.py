"""Check the metric scale of a folder of runs against two things the plate size does not set.

    uv run python testbed/check_scale.py runs/session --height-cm 175

1. Gravity. A bar that is dropped from overhead or from the shoulders falls at 9.81 m/s² once
   the hands are off it. The fall is fitted in pixels and converted with the run's own scale;
   a result of 1.10 g means distances and speeds from the bar track read 10% too large.
   A lifter who lowers the bar under control gives less than 1 g, so read the largest
   values, not the middle: this check can show a scale that reads too large, and only
   hints at one that reads too small.
2. The lifter's height, if given. The standing height in pixels times the run's scale should
   be the lifter's height in shoes. This compares the plate's scale with the scale at the
   lifter's depth, so it also shows a plate that is nearer the camera than the lifter is.

3. Reach, if the height is given. In a snatch or a clean and jerk the bar goes from the floor,
   where its centre is 0.225 m up, to arm's length overhead. How high that is follows from the
   lifter's height (about 1.13 of it in a snatch grip and 1.23 in a jerk grip, plus the shoe),
   so the bar's travel as the run measured it can be compared with what the body allows. The
   two factors are rough, good to a few percent, but this check does not depend on any
   keypoint being in the right place, only on the bar track and the run's scale.

Reads `analysis.json` and `tracks.npz` from each run folder; changes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

G = 9.81
SHOE_M = 0.02  # heel of a lifting shoe under the ankle
FLOOR_M = 0.225  # height of the bar's centre with full-size plates on the floor
OVERHEAD = {"snatch": (1.13, "recovery_end"), "clean_and_jerk": (1.23, "jerk_end")}  # bar height at arm's length
#                                                  overhead as a multiple of standing height, and the event it is read at


def reach(got: dict[str, Any], y_up_px: np.ndarray, height_m: float) -> list[float]:
    """For each rep from the floor to overhead: the bar's travel as measured, over what the lifter's height allows."""
    if got.get("lift") not in OVERHEAD:
        return []
    factor, top = OVERHEAD[got["lift"]]
    expected = factor * height_m + SHOE_M - FLOOR_M
    out = []
    for r in got.get("reps", []):
        a, b = r["events"].get("liftoff"), r["events"].get(top)
        if a is None or b is None or not (np.isfinite(y_up_px[a]) and np.isfinite(y_up_px[b])):
            continue
        out.append(float((y_up_px[b] - y_up_px[a]) * got["m_per_px"] / expected))
    return out


def falls(y_up: np.ndarray, ok: np.ndarray, fps: float, m_per_px: float,
          min_drop_m: float = 0.6, min_speed: float = 1.0, part: tuple[float, float] = (0.2, 0.95),
          min_frames: int = 8, max_rms_m: float = 0.015) -> list[float]:
    """Downward acceleration (m/s², positive) of each drop of the bar, from a parabola fitted to its later part.

    `y_up` is height in pixels, up positive; `ok` marks frames where the bar was seen. The start
    of a drop is left out because the hands are usually still on the bar there, and the end
    because the plates are meeting the floor. Fits over fewer than eight frames are not
    used: at 30 frames a second they scatter between 0 and 2 g.
    """
    y = np.where(ok, y_up, np.nan) * m_per_px
    v = np.gradient(y) * fps
    fast = np.isfinite(v) & (v < -min_speed)
    out = []
    i, n = 0, len(y)
    while i < n:
        if not fast[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and fast[j + 1]:
            j += 1
        a, b = max(i - 1, 0), min(j + 1, n - 1)
        top, low = y[a], y[b]
        i = j + 1
        if not (np.isfinite(top) and np.isfinite(low)) or top - low < min_drop_m:
            continue
        idx = np.arange(a, b + 1)
        done = (top - y[idx]) / (top - low)
        idx = idx[np.isfinite(done) & (done >= part[0]) & (done <= part[1])]
        if len(idx) < min_frames:
            continue
        t = (idx - idx[0]) / fps
        coef = np.polyfit(t, y[idx], 2)
        rms = float(np.sqrt(np.mean((np.polyval(coef, t) - y[idx]) ** 2)))
        if rms <= max_rms_m and coef[0] < 0:
            out.append(float(-2 * coef[0]))
    return out


def check(run: Path, height_m: float | None) -> dict[str, Any] | None:
    a, t = run / "analysis.json", run / "tracks.npz"
    if not (a.exists() and t.exists()):
        return None
    got = json.loads(a.read_text(encoding="utf-8"))
    with np.load(t) as z:
        y, conf = -z["bar_xy"][:, 1], z["bar_conf"]
    scale = float(got["m_per_px"])
    acc = falls(y, np.isfinite(y) & (conf > 0.3), float(got["fps"]), scale)
    stature = got.get("stature_m") if got.get("stature_source") == "plate" else None
    return {
        "run": str(run), "lift": got.get("lift"), "falls_g": [x / G for x in acc],
        "stature_m": stature, "reach": reach(got, y, height_m) if height_m else [],
        "stature_ratio": stature / (height_m + SHOE_M) if stature and height_m else None,
    }  # fmt: skip


def spread(v: list[float]) -> str:
    if not v:
        return "none"
    q = np.percentile(v, [25, 50, 75])
    return f"{q[1]:.2f} (quartiles {q[0]:.2f} to {q[2]:.2f}, largest {max(v):.2f}, n={len(v)})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--height-cm", type=float, help="the lifter's height without shoes")
    ap.add_argument("--clips", action="store_true", help="also print one line per clip")
    args = ap.parse_args(argv)
    height = args.height_cm / 100 if args.height_cm else None
    rows = [r for p in sorted(args.root.rglob("analysis.json")) if (r := check(p.parent, height))]
    if not rows:
        print(f"no runs with analysis.json and tracks.npz under {args.root}", file=sys.stderr)
        return 1
    lifts = sorted({r["lift"] for r in rows})
    print(f"{len(rows)} runs")
    print("\nfall of a dropped bar, as a multiple of g (1.00 = scale right; a lowered bar reads less):")
    for name in [*lifts, None]:
        v = [g for r in rows if name in (None, r["lift"]) for g in r["falls_g"]]
        print(f"  {name or 'all':<16} {spread(v)}")
    if height:
        print(f"\nlifter height implied by the plate scale, over {height + SHOE_M:.2f} m in shoes (1.00 = scale right):")
        for name in [*lifts, None]:
            v = [r["stature_ratio"] for r in rows if name in (None, r["lift"]) and r["stature_ratio"]]
            print(f"  {name or 'all':<16} {spread(v)}")
        print("\nbar travel from the floor to overhead, over what that height allows (1.00 = scale right, give or take 0.03):")
        for name in [n for n in lifts if n in OVERHEAD]:
            print(f"  {name:<16} {spread([x for r in rows if r['lift'] == name for x in r['reach']])}")
    if args.clips:
        print()
        for r in rows:
            g = ", ".join(f"{x:.2f}" for x in r["falls_g"]) or "-"
            s = f"{r['stature_ratio']:.2f}" if r["stature_ratio"] else "-"
            print(f"  {r['run']}: {r['lift']}, falls {g} g, height ratio {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
