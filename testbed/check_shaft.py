"""Measure what the bar-shaft line adds, on runs tracked with a plate model that has a shaft map.

    uv run python testbed/check_shaft.py runs/session

For each run it hides the plates for one second in every three, as if the detector had missed
them, and places the bar there twice: from the wrists alone, and from the wrists and the shaft
line. Both are compared with where the plates put the bar in those frames. Errors are in plate
radii (a radius is 225 mm). Only runs with two plate tracks, a pose and shaft lines are used.

It also prints how often a shaft line was found, over all frames and over the frames in which
no plate was detected, which are the ones it is for.

Reads `tracks.npz` from each run folder; changes nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from oly_coach.trackers.barbell import fuse_with_hands
from oly_coach.types import BarTrack, PoseTrack


def hidden_frames(n: int, fps: float, on_s: float = 1.0, every_s: float = 3.0) -> np.ndarray:
    t = np.arange(n) / fps
    return (t % every_s) >= (every_s - on_s)


def check(tracks: Path, fps: float = 30.0) -> dict[str, Any] | None:
    with np.load(tracks) as z:
        if not {"plate1_xy", "pose_xy", "shaft"} <= set(z.files):
            return None
        pose = PoseTrack(z["pose_xy"], z["pose_conf"])
        shaft = z["shaft"]
        plates = [BarTrack(z[f"plate{i}_xy"], z[f"plate{i}_r"], z[f"plate{i}_conf"], z[f"plate{i}_aspect"]) for i in (0, 1)]
    truth = fuse_with_hands(plates, pose, fps)
    hide = hidden_frames(len(shaft), fps) & (truth.conf > 0.5)
    if hide.sum() < 10:
        return None
    cut = []
    for pl in plates:
        xy, conf = pl.xy_px.copy(), pl.conf.copy()
        xy[hide], conf[hide] = np.nan, 0.0
        cut.append(BarTrack(xy, pl.radius_px, conf, pl.aspect))
    wrists = fuse_with_hands(cut, pose, fps)
    cut[0].shaft_px = shaft
    lined = fuse_with_hands(cut, pose, fps)
    r = float(np.nanmedian(truth.radius_px))
    found = np.isfinite(shaft).all(axis=1)
    no_plate = ~np.any([pl.conf > 0.5 for pl in plates], axis=0)

    def err(est: BarTrack) -> np.ndarray:
        return np.abs(est.xy_px[hide, 1] - truth.xy_px[hide, 1]) / r

    return {"run": str(tracks.parent), "wrists": err(wrists), "shaft": err(lined), "found": float(found.mean()),
            "found_no_plate": float(found[no_plate].mean()) if no_plate.any() else float("nan"),
            "no_plate": float(no_plate.mean()), "used": float((lined.conf[hide] > 0.4).mean())}


def spread(v: np.ndarray) -> str:
    v = v[np.isfinite(v)]
    return f"median {np.median(v):.2f}, 90th percentile {np.percentile(v, 90):.2f}" if len(v) else "none"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--clips", action="store_true", help="also print one line per clip")
    args = ap.parse_args(argv)
    rows = [r for p in sorted(args.root.rglob("tracks.npz")) if (r := check(p, args.fps))]
    if not rows:
        print(f"no runs with two plates, a pose and shaft lines under {args.root}", file=sys.stderr)
        return 1
    print(f"{len(rows)} runs")
    gaps = [r["found_no_plate"] for r in rows if np.isfinite(r["found_no_plate"])]
    print(f"shaft line found in {np.mean([r['found'] for r in rows]):.0%} of frames; "
          f"in {np.mean(gaps) if gaps else float('nan'):.0%} of the frames with no plate detected "
          f"(which are {np.mean([r['no_plate'] for r in rows]):.0%} of all frames)")
    print("height error of the bar with the plates hidden, in plate radii:")
    print(f"  from the wrists alone:      {spread(np.concatenate([r['wrists'] for r in rows]))}")
    print(f"  with the shaft line:        {spread(np.concatenate([r['shaft'] for r in rows]))}")
    print(f"  (the line was used in {np.mean([r['used'] for r in rows]):.0%} of the hidden frames)")
    if args.clips:
        for r in rows:
            print(f"  {r['run']}: wrists {spread(r['wrists'])}; shaft {spread(r['shaft'])}; "
                  f"found {r['found']:.0%}, {r['found_no_plate']:.0%} where no plate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
