"""Focal length, pitch and roll of the camera for every clip, from the lines in the room (see room.py).

    uv run python experiments/scale_calibration/calibrate_rooms.py <videos> <runs> [--out DIR]

Makes one median image per clip (the lifter drops out of it) and writes rooms.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import room

FOCALS = np.arange(1300, 2101, 50.0) / 1920  # as a fraction of the long side


def background(video: Path, samples: int = 25) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want, frames, i = set(np.linspace(0.05 * n, 0.95 * n, samples).astype(int).tolist()), [], 0
    while cap.grab():
        if i in want:
            frames.append(cap.retrieve()[1])
        i += 1
    return np.median(np.array(frames), axis=0).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("videos", type=Path)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    args = ap.parse_args()
    images = args.out / "background"
    images.mkdir(parents=True, exist_ok=True)
    rooms = {}
    for path in sorted(args.runs.rglob("analysis.json")):
        rel = path.parent.relative_to(args.runs)
        still = images / ("__".join(rel.parts) + ".png")
        if not still.exists():
            cv2.imwrite(str(still), background(args.videos / f"{rel}.mp4"))
        img = cv2.imread(str(still))
        h, w = img.shape[:2]
        seg, centre = room.segments(img), (w / 2, h / 2)
        fits = room.square_room(seg, centre, FOCALS * max(h, w))
        best = max(fits, key=lambda r: r["support"])
        rooms[rel.as_posix()] = {"size": [w, h], "best": best, "fits": fits, "uprights": room.tilt(seg, best["f"], centre)}
        print(f"{rel.as_posix()}: f {best['f']:.0f} px, pitch {best['pitch']:+.1f}, roll {best['roll']:+.1f}", flush=True)
    (args.out / "rooms.json").write_text(json.dumps(rooms, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
