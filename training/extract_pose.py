"""Run pose on every Nth frame of each video in a folder and cache the lifter's keypoints.

    uv run python training/extract_pose.py path/to/videos --step 5

Writes data/pose/<hash>.npz per clip (keypoints, confidences, fps, step) and
data/pose/index.json mapping each hash to the clip's path and the lift parsed
from its file name. These are the inputs for training/train_lift_classifier.py.
Runs in the main project environment (it needs oly_coach, not PyTorch).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from oly_coach import video
from oly_coach.meta import parse_name
from oly_coach.trackers.pose import PoseEstimator, track_lifter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="data/pose")
    ap.add_argument("--step", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    est = PoseEstimator()
    clips = sorted(p for p in Path(args.folder).rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv"))
    for i, clip in enumerate(clips, 1):
        tag = hashlib.sha1(str(clip).encode()).hexdigest()[:8]
        meta = parse_name(clip)
        index[tag] = {"path": str(clip), "exercise": meta.exercise, "lift": meta.lift, "recognised": meta.recognised}
        if not (out / f"{tag}.npz").exists():
            info = video.probe(clip)
            sampled = (f for n, f in enumerate(video.frames(clip)) if n % args.step == 0)
            pose = track_lifter(sampled, est)
            np.savez_compressed(out / f"{tag}.npz", xy=pose.xy_px.astype(np.float32), conf=pose.conf.astype(np.float32),
                                fps=info.fps, step=args.step, size=(info.width, info.height))
        index_path.write_text(json.dumps(index, indent=1))
        print(f"{i}/{len(clips)} {tag} {meta.exercise or '?'}", flush=True)


if __name__ == "__main__":
    main()
