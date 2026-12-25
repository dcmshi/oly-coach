"""Sample frames from a folder of lifting videos into data/frames for labelling.

    python training/sample_frames.py path/to/videos --per-clip 8
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

LONG_SIDE = 960


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="data/frames")
    ap.add_argument("--per-clip", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    clips = sorted(p for p in Path(args.folder).rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv"))
    n = 0
    for ci, clip in enumerate(clips):
        cap = cv2.VideoCapture(str(clip))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        tag = hashlib.sha1(str(clip).encode()).hexdigest()[:8]  # file names stay free of personal labels
        for i in sorted(rng.choice(max(1, total - 1), min(args.per_clip, max(1, total - 1)), replace=False)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            s = LONG_SIDE / max(h, w)
            if s < 1:
                frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / f"{tag}_{int(i):06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            n += 1
        cap.release()
        print(f"\r{ci + 1}/{len(clips)} clips, {n} frames", end="")
    print()


if __name__ == "__main__":
    main()
