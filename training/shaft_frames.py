"""Collect frames and labels for the bar-shaft detector from clips that are already tracked.

    python training/shaft_frames.py runs/session path/to/videos --per-clip 48

Where both plates of a bar are tracked, the shaft is the line between their centres, so every
such frame is a labelled example at no cost. For each run folder under the first argument that
has `tracks.npz` with two plate tracks, this finds the video at the same relative path under the
second, picks frames spread over the heights the bar reached, and writes them (960 px long side)
to data/shaft/frames with data/shaft/labels.json: per frame the two plate centres and radii, in
pixels of the stored image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

LONG_SIDE = 960
VIDEO = (".mp4", ".mov", ".webm", ".mkv", ".avi")


def pick(z, per_clip: int) -> np.ndarray:
    """Frame indices where both plates were detected, spread evenly over the bar's height."""
    if "plate1_xy" not in z:
        return np.array([], int)
    both = (z["plate0_conf"] > 0.5) & (z["plate1_conf"] > 0.5)
    idx = np.flatnonzero(both)
    if len(idx) < 20:
        return np.array([], int)
    order = idx[np.argsort(z["plate0_xy"][idx, 1], kind="stable")]
    return np.unique(order[np.linspace(0, len(order) - 1, min(per_clip, len(order))).astype(int)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("videos")
    ap.add_argument("--out", default="data/shaft")
    ap.add_argument("--per-clip", type=int, default=48)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    labels: dict[str, dict] = {}
    runs = sorted(Path(args.runs).rglob("tracks.npz"))
    for ci, tracks in enumerate(runs):
        rel = tracks.parent.relative_to(args.runs)
        clip = next((Path(args.videos) / rel.parent / (rel.name + e) for e in VIDEO
                     if (Path(args.videos) / rel.parent / (rel.name + e)).exists()), None)
        if clip is None:
            continue
        with np.load(tracks) as z:
            want = pick(z, args.per_clip)
            p0, p1, r0, r1 = z["plate0_xy"], z.get("plate1_xy"), z["plate0_r"], z.get("plate1_r")
        if not len(want):
            continue
        tag = hashlib.sha1(str(rel).encode()).hexdigest()[:8]  # file names stay free of personal labels
        cap = cv2.VideoCapture(str(clip))
        todo = set(want.tolist())
        for i in range(int(want.max()) + 1):
            if not cap.grab():
                break
            if i not in todo:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            h, w = frame.shape[:2]
            s = min(1.0, LONG_SIDE / max(h, w))
            if s < 1:
                frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            name = f"{tag}_{i:06d}.jpg"
            cv2.imwrite(str(out / "frames" / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            labels[name] = {"a": (p0[i] * s).round(1).tolist(), "b": (p1[i] * s).round(1).tolist(),
                            "ra": round(float(r0[i] * s), 1), "rb": round(float(r1[i] * s), 1)}
        cap.release()
        print(f"\r{ci + 1}/{len(runs)} clips, {len(labels)} frames", end="", flush=True)
    (out / "labels.json").write_text(json.dumps(labels))
    print(f"\nwrote {out / 'labels.json'}")


if __name__ == "__main__":
    main()
