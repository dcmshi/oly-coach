"""Spike: can the bar's shaft be found as a line in the image?

    uv run python experiments/bar_shaft/spike.py <run folder> <video> [--out DIR]

Uses the frames where both plates are tracked. The shaft should lie on the line through the two
plate centres, so for points along that line (outside the near plate's disc) it looks for a thin
ridge in the brightness profile across the line and records how far from the line the ridge is.
Prints how steady the bar's direction in the image is, and in how many frames a ridge is found
on the line; writes a few annotated crops.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from oly_coach import video


def ridge_offsets(gray: np.ndarray, a: np.ndarray, b: np.ndarray, r: float, lo: float, hi: float, n: int = 24):
    """Offsets (in units of r) of the strongest thin ridge across the line a->b, at n points between lo and hi."""
    d = (b - a) / np.linalg.norm(b - a)
    nrm = np.array([-d[1], d[0]])
    half = 0.5 * r
    offs = np.arange(-half, half + 1)
    width = max(1.0, 0.124 * r / 2)  # shaft is 28 mm thick, plate radius is 225 mm
    out, strength = [], []
    for s in np.linspace(lo, hi, n):
        p = a + s * (b - a)
        pts = p[None] + offs[:, None] * nrm[None]
        prof = cv2.remap(gray, pts[:, 0].astype(np.float32)[None], pts[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
        prof = cv2.GaussianBlur(prof[None], (0, 0), width)[0]
        dd = np.abs(np.gradient(np.gradient(prof)))
        dd[:2] = dd[-2:] = 0
        k = int(np.argmax(dd))
        out.append(offs[k] / r)
        strength.append(dd[k] / (np.median(dd) + 1e-6))
    return np.array(out), np.array(strength)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    ap.add_argument("--every", type=int, default=10)
    args = ap.parse_args()
    z = np.load(args.run / "tracks.npz")
    p0, p1, r0, r1 = z["plate0_xy"], z["plate1_xy"], z["plate0_r"], z["plate1_r"]
    both = np.isfinite(p0[:, 0]) & np.isfinite(p1[:, 0]) & (z["plate0_conf"] > 0.5) & (z["plate1_conf"] > 0.5)
    ang = np.degrees(np.arctan2((p1 - p0)[both, 1], (p1 - p0)[both, 0]))
    sep = np.linalg.norm(p1 - p0, axis=1)[both] / np.maximum(r0, r1)[both]
    print(f"both plates in {both.sum()} of {len(both)} frames")
    print(f"bar direction in the image: median {np.median(ang):.1f} deg, 5th-95th {np.percentile(ang, 5):.1f} to {np.percentile(ang, 95):.1f}")
    print(f"plate separation: median {np.median(sep):.2f} radii of the larger plate")
    args.out.mkdir(parents=True, exist_ok=True)
    want = set(np.flatnonzero(both)[:: args.every].tolist())
    found, total, saved = 0, 0, 0
    for i, frame in enumerate(video.frames(args.video)):
        if i not in want:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        near, far = (0, 1) if r0[i] >= r1[i] else (1, 0)
        a, b = (p0[i], p1[i]) if far == 0 else (p1[i], p0[i])  # a = far plate, b = near plate
        r = max(r0[i], r1[i])
        length = np.linalg.norm(b - a)
        hi = 1 - 1.1 * r / length  # stop at the near plate's rim
        if hi < 0.25:
            continue
        off, st = ridge_offsets(gray, a, b, r, 0.05, hi)
        good = (np.abs(off) < 0.08) & (st > 3)
        total += 1
        hit = good.mean() >= 0.4
        found += hit
        if saved < 8 and total % 5 == 1:
            img = frame.copy()
            cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (0, 255, 255), 1)
            d = (b - a) / length
            nrm = np.array([-d[1], d[0]])
            for s, o, g in zip(np.linspace(0.05, hi, len(off)), off, good):
                q = a + s * (b - a) + o * r * nrm
                cv2.circle(img, tuple(q.astype(int)), 3, (0, 255, 0) if g else (0, 0, 255), -1)
            x0, x1 = int(min(a[0], b[0]) - 2 * r), int(max(a[0], b[0]) + 2 * r)
            y0, y1 = int(min(a[1], b[1]) - 2 * r), int(max(a[1], b[1]) + 2 * r)
            crop = img[max(y0, 0):y1, max(x0, 0):x1]
            cv2.imwrite(str(args.out / f"frame_{i:05d}_{'hit' if hit else 'miss'}_{good.mean():.2f}.jpg"), crop)
            saved += 1
    print(f"ridge on the plate-to-plate line in {found} of {total} sampled frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
