"""Contact sheet of the frames the analysis hangs on, for checking the reps against the video by eye."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from ..analysis import Result
from ..types import KP, SHAFT_CONF, SKELETON, BarTrack, PoseTrack

TILE_HEIGHT = 400
PER_ROW = 9
SPREAD = 10  # frames shown, evenly spaced, when no rep was found
SEEN, ON_SHAFT, CARRIED, REP = (0, 160, 0), (200, 140, 0), (0, 140, 255), (200, 0, 0)  # BGR


def wanted(res: Result, n_frames: int) -> dict[int, str]:
    """Frame index -> label: every event of every rep, or an even spread when there are no reps."""
    want: dict[int, str] = {}
    for rep in res.analysis.reps:
        for name, frame in rep.events.items():
            if 0 <= frame < n_frames:
                label = f"r{rep.index} {name.replace('_', ' ')}"
                want[int(frame)] = f"{want[int(frame)]} / {label.split(' ', 1)[1]}" if int(frame) in want else label
    if not want:
        want = {int(n_frames * (i + 0.5) / SPREAD): "no reps found" for i in range(SPREAD)} if n_frames else {}
    return want


def _tile(frame: np.ndarray, t: int, label: str, bar: BarTrack, pose: PoseTrack | None) -> np.ndarray:
    img = frame.copy()
    thick = max(2, img.shape[0] // 400)
    if pose is not None and t < len(pose.xy_px):
        for a, b in SKELETON:
            ia, ib = KP[a], KP[b]
            if pose.conf[t, ia] > 0.3 and pose.conf[t, ib] > 0.3:
                pa, pb = pose.xy_px[t, ia], pose.xy_px[t, ib]
                cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (255, 255, 255), thick)
    if t < len(bar.xy_px) and np.isfinite(bar.xy_px[t]).all():
        centre = (int(bar.xy_px[t, 0]), int(bar.xy_px[t, 1]))
        colour = (0, 255, 0) if bar.conf[t] > 0.5 else (255, 200, 0) if bar.conf[t] >= SHAFT_CONF else (0, 255, 255)
        if bar.ends_px is not None and np.isfinite(bar.ends_px[t]).all():  # the barbell, tip to tip
            a, b = bar.ends_px[t]
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), colour, thick, cv2.LINE_AA)
        # green where a plate was detected, blue where the shaft was, amber where the hands carried the position
        cv2.circle(img, centre, max(5, img.shape[0] // 90), colour, -1)
    img = cv2.resize(img, (max(1, round(img.shape[1] * TILE_HEIGHT / img.shape[0])), TILE_HEIGHT))
    for i, line in enumerate((str(t), *label.split(" / "))):
        org = (6, 18 + 17 * i)
        cv2.putText(img, line, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return img


def height_trace(res: Result, bar: BarTrack, width: int, height: int = 260) -> np.ndarray:
    """Bar height over the whole clip with each rep boxed, so missed and invented reps both show."""
    plot = np.full((height, width, 3), 255, np.uint8)
    y, n = res.bar.y, len(res.bar.y)
    if n < 2 or not np.isfinite(y).any():
        return plot
    lo, span = float(np.nanmin(y)), float(np.nanmax(y) - np.nanmin(y)) + 1e-9
    xs = (np.arange(n) / (n - 1) * (width - 1)).astype(int)
    ys = np.where(np.isfinite(y), height - 14 - (y - lo) / span * (height - 30), -1).astype(int)
    for i in range(1, n):
        if ys[i] >= 0 and ys[i - 1] >= 0:
            colour = SEEN if bar.conf[i] > 0.5 else ON_SHAFT if bar.conf[i] >= SHAFT_CONF else CARRIED
            cv2.line(plot, (int(xs[i - 1]), int(ys[i - 1])), (int(xs[i]), int(ys[i])), colour, 2)
    for rep in res.analysis.reps:
        a, b = int(xs[min(rep.start, n - 1)]), int(xs[min(rep.end, n - 1)])
        cv2.rectangle(plot, (a, 2), (b, height - 3), REP, 2)
        cv2.putText(plot, f"r{rep.index}", (a + 3, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, REP, 2)
    for s in range(0, n, max(1, round(n / 10 / 50) * 50)):
        cv2.putText(plot, str(s), (int(xs[s]), height - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
    return plot


def contact_sheet(
    frames: Iterable[np.ndarray],
    out_path: str | Path,
    res: Result,
    bar: BarTrack,
    pose: PoseTrack | None = None,
) -> Path:
    want = wanted(res, len(bar.xy_px))
    tiles: list[np.ndarray] = []
    last = max(want, default=-1)
    for t, frame in enumerate(frames):
        if t > last:
            break
        if t in want:
            tiles.append(_tile(frame, t, want[t], bar, pose))
    if not tiles:
        raise ValueError("no frames to make a contact sheet from")
    rows = [np.hstack(tiles[i : i + PER_ROW]) for i in range(0, len(tiles), PER_ROW)]
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".jpg", np.vstack([*rows, height_trace(res, bar, width)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise OSError(f"could not encode {out_path}")
    out_path.write_bytes(data.tobytes())  # imwrite cannot handle non-ASCII paths on Windows
    return out_path
