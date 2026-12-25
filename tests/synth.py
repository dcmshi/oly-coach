"""Synthetic bar trajectories and frames with known ground truth."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from oly_coach.types import BarTrack

FPS = 60.0
R_PX = 50.0  # plate radius -> 4.5 mm per pixel
SCALE = 0.45 / (2 * R_PX)


def _curve(knots: list[tuple[float, float]], t: np.ndarray) -> np.ndarray:
    kt, kv = zip(*knots)
    return PchipInterpolator(kt, kv)(np.clip(t, kt[0], kt[-1]))


def to_track(x_m: np.ndarray, y_m: np.ndarray, facing: int = 1, origin=(400.0, 900.0)) -> BarTrack:
    xy = np.stack([origin[0] + facing * x_m / SCALE, origin[1] - y_m / SCALE], axis=1)
    return BarTrack(xy_px=xy, radius_px=np.full(len(xy), R_PX), conf=np.ones(len(xy)))


def snatch(caught_forward: bool = False, drop: float = 0.15) -> tuple[BarTrack, dict]:
    """Floor -> 1.25 m peak -> catch -> stand. x sweeps back 6 cm, out, then back to the catch."""
    t = np.arange(0, 4.5, 1 / FPS)
    peak = 1.25
    y = _curve([(0, 0), (0.5, 0), (1.0, 0.45), (1.25, 1.0), (1.45, peak), (1.70, peak - drop), (1.9, peak - drop),
                (2.8, 1.75), (4.5, 1.75)], t)
    catch_x = 0.05 if caught_forward else -0.10
    x = _curve([(0, 0), (0.5, 0), (1.0, -0.06), (1.3, 0.0 if not caught_forward else 0.06), (1.70, catch_x),
                (4.5, catch_x)], t)
    return to_track(x, y), {"peak": peak, "drop": drop, "catch_x": catch_x}


def clean_and_jerk() -> BarTrack:
    t = np.arange(0, 8.0, 1 / FPS)
    y = _curve([(0, 0), (0.5, 0), (1.0, 0.40), (1.3, 0.85), (1.45, 0.95), (1.70, 0.80), (1.9, 0.80), (2.8, 1.25),
                (4.5, 1.25), (4.85, 1.08), (5.1, 1.45), (5.25, 1.62), (5.45, 1.55), (5.6, 1.55), (6.3, 1.85),
                (8.0, 1.85)], t)
    x = _curve([(0, 0), (0.5, 0), (1.0, -0.05), (1.3, -0.01), (1.7, -0.08), (8.0, -0.08)], t)
    return to_track(x, y)


def squats(reps: int = 3, depth: float = 0.55) -> BarTrack:
    t = np.arange(0, 1.0 + reps * 3.0, 1 / FPS)
    y = np.zeros_like(t)
    for i in range(reps):
        t0 = 1.0 + i * 3.0
        y += _curve([(t0, 0), (t0 + 1.2, -depth), (t0 + 2.2, 0)], t) * ((t >= t0) & (t <= t0 + 2.2))
    return to_track(0.01 * np.sin(t), y, origin=(400.0, 300.0))


def plate_frames(n: int = 60, size=(540, 720), radius: int = 40, seed: int = 0):
    """Frames with a dark plate moving up over a cluttered background. Returns frames and true centres."""
    rng = np.random.default_rng(seed)
    h, w = size
    bg = cv2.GaussianBlur(rng.integers(60, 200, (h, w, 3), dtype=np.uint8), (0, 0), 6)
    cv2.rectangle(bg, (40, 60), (140, 480), (90, 90, 90), -1)  # a rack upright
    centres, frames = [], []
    for i in range(n):
        c = (300 + 0.3 * i, 460 - 5.0 * i)
        img = bg.copy()
        cv2.circle(img, (round(c[0]), round(c[1])), radius, (25, 25, 25), -1, cv2.LINE_AA)
        cv2.circle(img, (round(c[0]), round(c[1])), radius // 4, (170, 170, 170), -1, cv2.LINE_AA)
        frames.append(img)
        centres.append(c)
    return frames, np.array(centres)
