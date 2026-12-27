"""Camera tilt and focal length from the straight lines in the room, with no help from the lifter or the plates.

Uprights, wall edges and pillars are vertical in the world, so in the image they all point at one
vanishing point; where it is gives the camera's pitch and roll. The room's horizontal edges (ceiling
grid, platform, benches) are mostly laid out square to each other, which also fixes the focal length.

Works on the median image of a clip (`backgrounds.py`), in which the lifter has gone.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize


def segments(img: np.ndarray, min_len: float = 45.0) -> np.ndarray:
    """(S, 4) line segments x0, y0, x1, y1 found in the image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = cv2.createLineSegmentDetector().detect(gray)[0]
    s = found.reshape(-1, 4) if found is not None else np.empty((0, 4))
    return s[np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]) >= min_len].astype(float)


def rotation(pitch: float, roll: float, yaw: float) -> np.ndarray:
    """World axes (columns: right, up, away) in camera axes (right, up, forward). Pitch > 0 looks up."""
    cp, sp, cr, sr, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll), np.cos(yaw), np.sin(yaw)
    turn = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
    tip = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    lean = np.array([[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]])
    return lean @ tip @ turn


def _normals(seg: np.ndarray, f: float, centre: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit rays to each segment's middle, unit image directions, and lengths, in camera axes (y up)."""
    a = np.stack([(seg[:, 0] - centre[0]) / f, (centre[1] - seg[:, 1]) / f], 1)
    b = np.stack([(seg[:, 2] - centre[0]) / f, (centre[1] - seg[:, 3]) / f], 1)
    d = b - a
    return (a + b) / 2, d / np.linalg.norm(d, axis=1, keepdims=True), np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])


def _off(mid: np.ndarray, way: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Angle (rad, 0 to pi/2) between each segment and the image of a 3D direction at the segment's middle."""
    to = axis[:2][None] - axis[2] * mid
    to = to / np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-9)
    return np.arccos(np.clip(np.abs((to * way).sum(1)), 0, 1))


def _support(off: np.ndarray, length: np.ndarray, tol: float) -> float:
    return float((length * np.exp(-0.5 * (off / tol) ** 2)).sum())


def tilt(seg: np.ndarray, f: float, centre: tuple[float, float], tol_deg: float = 0.6) -> dict[str, float]:
    """Pitch and roll in degrees from the near-vertical segments, for a given focal length in pixels."""
    mid, way, length = _normals(seg, f, centre)
    up = np.abs(way[:, 1]) > np.cos(np.radians(25))
    mid, way, length, tol = mid[up], way[up], length[up], np.radians(tol_deg)

    def score(p: np.ndarray, t: float = tol) -> float:
        return -_support(_off(mid, way, rotation(p[0], p[1], 0.0)[:, 1]), length, t)

    grid = [(score(np.array([a, b]), 2 * tol), a, b) for a in np.radians(np.arange(-24, 24.1, 1.0)) for b in np.radians(np.arange(-8, 8.1, 1.0))]
    best = min(grid)
    got = minimize(score, np.array(best[1:]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-3})
    off = _off(mid, way, rotation(got.x[0], got.x[1], 0.0)[:, 1])
    good = off < 2 * tol
    return {"pitch": float(np.degrees(got.x[0])), "roll": float(np.degrees(got.x[1])), "lines": int(good.sum()),
            "share": float(length[good].sum() / max(length.sum(), 1e-9))}


def square_room(seg: np.ndarray, centre: tuple[float, float], focals: np.ndarray, tol_deg: float = 0.6) -> list[dict[str, float]]:
    """For each focal length, how much line length a room with three square axes explains, and its tilt."""
    out = []
    tol = np.radians(tol_deg)
    for f in focals:
        start = tilt(seg, f, centre, tol_deg)
        mid, way, length = _normals(seg, f, centre)

        def score(p: np.ndarray, t: float = tol) -> float:
            rot = rotation(p[0], p[1], p[2])
            return -_support(np.min([_off(mid, way, rot[:, i]) for i in range(3)], axis=0), length, t)

        p0 = np.radians([start["pitch"], start["roll"]])
        yaw = min((score(np.array([*p0, y]), 2 * tol), y) for y in np.radians(np.arange(-45, 45, 1.0)))[1]
        got = minimize(score, np.array([*p0, yaw]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-3})
        out.append({"f": float(f), "support": -float(got.fun) / length.sum(), "pitch": float(np.degrees(got.x[0])),
                    "roll": float(np.degrees(got.x[1])), "yaw": float(np.degrees(got.x[2]))})
    return out
