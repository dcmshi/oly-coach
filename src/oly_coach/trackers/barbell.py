"""Track the camera-side plate (the bar end) through a video.

No trained detector is needed: each frame proposes circle candidates in the
size range a 450 mm plate should have, scores them by how much image edge
actually lies on the circle, and a Viterbi pass picks the smoothest
well-supported sequence. When pose is available the hands narrow the search
(the lifter is always holding the bar) and carry the track through frames
where motion blur hides the plate.

The interface is `BarTrack` in and out, so a learned plate detector can replace
`propose` later without touching anything downstream.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from ..signal import fill_gaps
from ..types import BarTrack, PoseTrack

WORK_SIDE = 960  # detection runs on frames downscaled to this long side
MAX_CANDIDATES = 8
MISS_COST = 1.2
_ANGLES = np.linspace(0, 2 * np.pi, 64, endpoint=False)
_COS, _SIN = np.cos(_ANGLES), np.sin(_ANGLES)


@dataclass
class Prior:
    """Where and how big the plate should be in one frame (full-resolution pixels)."""

    r_min: float
    r_max: float
    hands: np.ndarray | None = None  # (H, 2) wrist positions, or None
    r_expected: float | None = None


def stature_px(pose: PoseTrack) -> float:
    """Standing height in pixels: the tallest the lifter appears, ankle to top of head."""
    head = fill_gaps(pose.point("head"))[:, 1]
    ank = np.nanmean([fill_gaps(pose.point("l_ankle"))[:, 1], fill_gaps(pose.point("r_ankle"))[:, 1]], axis=0)
    h = ank - head
    h = h[np.isfinite(h)]
    if not len(h):
        raise ValueError("pose never found the lifter's head and ankles")
    return float(np.percentile(h, 95)) / 0.96  # ankle joint sits ~4% of stature above the floor


def priors_from_pose(pose: PoseTrack, assumed_stature_m: float = 1.70) -> list[Prior]:
    r_exp = 0.225 / assumed_stature_m * stature_px(pose)
    out = []
    for i in range(len(pose)):
        hands = np.array([pose.point(f"{s}_wrist")[i] for s in "lr"])
        hands = hands[np.isfinite(hands).all(axis=1)]
        out.append(Prior(0.6 * r_exp, 1.6 * r_exp, hands if len(hands) else None, r_exp))
    return out


def _ellipse_samples(x: float, y: float, a: float, b: float, theta: float):
    """Points on the ellipse and their outward unit normals (64 of each)."""
    ct, st = np.cos(theta), np.sin(theta)
    ex, ey = a * _COS, b * _SIN
    px, py = x + ct * ex - st * ey, y + st * ex + ct * ey
    nx, ny = _COS / a, _SIN / b
    nx, ny = ct * nx - st * ny, st * nx + ct * ny
    norm = np.hypot(nx, ny)
    return px, py, nx / norm, ny / norm


def ellipse_support(gx: np.ndarray, gy: np.ndarray, x: float, y: float, a: float, b: float, theta: float = 0.0) -> float:
    """Fraction of the ellipse's circumference that sits on an image edge running along it."""
    h, w = gx.shape
    px, py, nx, ny = _ellipse_samples(x, y, a, b, theta)
    ix, iy = np.round(px).astype(int), np.round(py).astype(int)
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    if inside.sum() < len(_ANGLES) // 2:
        return 0.0
    across = np.abs(gx[iy[inside], ix[inside]] * nx[inside] + gy[iy[inside], ix[inside]] * ny[inside])
    return float((across > 40.0).sum()) / len(_ANGLES)


def _from_cv(e) -> tuple[float, float, float, float, float]:
    """cv2.fitEllipse result -> (x, y, semi-major, semi-minor, angle of the major axis in radians)."""
    (x, y), (w, h), ang = e
    if w >= h:
        return x, y, w / 2, h / 2, np.radians(ang)
    return x, y, h / 2, w / 2, np.radians(ang + 90.0)


def _refine(edges_xy: np.ndarray, e: tuple, iterations: int = 2) -> tuple | None:
    """Refit the ellipse to the edge pixels lying close to it, so partial arcs snap onto the whole rim."""
    for _ in range(iterations):
        x, y, a, b, th = e
        if not (np.isfinite([x, y, a, b]).all() and b > 2):
            return None
        d = edges_xy - (x, y)
        ct, st = np.cos(th), np.sin(th)
        qx, qy = d[:, 0] * ct + d[:, 1] * st, -d[:, 0] * st + d[:, 1] * ct
        off = np.abs(np.sqrt((qx / a) ** 2 + (qy / b) ** 2) - 1.0) * 0.5 * (a + b)
        near = edges_xy[off < 2.5]
        if len(near) < 24:
            return None
        e = _from_cv(cv2.fitEllipse(near.astype(np.float32)))
    return e


def propose(frame: np.ndarray, prior: Prior) -> np.ndarray:
    """Plate candidates for one frame as rows of (x, y, semi-major, support, aspect) in full-res pixels.

    A plate seen from off to the side is an ellipse with a near-vertical major axis,
    whose length is still the true diameter. Seeds come from circle Hough votes and
    from edge contours; each is refit to nearby edge pixels and scored by edge support.
    """
    h, w = frame.shape[:2]
    s = min(1.0, WORK_SIDE / max(h, w))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if s < 1.0:
        gray = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    r_min, r_max = max(4, int(prior.r_min * s)), max(6, int(np.ceil(prior.r_max * s)))
    empty = np.empty((0, 5))

    # restrict to a window around the hands when we know where they are
    x0 = y0 = 0
    if prior.hands is not None:
        reach = 4.0 * (prior.r_expected or prior.r_max) * s
        lo = np.floor(prior.hands.min(axis=0) * s - reach).astype(int)
        hi = np.ceil(prior.hands.max(axis=0) * s + reach).astype(int)
        x0, y0 = max(0, lo[0]), max(0, lo[1])
        gray = gray[y0: min(gray.shape[0], hi[1]), x0: min(gray.shape[1], hi[0])]
        if gray.shape[0] < 2 * r_min or gray.shape[1] < 2 * r_min:
            return empty

    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    edges = cv2.Canny(blur, 40, 110)
    edges_xy = np.argwhere(edges > 0)[:, ::-1].astype(np.float32)
    if len(edges_xy) < 24:
        return empty

    seeds: list[tuple] = []
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.5, minDist=r_min, param1=100, param2=28, minRadius=r_min, maxRadius=r_max
    )
    if circles is not None:
        seeds += [(x, y, r, r, 0.0) for x, y, r in circles[0][:12]]
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for c in sorted(contours, key=len, reverse=True)[:40]:
        if len(c) < max(24, r_min):
            break
        e = _from_cv(cv2.fitEllipse(c))
        if 0.5 * r_min <= e[2] <= 1.4 * r_max:
            seeds.append(e)

    def accept(seed: tuple) -> tuple | None:
        e = _refine(edges_xy, seed)
        if e is None:
            return None
        x, y, a, b, th = e
        aspect = b / a
        if not (r_min <= a <= r_max and aspect >= 0.3):
            return None
        tilt = abs((np.degrees(th) % 180.0) - 90.0)  # 0 = major axis vertical
        if aspect < 0.85 and tilt > 50.0:
            return None
        sup = ellipse_support(gx, gy, x, y, a, b, th)
        return (x, y, a, sup, aspect, b, th) if sup >= 0.4 else None

    found = [c for c in map(accept, seeds) if c is not None]
    # Bumper plates have raised inner rings that fit as well as the rim does. Grow each
    # hit outward about its own centre and let the refit snap to any larger ring.
    for x, y, a, _, _, b, th in list(found):
        for grow in (1.12, 1.25, 1.4, 1.6):
            c = accept((x, y, a * grow, b * grow, th))
            if c is not None and c[2] > 1.05 * a:
                found.append(c)

    # keep the outer rim: drop near-duplicates and rings nested inside a bigger, well-supported one
    found.sort(key=lambda c: -c[2])
    kept: list[tuple] = []
    for c in found:
        nested = False
        for i, k in enumerate(kept):
            if np.hypot(c[0] - k[0], c[1] - k[1]) < 0.25 * k[2]:
                if c[2] > 0.92 * k[2]:
                    if c[3] > k[3]:
                        kept[i] = c  # same ring, better fit
                    nested = True
                elif k[3] >= 0.5:
                    nested = True  # inner ring of a rim we trust
                if nested:
                    break
        if not nested:
            kept.append(c)
    kept.sort(key=lambda c: -c[3])
    out = np.array([c[:5] for c in kept[:MAX_CANDIDATES]]).reshape(-1, 5)
    out[:, 0] = (out[:, 0] + x0) / s
    out[:, 1] = (out[:, 1] + y0) / s
    out[:, 2] /= s
    return out


def _unary(c: np.ndarray, prior: Prior) -> float:
    cost = 1.0 - c[3]
    if prior.hands is not None and prior.r_expected:
        d = np.min(np.linalg.norm(prior.hands - c[:2], axis=1)) / prior.r_expected
        cost += 0.4 * max(0.0, d - 1.5)
        cost += 0.5 * abs(np.log(c[2] / prior.r_expected))
    return cost


def link(candidates: list[np.ndarray], priors: list[Prior]) -> BarTrack:
    """Viterbi over per-frame candidates plus a 'not visible' state."""
    n = len(candidates)
    xy = np.full((n, 2), np.nan)
    radius = np.full(n, np.nan)
    aspect = np.full(n, np.nan)
    conf = np.zeros(n)
    # each state: (cost, x, y, r, back-pointer, candidate index or -1)
    prev: list[tuple] = [(0.0, np.nan, np.nan, np.nan, -1, -1)]
    history = []
    for t in range(n):
        cur = []
        scale = priors[t].r_expected or (0.5 * (priors[t].r_min + priors[t].r_max))
        for j, c in enumerate(candidates[t]):
            u = _unary(c, priors[t])
            best_cost, best_i = np.inf, 0
            for i, p in enumerate(prev):
                trans = 0.0
                if np.isfinite(p[1]):
                    d = np.hypot(c[0] - p[1], c[1] - p[2]) / scale
                    trans = min(6.0, 1.5 * d * d) + 2.0 * abs(np.log(c[2] / p[3]))
                if p[0] + trans < best_cost:
                    best_cost, best_i = p[0] + trans, i
            cur.append((best_cost + u, c[0], c[1], c[2], best_i, j))
        i = int(np.argmin([p[0] for p in prev]))
        cur.append((prev[i][0] + MISS_COST, prev[i][1], prev[i][2], prev[i][3], i, -1))
        history.append(cur)
        prev = cur
    k = int(np.argmin([p[0] for p in prev]))
    for t in range(n - 1, -1, -1):
        state = history[t][k]
        if state[5] >= 0:
            c = candidates[t][state[5]]
            xy[t], radius[t], conf[t], aspect[t] = c[:2], c[2], c[3], c[4]
        k = state[4]
    return BarTrack(xy_px=xy, radius_px=radius, conf=conf, aspect=aspect)


def carry_with_hands(bar: BarTrack, pose: PoseTrack, carried_conf: float = 0.35) -> BarTrack:
    """Fill frames where the plate was not seen using the wrist plus the local wrist-to-plate offset."""
    seen = np.isfinite(bar.xy_px).all(axis=1)
    if seen.sum() < 2:
        return bar
    side = pose.side()
    wrist = pose.point(f"{side}_wrist")
    other = pose.point(f"{'r' if side == 'l' else 'l'}_wrist")
    wrist = np.where(np.isfinite(wrist), wrist, other)
    offset = bar.xy_px - wrist
    offset[~np.isfinite(offset).all(axis=1)] = np.nan
    if not np.isfinite(offset).any():
        return bar
    offset = fill_gaps(offset)
    xy, conf, radius = bar.xy_px.copy(), bar.conf.copy(), fill_gaps(bar.radius_px)
    fill = ~seen & np.isfinite(wrist).all(axis=1)
    xy[fill] = wrist[fill] + offset[fill]
    conf[fill] = carried_conf
    return BarTrack(xy_px=xy, radius_px=radius, conf=conf, aspect=bar.aspect)


def track_bar(
    frames: Iterable[np.ndarray],
    pose: PoseTrack | None = None,
    frame_height: int | None = None,
    progress=None,
) -> BarTrack:
    priors = priors_from_pose(pose) if pose is not None else None
    cands, used = [], []
    for i, frame in enumerate(frames):
        if priors is not None:
            p = priors[i]
        else:
            hgt = frame_height or frame.shape[0]
            p = Prior(0.04 * hgt, 0.22 * hgt)
        cands.append(propose(frame, p))
        used.append(p)
        if progress:
            progress(i)
    bar = link(cands, used)
    if pose is not None:
        bar = carry_with_hands(bar, pose)
    return bar
