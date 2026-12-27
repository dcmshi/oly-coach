"""Track the barbell through a video by finding its plates.

Each frame proposes plate candidates, either from the learned detector (trackers/plates.py)
when a model is present, or with no trained model at all: ellipses fitted to image edges in
the size range a 450 mm plate should have, scored by how much edge lies on them. A Viterbi
pass links candidates into smooth tracks, judged relative to the hands (the lifter is
holding the bar), one track per side of the grip. The plate tracks and the wrists are then
fused into one bar-centre track.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..signal import fill_gaps
from ..types import SHAFT_CONF, BarTrack, PoseTrack
from .shaft import height_at

WORK_SIDE = 960  # detection runs on frames downscaled to this long side
MAX_CANDIDATES = 8
MISS_COST = 1.2
CIRCLE_SIZES = (0.6, 1.6)  # smallest and largest plate looked for, over what the lifter's height leads one to expect
PLATE_SIZES = (0.5, 2.3)  # the same for the learned detector, see priors_from_pose
PAIR_SHARE = 0.5  # two plate tracks replace a single one only if they cover at least this share of its frames
LINE_AGREES = 0.9  # share of the frames with a plate in which the shaft line has to pass where the plates put the bar
PLATE_SEPARATION_M = 1.36  # centre to centre of the innermost plates on an Olympic bar
BAR_LENGTH_M = 2.2  # men's bar, tip to tip; the women's is 2.01
_ANGLES = np.linspace(0, 2 * np.pi, 64, endpoint=False)
_COS, _SIN = np.cos(_ANGLES), np.sin(_ANGLES)


@dataclass
class Prior:
    """Where and how big the plate should be in one frame (full-resolution pixels)."""

    r_min: float
    r_max: float
    hands: np.ndarray | None = None  # (H, 2) wrist positions, or None
    r_expected: float | None = None
    grip: np.ndarray | None = None  # (2,) gap-filled midpoint of the wrists: where the bar is held


def stature_px(pose: PoseTrack) -> float:
    """Standing height in pixels: ankle to top of head when the lifter is upright on the platform.

    Only frames with the feet where they are for most of the clip count, so walking up to
    the camera to start or stop the recording does not inflate it.
    """
    head = pose.point("head")[:, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ank = np.nanmean([pose.point("l_ankle")[:, 1], pose.point("r_ankle")[:, 1]], axis=0)
    h = ank - head
    ok = np.isfinite(h)
    if not ok.any():
        raise ValueError("pose never found the lifter's head and ankles")
    home = np.median(ank[ok])
    spread = 0.08 * np.percentile(h[ok], 75)
    on_platform = ok & (np.abs(ank - home) < spread)
    h = h[on_platform] if on_platform.sum() >= 10 else h[ok]
    return float(np.percentile(h, 90)) / 0.96  # ankle joint sits ~4% of stature above the floor


def expected_radius(pose: PoseTrack, assumed_stature_m: float = 1.70) -> float:
    """Radius in pixels of a full-size plate as far from the camera as the lifter is, from their height in the image."""
    return 0.225 / assumed_stature_m * stature_px(pose)


def priors_from_pose(pose: PoseTrack, assumed_stature_m: float = 1.70, sizes: tuple[float, float] = CIRCLE_SIZES) -> list[Prior]:
    """What to look for in each frame. `sizes` is the range of radii, relative to the expected one.

    The plates are 0.7 m to either side of the lifter. Filmed side-on from 1.5 to 2 m, as in a crowded
    gym, the nearer one looks 1.5 to 1.9 times the size it would beside them, and more if the lifter is shorter
    than assumed. The farther one looks 0.7 times, and an iron plate can be two thirds of the size of a bumper. That
    is the range of PLATE_SIZES (lower still, and the rings inside a bumper pass for plates). Ellipses fitted to edges need the narrower CIRCLE_SIZES, because every round
    thing in the room is a candidate there; the learned detector has already said that what it found is a plate.
    """
    r_exp = expected_radius(pose, assumed_stature_m)
    wrists = [pose.point(f"{s}_wrist") for s in "lr"]
    filled = [fill_gaps(w, max_gap=15) for w in wrists]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        grip = np.nanmean(filled, axis=0)
    out = []
    for i in range(len(pose)):
        hands = np.array([w[i] for w in wrists])
        hands = hands[np.isfinite(hands).all(axis=1)]
        if not len(hands) and np.isfinite(grip[i]).all():
            hands = grip[i][None]
        out.append(Prior(sizes[0] * r_exp, sizes[1] * r_exp, hands if len(hands) else None, r_exp,
                         grip[i] if np.isfinite(grip[i]).all() else None))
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
    x, y, a = e[0], e[1], e[2]
    if not np.isfinite([x, y, a]).all():
        return None
    box = 1.25 * a + 4  # only edge pixels that could lie on this ellipse
    edges_xy = edges_xy[(np.abs(edges_xy[:, 0] - x) < box) & (np.abs(edges_xy[:, 1] - y) < box)]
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


@dataclass
class Background:
    """Edge gradients of the empty scene (temporal median), at detection resolution."""

    gx: np.ndarray
    gy: np.ndarray
    blur: np.ndarray  # the smoothed grey image itself, for telling moving pixels from still ones
    bgr: np.ndarray | None = None  # colour median at full resolution, for the learned detector
    plates: np.ndarray | None = None  # plates the learned detector finds in the empty scene


def _work_gray(frame: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    s = min(1.0, WORK_SIDE / max(h, w))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if s < 1.0:
        gray = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return gray, s


def background_model(path, samples: int = 40, detector=None) -> Background | None:
    """Median of frames spread through the clip: what the fixed camera sees when nothing moves.

    Plates stored on racks are in it; the bar being lifted is not (except where it rests).
    """
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    grays, colour = [], []
    for i in np.linspace(0, max(0, n - 1), min(samples, max(1, n))).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            grays.append(_work_gray(frame)[0])
            if detector is not None:
                colour.append(frame)
    cap.release()
    if len(grays) < 5:
        return None
    blur = cv2.GaussianBlur(np.median(np.stack(grays), axis=0).astype(np.uint8), (0, 0), 1.5)
    bg = Background(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3), blur)
    if detector is not None:
        bg.bgr = np.median(np.stack(colour[::2]), axis=0).astype(np.uint8)
        bg.plates = detector(bg.bgr)
    return bg


def _box_iou(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """IoU of two (cx, cy, w, h) boxes."""
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def propose_learned(frame: np.ndarray, prior: Prior, detector, background: Background | None = None) -> np.ndarray:
    """Same output as `propose`, from the learned plate detector.

    A plate's box is as tall as the plate's diameter (its ellipse's major axis is near
    vertical) and as wide as the foreshortened one, so height/2 is the radius and
    width/height the aspect. A detection that coincides with a plate found in the empty
    scene is flagged static: it is parked on a rack, or the bar has not moved yet.
    """
    rows = []
    for cx, cy, w, h, score in detector(frame):
        a = max(w, h) / 2
        if not prior.r_min <= a <= prior.r_max:
            continue
        far = prior.hands is not None and prior.r_expected and (
            np.min(np.linalg.norm(prior.hands - (cx, cy), axis=1)) > 3.5 * prior.r_expected
        )
        if far:
            continue
        static = 0.0
        if background is not None and background.plates is not None:
            static = float(any(_box_iou((cx, cy, w, h), b) > 0.5 for b in background.plates))
        rows.append((cx, cy, a, 0.5 + 0.5 * score, min(w, h) / max(w, h), static))
    return np.array(rows, dtype=float).reshape(-1, 6)


def propose(frame: np.ndarray, prior: Prior, background: Background | None = None) -> np.ndarray:
    """Plate candidates for one frame as rows of (x, y, semi-major, support, aspect, static) in full-res pixels.

    `static` is 1 when the same ellipse is also present in the background model.

    A plate seen from off to the side is an ellipse with a near-vertical major axis,
    whose length is still the true diameter. Seeds come from circle Hough votes and
    from edge contours; each is refit to nearby edge pixels and scored by edge support.
    """
    gray, s = _work_gray(frame)
    r_min, r_max = max(4, int(prior.r_min * s)), max(6, int(np.ceil(prior.r_max * s)))
    empty = np.empty((0, 6))

    # restrict to a window around the hands when we know where they are
    x0 = y0 = 0
    if prior.hands is not None:
        reach = 3.5 * (prior.r_expected or prior.r_max) * s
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

    def fit(edge_img: np.ndarray) -> list[tuple]:
        edges_xy = np.argwhere(edge_img > 0)[:, ::-1].astype(np.float32)
        if len(edges_xy) < 24:
            return []
        seeds: list[tuple] = []
        contours, _ = cv2.findContours(edge_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in sorted(contours, key=len, reverse=True)[:25]:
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

        hits = [c for c in map(accept, seeds) if c is not None]
        if not any(c[3] >= 0.5 for c in hits):  # circle Hough is slow, so only when contours found nothing
            circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=2, minDist=r_min, param1=100, param2=28,
                                       minRadius=r_min, maxRadius=r_max)
            if circles is not None:
                hits += [c for c in map(accept, [(x, y, r, r, 0.0) for x, y, r in circles[0][:8]]) if c is not None]
        # Bumper plates have raised inner rings that fit as well as the rim does. Grow each
        # hit outward about its own centre and let the refit snap to any larger ring.
        for x, y, a, _, _, b, th in list(hits):
            for grow in (1.12, 1.25, 1.4, 1.6):
                c = accept((x, y, a * grow, b * grow, th))
                if c is not None and c[2] > 1.05 * a:
                    hits.append(c)
        return hits

    # Look at moving edges first: that drops every plate parked on a rack, and most clutter.
    # Fall back to all edges when nothing convincing is moving (the bar at rest before a lift).
    found: list[tuple] = []
    if background is not None:
        bg = background.blur[y0: y0 + blur.shape[0], x0: x0 + blur.shape[1]]
        moving = cv2.dilate((cv2.absdiff(blur, bg) > 22).astype(np.uint8), np.ones((7, 7), np.uint8))
        found = fit(edges * moving)
    if not any(c[3] >= 0.5 for c in found):
        found += fit(edges)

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
    rows = []
    for x, y, a, sup, aspect, b, th in kept[:MAX_CANDIDATES]:
        static = 0.0
        if background is not None:
            static = float(ellipse_support(background.gx, background.gy, x + x0, y + y0, a, b, th) >= 0.4)
        rows.append((x, y, a, sup, aspect, static))
    out = np.array(rows).reshape(-1, 6)
    out[:, 0] = (out[:, 0] + x0) / s
    out[:, 1] = (out[:, 1] + y0) / s
    out[:, 2] /= s
    return out


def _unary(c: np.ndarray, prior: Prior) -> float:
    cost = 1.0 - c[3] + 0.6 * c[5]  # things that are part of the empty scene are probably not the bar
    if prior.hands is not None and prior.r_expected:
        d = np.min(np.linalg.norm(prior.hands - c[:2], axis=1)) / prior.r_expected
        cost += 0.4 * max(0.0, d - 1.5)
        cost += 0.5 * abs(np.log(c[2] / prior.r_expected))
    return cost


def link(candidates: list[np.ndarray], priors: list[Prior]) -> BarTrack:
    """Viterbi over per-frame candidates plus a 'not visible' state.

    When the hands are known, smoothness is judged on the plate's position *relative to
    the hands*: the bar being lifted moves with them, while the plates stored on the
    racks behind the lifter do not, however plate-like they look.
    """
    n = len(candidates)
    xy = np.full((n, 2), np.nan)
    radius = np.full(n, np.nan)
    aspect = np.full(n, np.nan)
    conf = np.zeros(n)
    # each state: (cost, x, y, r, back-pointer, candidate index or -1, frame last seen)
    prev: list[tuple] = [(0.0, np.nan, np.nan, np.nan, -1, -1, -1)]
    history = []
    for t in range(n):
        cur = []
        scale = priors[t].r_expected or (0.5 * (priors[t].r_min + priors[t].r_max))
        grip = priors[t].grip
        for j, c in enumerate(candidates[t]):
            u = _unary(c, priors[t])
            best_cost, best_i = np.inf, 0
            for i, p in enumerate(prev):
                trans = 0.0
                if np.isfinite(p[1]):
                    dx, dy = c[0] - p[1], c[1] - p[2]
                    d = np.hypot(dx, dy) / scale  # the bar at rest stays put...
                    g0 = priors[p[6]].grip if p[6] >= 0 else None
                    if grip is not None and g0 is not None:  # ...and in the hands it moves with them
                        d = min(d, np.hypot(dx - (grip[0] - g0[0]), dy - (grip[1] - g0[1])) / scale)
                    trans = min(6.0, 1.5 * d * d) + 2.0 * abs(np.log(c[2] / p[3]))
                if p[0] + trans < best_cost:
                    best_cost, best_i = p[0] + trans, i
            cur.append((best_cost + u, c[0], c[1], c[2], best_i, j, t))
        i = int(np.argmin([p[0] for p in prev]))
        cur.append((prev[i][0] + MISS_COST, prev[i][1], prev[i][2], prev[i][3], i, -1, prev[i][6]))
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


def _grip(pose: PoseTrack) -> np.ndarray:
    """(N, 2) midpoint of the wrists, short gaps filled: where the bar is held."""
    wrists = [fill_gaps(pose.point(f"{s}_wrist"), max_gap=15) for s in "lr"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(wrists, axis=0)


def _median_filter(x: np.ndarray, half: int) -> np.ndarray:
    """Running median over 2*half+1 samples, per column, ignoring NaNs. NaN where the window is empty."""
    out = np.full_like(x, np.nan, dtype=float)
    for t in range(len(x)):
        w = x[max(0, t - half): t + half + 1]
        ok = np.isfinite(w).all(axis=1)
        if ok.any():
            out[t] = np.median(w[ok], axis=0)
    return out


def _slow_offset(plate_xy: np.ndarray, grip: np.ndarray, half: int) -> np.ndarray:
    """Plate-minus-grip, median-filtered over about a second and interpolated through gaps.

    It changes only with perspective as the bar travels, so the slow version is the geometry
    and whatever is left over frame to frame is keypoint jitter.
    """
    off = plate_xy - grip
    ok = np.isfinite(off).all(axis=1)
    out = np.full_like(off, np.nan)
    for t in np.flatnonzero(ok):
        w = off[max(0, t - half): t + half + 1]
        out[t] = np.nanmedian(w[np.isfinite(w).all(axis=1)], axis=0)
    return fill_gaps(out)


def _hands_per_plate(plate_xy: np.ndarray, grip: np.ndarray, r: float, limits=(0.5, 1.4)) -> float | None:
    """How far the hands travel in the image for each pixel a lone plate travels: 1 from side-on.

    Off side-on the plate is nearer the lens than the hands, or farther, and moves more, or less.
    With one plate there is no second size to compare, so this is read from the lift itself, as
    the slope of hand height against plate height. None unless the bar travelled far enough and
    the two moved together closely enough for the slope to mean something. The limits go with the
    sizes a plate may have: one that is nearly twice as large as it would be beside the hands gives about 0.5.
    """
    ok = np.isfinite(plate_xy).all(axis=1) & np.isfinite(grip).all(axis=1)
    if ok.sum() < 30 or not np.isfinite(r):
        return None
    x, y = plate_xy[ok, 1], grip[ok, 1]
    if np.ptp(x) < 3.0 * r:
        return None
    slope, cut = np.polyfit(x, y, 1)
    left = y - (slope * x + cut)
    keep = np.abs(left - np.median(left)) <= 3.0 * max(1.4826 * float(np.median(np.abs(left - np.median(left)))), 1.0)
    if keep.sum() < 30 or np.ptp(x[keep]) < 3.0 * r:
        return None
    slope, cut = np.polyfit(x[keep], y[keep], 1)
    if np.corrcoef(x[keep], y[keep])[0, 1] < 0.99:
        return None
    return float(np.clip(slope, *limits))


def without_sleeve(plates: list[BarTrack]) -> list[BarTrack]:
    """Two plate tracks with the bar's sleeve taken out of the boxes they were read from.

    Off side-on the sleeve sticks out past the nearer plate, and the detector now and then takes it
    in: mostly near the floor, hardly ever overhead. The box's centre then sits 40 px or so too far
    out, and since that depends on height it looks like the bar moving forward or back by some 5 cm
    in every lift. The sleeve is always on the outside, so the plate's inner edge is where it was,
    and the plate is half its own width out from there. A farther plate that reads narrow is half
    hidden by the lifter, who is on its inside, so there the outer edge is the good one.
    """
    if len(plates) != 2 or any(pl.aspect is None or not (pl.conf > 0.5).any() for pl in plates):
        return plates
    sizes = [float(np.nanmedian(pl.radius_px[pl.conf > 0.5])) for pl in plates]
    where = [float(np.nanmedian(pl.xy_px[pl.conf > 0.5, 0])) for pl in plates]
    out = []
    for i, pl in enumerate(plates):
        assert pl.aspect is not None
        ok = (pl.conf > 0.5) & np.isfinite(pl.aspect) & np.isfinite(pl.xy_px).all(axis=1)
        long, short = pl.radius_px, pl.aspect * pl.radius_px
        # the radius is half the box's longer side, which is its width once enough sleeve is in it
        lying = np.abs(np.log(np.where(ok, short, 1.0) / sizes[i])) < np.abs(np.log(np.where(ok, long, 1.0) / sizes[i]))
        half = np.where(lying, long, short)
        nearer = sizes[i] >= sizes[1 - i]
        off_floor = ok & (pl.xy_px[:, 1] < np.percentile(pl.xy_px[ok, 1], 95) - sizes[i]) if ok.any() else ok
        frames = off_floor if off_floor.sum() >= 20 else ok
        if not frames.any():
            out.append(pl)
            continue
        own = float(np.percentile(half[frames], 20 if nearer else 50))  # the plate's own half width
        outward = np.sign(where[i] - where[1 - i])
        shift = outward * (own - half)  # keeps the inner edge
        shift = np.where(half < own, -shift, shift) if not nearer else shift  # keeps the outer edge
        xy = pl.xy_px.copy()
        xy[ok, 0] += shift[ok]
        out.append(BarTrack(xy, pl.radius_px, pl.conf, pl.aspect, shaft_px=pl.shaft_px))
    return out


def fuse_with_hands(plates: list[BarTrack], pose: PoseTrack, fps: float = 30.0, carried_conf: float = 0.35) -> BarTrack:
    """One bar track from one or two plate tracks plus the hands.

    With both plates followed, the bar is where they say it is: each plate, brought to the scale
    of the middle of the bar, sits a fixed distance from that middle, learnt from the frames both
    were seen in. The hands are not consulted, because wrist keypoints are the least reliable
    thing in the picture once the arms are overhead and seen from behind. With one plate there
    is nothing else to anchor it to, so the bar is at (plate - its offset from the grip).
    Frames with no plate fall back to the wrists alone.
    """
    plates = without_sleeve(plates)
    grip = _grip(pose)
    n = len(grip)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        radii = np.array([np.nanmedian(pl.radius_px[pl.conf > 0.5]) if (pl.conf > 0.5).any() else np.nan for pl in plates])
    # The middle of the bar is midway between the plates in depth, and size in the image goes as
    # one over depth, so its scale is the harmonic mean of the two plate sizes.
    r = float(len(radii[np.isfinite(radii)]) / np.sum(1.0 / radii[np.isfinite(radii)])) if np.isfinite(radii).any() else np.nan
    sized = len(plates) > 1  # whether the plates could be brought to the scale of the hands
    # A plate nearer the lens than the hands travels further across the image than they do, and a
    # farther one less, in proportion to its size. Brought to the scale of the hands, the plate
    # keeps a fixed offset from them; left as it is, the offset changes all through a lift and
    # the path steps whenever one plate takes over from the other.
    gain = [r / radii[i] if np.isfinite(radii[i]) and np.isfinite(r) else 1.0 for i in range(len(plates))]
    if len(plates) == 1:
        ratio = _hands_per_plate(plates[0].xy_px, grip, r)
        sized = ratio is not None
        # The plate's size, at the depth of the hands. When that depth cannot be told the plate stays at its own: its
        # path measured in plate radii is the same either way, and only where the wrists stand in for it does it matter.
        r *= ratio or 1.0
        gain = [ratio or 1.0]
    elif len(plates) == 2 and np.isfinite(radii).all():
        # How much further off the far plate is can also be read from the lift: it travels that much
        # less than the near one. That is a measurement over hundreds of pixels, where the far
        # plate's radius is a few dozen and tends to come out small, so it is preferred when the two
        # were seen together through enough of a lift. The near plate's size then sets the scale.
        near = int(np.argmax(radii))
        far_per_near = _hands_per_plate(plates[near].xy_px, plates[1 - near].xy_px, radii[near], limits=(0.4, 1.0))
        if far_per_near is not None:
            gain[near], gain[1 - near] = 2 * far_per_near / (1 + far_per_near), 2 / (1 + far_per_near)
            r = float(radii[near] * gain[near])
    scaled = [pl.xy_px * g for pl, g in zip(plates, gain)]
    est = np.full((len(plates), n, 2), np.nan)
    both = np.isfinite(scaled[0]).all(axis=1) & np.isfinite(scaled[1]).all(axis=1) if len(plates) == 2 else np.zeros(n, bool)
    rigid = False
    from_middle: list[np.ndarray] = []  # each scaled plate's offset from the middle of the bar
    if both.sum() >= 10:
        # Two ends of one bar keep their distance. If these two do not, one of them is something else
        # (a plate in the rack, a plate half behind the lifter) and they cannot place the bar between them.
        apart = scaled[0] - scaled[1]
        loose = np.linalg.norm((apart - _slow_offset(scaled[0], np.where(both[:, None], scaled[1], np.nan),
                                                     half=int(2.0 * fps)))[both], axis=1)
        rigid = bool(np.percentile(loose, 90) < 0.6 * r)
    if rigid:
        middle = np.where(both[:, None], (scaled[0] + scaled[1]) / 2, np.nan)
        for i, at in enumerate(scaled):
            seen = np.isfinite(at).all(axis=1)
            from_middle.append(_slow_offset(at, middle, half=int(2.0 * fps)))
            est[i, seen] = (at - from_middle[i])[seen]
    elif len(plates) == 1:
        # A plate is bolted to the bar and a wrist keypoint is a guess, worst of all from the side, where the plate
        # hides the hands. So the path is the plate's, and the hands only say, once for the whole clip,
        # how far along the bar from the plate they hold it. Where the plate is seen they need not be.
        seen = np.isfinite(scaled[0]).all(axis=1)
        held = seen & np.isfinite(grip).all(axis=1)
        if held.sum() >= 5:
            est[0, seen] = scaled[0][seen] - np.median((scaled[0] - grip)[held], axis=0)
    else:
        sized = False
        # Which of the two is on the bar is not known, so neither is followed for long: the offset from the hands
        # is local, and the hands carry the slow part of the movement.
        for i, at in enumerate(scaled):
            seen = np.isfinite(at).all(axis=1) & np.isfinite(grip).all(axis=1)
            if seen.sum() < 5:
                continue
            slow = _slow_offset(np.where(seen[:, None], at, np.nan), grip, half=max(3, int(0.5 * fps)))
            # Perspective changes it with height up the picture, not across: there a slower one keeps the wrists'
            # wandering out of the forward travel.
            slow[:, 0] = _slow_offset(np.where(seen[:, None], at, np.nan), grip, half=int(4 * fps))[:, 0]
            est[i, seen] = at[seen] - slow[seen]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        xy = np.nanmean(est, axis=0)
        aspects = [np.nanmedian(pl.aspect[pl.conf > 0.5]) for pl in plates if pl.aspect is not None and (pl.conf > 0.5).any()]
    plate_seen = np.isfinite(xy).all(axis=1)
    conf = np.where(plate_seen, np.nanmax([pl.conf for pl in plates], axis=0), 0.0)
    # Short dropouts (a blurred frame or two) are bridged between the plate-based positions on
    # either side. Wrist keypoints jump by several centimetres from frame to frame when the hands
    # are half hidden, as in a front rack, so a single wrist-based sample dropped into an
    # otherwise plate-based path shows up as the bar stalling.
    bridged = fill_gaps(np.where(plate_seen[:, None], xy, np.nan), max_gap=max(1, int(0.3 * fps)))
    lead = int(np.argmax(plate_seen)) if plate_seen.any() else len(xy)
    trail = len(xy) - int(np.argmax(plate_seen[::-1])) if plate_seen.any() else 0
    bridged[:lead], bridged[trail:] = np.nan, np.nan  # only between detections, never beyond them
    short = ~plate_seen & np.isfinite(bridged).all(axis=1)
    xy[short], conf[short] = bridged[short], carried_conf
    # Longer gaps follow the wrists (median-filtered against that jitter), shifted by whatever
    # the plates said the wrists were off by on either side of the gap, so the path has no step
    # where tracking drops out or resumes.
    steady = _median_filter(grip, half=2)
    known = plate_seen | short
    fill = ~known & np.isfinite(steady).all(axis=1)
    correction = xy - steady
    correction[~known] = np.nan
    # One plate at its own depth is further from the hands the further the bar has gone, so dropping the correction would
    # move the bar by a good part of a plate at the start of every long gap: there it is carried all the way across.
    longest = None if len(plates) == 1 and not sized else int(1.5 * fps)
    correction = fill_gaps(correction, max_gap=longest) if known.any() else correction
    correction = np.where(np.isfinite(correction), correction, 0.0)
    xy[fill], conf[fill] = steady[fill] + correction[fill], carried_conf
    shaft = plates[0].shaft_px
    if shaft is not None and np.isfinite(r):
        # Where the detector also saw the shaft, the bar is on that line, whatever the wrists say: the
        # hands give where along the bar, the line gives the height. Any standing difference between
        # the line and the plate-based positions either side of the gap is carried across it, as above.
        # Where the hands were not seen either (someone walked in front), the way between the positions on
        # either side is near enough to say where along the bar.
        about = fill_gaps(xy, max_gap=int(1.5 * fps))
        placed = np.flatnonzero(np.isfinite(xy).all(axis=1))
        if len(placed):
            about[: placed[0]], about[placed[-1] + 1:] = np.nan, np.nan
        on_line = np.full_like(xy, np.nan)
        for t in np.flatnonzero(np.isfinite(shaft).all(axis=1) & np.isfinite(about).all(axis=1)):
            on_line[t] = height_at(shaft[t], about[t])
        bias = np.where(known[:, None], xy - on_line, np.nan)
        bias = fill_gaps(_median_filter(bias, half=int(fps))) if np.isfinite(bias).any() else bias
        bias = np.where(np.isfinite(bias), bias, 0.0)
        # A line on the safety bars of a rack stays where it is while the plates go up and down, so whether the lines
        # of this clip are the bar's shows in the frames that have a plate as well. If they are not, or that cannot
        # be told, they are left alone: a wrong line is worse than none.
        checked = known & np.isfinite(on_line).all(axis=1)
        agree = np.linalg.norm((xy - on_line - bias)[checked], axis=1) < 0.6 * r
        if checked.sum() >= 10 and agree.mean() >= LINE_AGREES:
            use = ~known & np.isfinite(on_line).all(axis=1) & (np.linalg.norm(on_line - about, axis=1) < 5 * r)
            xy[use], conf[use] = (on_line + bias)[use], SHAFT_CONF
    aspect = float(np.nanmean(aspects)) if aspects else 1.0
    if len(plates) == 2 and np.isfinite(r):
        # Two plates side by side in the image means the bar is seen end-on to some degree:
        # their separation is the bar's sleeve-to-sleeve length times the sine of that angle.
        # This is a sturdier measure of the viewing angle than the shape of one plate.
        both = np.isfinite(plates[0].xy_px[:, 0]) & np.isfinite(plates[1].xy_px[:, 0])
        if both.sum() >= 5:
            sep_m = float(np.median(np.abs(plates[0].xy_px[both, 0] - plates[1].xy_px[both, 0]))) * 0.225 / r
            aspect = min(aspect, float(np.cos(np.arcsin(np.clip(sep_m / PLATE_SEPARATION_M, 0.0, 1.0)))))
    elif len(plates) == 1 and np.isfinite(r):
        # The same from one plate and the hands, which are half as far apart. A box with the bar's sleeve
        # in it is nearly square from any angle, and its shape alone would pass for a side-on view.
        held = np.isfinite(plates[0].xy_px[:, 0])
        for s in "lr":
            held &= np.isfinite(pose.point(f"{s}_wrist")[:, 0])
        if held.sum() >= 5:
            out_m = float(np.median(np.abs(plates[0].xy_px[held, 0] - grip[held, 0]))) * 0.225 / r
            aspect = min(aspect, float(np.cos(np.arcsin(np.clip(2 * out_m / PLATE_SEPARATION_M, 0.0, 1.0)))))
    ends = _bar_ends(xy, from_middle, gain) if rigid else None
    pair, side = None, 0
    if rigid:
        first = int(np.argmin(gain))  # brought to the middle of the bar, the nearer plate shrinks
        pair = np.stack([plates[first].xy_px, plates[1 - first].xy_px], axis=1)
        side = int(np.sign(np.nanmedian(pair[both, 0, 0] - pair[both, 1, 0])))
    return BarTrack(xy_px=xy, radius_px=np.full(n, r), conf=conf, aspect=np.full(n, aspect), ends_px=ends, shaft_px=shaft,
                    at_lifter=bool(rigid or sized), plates_px=pair, near=side)


def _bar_ends(middle: np.ndarray, from_middle: list[np.ndarray], gain: list[float]) -> np.ndarray:
    """(N, 2, 2) image positions of the bar's two tips, from its middle and where each plate sits about it.

    A point a fraction t of the way from the middle to plate 1 (t = -1 is plate 0) is the average
    of the two plates weighted by (1 -/+ t) times their depth, and a plate's depth goes as its
    gain. The tips are past the plates, at half the bar's length over half the plate separation.
    """
    out = np.full((len(middle), 2, 2), np.nan)
    reach = BAR_LENGTH_M / PLATE_SEPARATION_M
    for j, t in enumerate((-reach, reach)):
        weight = (1 - t) * gain[0] + (1 + t) * gain[1]
        if weight > 0.2:  # less, and the tip is at or behind the lens
            out[:, j] = ((1 - t) * (middle + from_middle[0]) + (1 + t) * (middle + from_middle[1])) / weight
    return out


def _link_refined(cands: list[np.ndarray], priors: list[Prior]) -> BarTrack:
    """Link, then relink keeping only candidates of the size the first pass settled on."""
    bar = link(cands, priors)
    seen = bar.conf > 0.5
    if seen.sum() >= 10:
        # The clip's own plate size is a far tighter test than a guess from the lifter's height.
        r_ref = float(np.median(bar.radius_px[seen]))
        cands = [c[np.abs(np.log(c[:, 2] / r_ref)) < 0.25] if len(c) else c for c in cands]
        priors = [Prior(0.78 * r_ref, 1.28 * r_ref, p.hands, r_ref, p.grip) for p in priors]
        bar = link(cands, priors)
    return drop_inconsistent(bar, priors)


def track_bar(
    frames: Iterable[np.ndarray],
    pose: PoseTrack | None = None,
    frame_height: int | None = None,
    progress=None,
    background: Background | None = None,
    fps: float = 30.0,
    detector=None,
) -> BarTrack:
    return fuse(track_plates(frames, pose, frame_height, progress, background, detector), pose, fps)


def fuse(plates: list[BarTrack], pose: PoseTrack | None, fps: float = 30.0) -> BarTrack:
    """The bar track from the plate tracks `track_plates` gave: fused with the hands when there is a pose."""
    return fuse_with_hands(plates, pose, fps) if pose is not None else plates[0]


def track_plates(
    frames: Iterable[np.ndarray],
    pose: PoseTrack | None = None,
    frame_height: int | None = None,
    progress=None,
    background: Background | None = None,
    detector=None,
) -> list[BarTrack]:
    """The plate tracks before they are fused with the hands: one, or two when both plates are followed."""
    priors = priors_from_pose(pose, sizes=PLATE_SIZES if detector else CIRCLE_SIZES) if pose is not None else None
    cands, used, lines = [], [], []
    find_shaft = getattr(detector, "shaft", None)
    for i, frame in enumerate(frames):
        if priors is not None:
            p = priors[i]
        else:
            hgt = frame_height or frame.shape[0]
            p = Prior(0.04 * hgt, 0.22 * hgt)
        cands.append(propose_learned(frame, p, detector, background) if detector else propose(frame, p, background))
        used.append(p)
        # The bar passes through the hands, give or take where the wrists were put; another bar in the room does not.
        line = find_shaft(p.grip, 6 * p.r_expected if p.r_expected else None) if find_shaft else None
        lines.append(line if line is not None else np.full(5, np.nan))
        if progress:
            progress(i)
    shaft = np.array(lines).reshape(-1, 5)

    def with_shaft(tracks: list[BarTrack]) -> list[BarTrack]:
        if np.isfinite(shaft).any():
            for t in tracks:
                t.shaft_px = shaft
        return tracks

    if pose is None:
        return with_shaft([link(cands, used)])

    # Off side-on, both plates are visible, one each side of the hands, and each is hidden or
    # washed out at different times. Track them separately and fuse; side-on there is only one.
    def side(sign: int) -> list[np.ndarray]:
        out = []
        for c, p in zip(cands, used):
            if len(c) and p.grip is not None:
                c = c[sign * (c[:, 0] - p.grip[0]) > 0.4 * p.r_expected]
            elif len(c):
                c = c[:0]
            out.append(c)
        return out

    def travels(track: BarTrack) -> bool:
        """The bar gets lifted; a plate parked on a rack near the lifter never moves."""
        seen = track.conf > 0.5
        if seen.sum() < 5:
            return False
        r = float(np.median(track.radius_px[seen]))
        lo, hi = np.percentile(track.xy_px[seen], [5, 95], axis=0)
        return bool(np.max(hi - lo) > 0.5 * r)

    def follow(seen: list[np.ndarray]) -> BarTrack:
        """The best track through these candidates. Small plates on a rack are within the range of sizes too, and a track
        that starts on them stays with them, so a track of an unusual size has to be longer than any of the usual size."""
        usual = [c[(c[:, 2] >= CIRCLE_SIZES[0] * p.r_expected) & (c[:, 2] <= CIRCLE_SIZES[1] * p.r_expected)] if len(c) else c
                 for c, p in zip(seen, used)]
        tracks = [_link_refined(usual, used)]
        if sum(map(len, usual)) < sum(map(len, seen)):
            tracks.append(_link_refined(seen, used))
        return max(tracks, key=lambda t: (travels(t), int((t.conf > 0.5).sum())))

    whole = follow(cands)
    halves = [follow(side(sign)) for sign in (-1, 1)]
    halves = [h for h in halves if (h.conf > 0.5).mean() >= 0.08 and travels(h)]
    # Two tracks are better than one only if they are the bar's two plates, and then one of them is the plate the single
    # track found. Filmed side-on the near plate is in front of the hands, on neither side of them: what
    # is found to the left and right is then something else, seen now and then.
    covered = np.any([h.conf > 0.5 for h in halves], axis=0).sum() if halves else 0
    alone = (whole.conf > 0.5).sum()
    plates = halves if (len(halves) == 2 and covered >= PAIR_SHARE * alone) or covered > alone else [whole]
    return with_shaft([t for t in plates if travels(t)] or plates)


def drop_inconsistent(bar: BarTrack, priors: list[Prior], window: int = 15, tol: float = 0.6) -> BarTrack:
    """Discard detections whose position relative to the hands disagrees with its neighbours in time.

    While the bar is held, plate-minus-grip changes only slowly (with perspective). A detection
    that breaks from the local median by more than `tol` plate radii is something else.
    """
    grip = np.array([p.grip if p.grip is not None else (np.nan, np.nan) for p in priors])
    offset = bar.xy_px - grip
    ok = np.isfinite(offset).all(axis=1)
    r = float(np.nanmedian(bar.radius_px)) if np.isfinite(bar.radius_px).any() else 1.0
    xy, conf, radius = bar.xy_px.copy(), bar.conf.copy(), bar.radius_px.copy()
    aspect = bar.aspect.copy() if bar.aspect is not None else None
    for t in np.flatnonzero(ok):
        lo, hi = max(0, t - window), min(len(bar), t + window + 1)
        near = offset[lo:hi][ok[lo:hi]]
        if len(near) >= 5 and np.linalg.norm(offset[t] - np.median(near, axis=0)) > tol * r:
            xy[t], conf[t], radius[t] = np.nan, 0.0, np.nan
            if aspect is not None:
                aspect[t] = np.nan
    return BarTrack(xy_px=xy, radius_px=radius, conf=conf, aspect=aspect)
