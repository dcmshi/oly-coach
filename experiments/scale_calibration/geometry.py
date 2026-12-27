"""From image points to metres with a tilted pinhole camera standing on the lifter's floor.

A pixel is a ray. In axes that follow gravity a ray has a sideways slope `side` and an upward slope
`up`, both per metre of level distance, so a point at level distance d from the camera is at height
c + up * d, with c the camera's height. All that tilt and focal length do is turn pixels into slopes.
Everything else is finding c and d:

- lifter: the ankles and the top of the head of someone of known height, standing, are two known
  heights at one distance, which gives both c and d. With c known the ankles alone give d in any frame.
- plate: a disc of radius 0.225 m that looks r px tall is f * 0.225 / r along the optical axis.
- floor: a bar on the floor with full-size plates has its centre 0.225 m up.
- bar: the two plate stacks are a known length apart on a level bar.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from room import rotation
from scipy.optimize import least_squares

from oly_coach.signal import fill_gaps
from oly_coach.types import PoseTrack

R = 0.225  # plate radius, and so the height of a bar resting on the floor
SHOE = 0.02
ANKLE = 0.04  # ankle joint above the sole, as a share of stature (as in trackers/barbell.py)


@dataclass
class Camera:
    f: float
    pitch: float  # degrees, + = looks up
    roll: float
    size: tuple[float, float]
    height: float = np.nan

    def slopes(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rot = rotation(np.radians(self.pitch), np.radians(self.roll), 0.0)
        w, h = self.size
        ray = np.stack([(xy[..., 0] - w / 2) / self.f, (h / 2 - xy[..., 1]) / self.f, np.ones(xy.shape[:-1])], -1) @ rot
        return ray[..., 0] / ray[..., 2], ray[..., 1] / ray[..., 2]

    def axial(self, up: np.ndarray, side: np.ndarray) -> np.ndarray:
        """Distance along the optical axis per metre of level distance."""
        rot = rotation(np.radians(self.pitch), np.radians(self.roll), 0.0)
        return side * rot[2, 0] + up * rot[2, 1] + rot[2, 2]


def quiet_median(x: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmedian(x)) if np.size(x) else np.nan


def body(pose: PoseTrack, cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """(N,) upward slope of the rays to the head and to the middle of the ankles."""
    head = cam.slopes(pose.point("head"))[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ankle = np.nanmean([cam.slopes(pose.point(f"{s}_ankle"))[1] for s in "lr"], axis=0)
    return head, ankle


def standing(head: np.ndarray, ankle: np.ndarray) -> np.ndarray:
    """Frames in which the lifter is upright: tallest, at the distance their feet are at.

    Height over depth, (head - ankle) / -ankle, does not change as the lifter walks nearer or away, so
    unlike a height in pixels its top end is not taken by whoever stood closest to the lens.
    """
    tall = (head - ankle) / np.maximum(-ankle, 1e-3)
    ok = np.isfinite(tall) & (ankle < -0.05)
    if ok.sum() < 10:
        return np.zeros(len(head), bool)
    home = np.median(ankle[ok])
    ok &= np.abs(ankle - home) < 0.12 * abs(home)
    top = np.percentile(tall[ok], 90)
    return ok & (tall > 0.97 * top) & (tall < 1.03 * top)


def from_lifter(pose: PoseTrack, cam: Camera, height: float) -> tuple[float, float, np.ndarray]:
    """Camera height, its spread over standing frames, and the lifter's level distance in every frame."""
    head, ankle = body(pose, cam)
    up = standing(head, ankle)
    low, high = ANKLE * height + SHOE, height + SHOE
    d = (high - low) / (head - ankle)
    c = low - d * ankle
    if not up.any():
        return np.nan, np.nan, np.full(len(head), np.nan)
    c0 = float(np.median(c[up]))
    return c0, float(np.std(c[up])), (low - c0) / np.where(ankle < -0.05, ankle, np.nan)


def steady(d: np.ndarray, fps: float, seconds: float = 2.0) -> np.ndarray:
    """Running median that a jump of the feet or a raised heel does not disturb; ends and gaps filled."""
    half = int(seconds * fps / 2)
    out = np.array([quiet_median(d[max(0, t - half): t + half + 1]) for t in range(len(d))])
    return fill_gaps(out)


def plates_as_ruler(near: np.ndarray, far: np.ndarray, cam: Camera, apart: float) -> np.ndarray:
    """(N,) height of the bar above the camera, + = above, from the two plate centres alone.

    Both centres are at one height e over the camera and at level distances e/up1 and e/up2; what e
    is follows from the distance between them. Says nothing when the bar is level with the lens.
    """
    a1, u1 = cam.slopes(near)
    a2, u2 = cam.slopes(far)
    with np.errstate(all="ignore"):
        size = apart / np.hypot(a1 / u1 - a2 / u2, 1 / u1 - 1 / u2)
        good = (np.sign(u1) == np.sign(u2)) & (np.minimum(np.abs(u1), np.abs(u2)) > 0.08)
    return np.where(good, np.sign(u1) * size, np.nan)


def fit_without_room(rows: dict[str, np.ndarray], f: float, size: tuple[float, float], height: float,
                     use_top_radius: bool = True) -> tuple[Camera, float, float]:
    """Pitch, camera height and distance from the lifter and the plates only, at a given focal length.

    `rows` holds image points as (2,) arrays: head and ankle standing, bar on the floor and overhead, and the
    bar's radius at both (`r_floor`, `r_top`), at the depth of the middle of the bar. Returns the
    camera, the distance, and the root mean square misfit in pixels.
    """
    low, high = ANKLE * height + SHOE, height + SHOE

    def miss(p: np.ndarray) -> np.ndarray:
        cam = Camera(f, p[0], 0.0, size)
        c, d = p[1], p[2]
        out = []
        for name, h in (("ankle", low), ("head", high), ("floor", R)):
            if np.isfinite(rows[name]).all():
                out.append((c + d * cam.slopes(rows[name])[1] - h) * f / d)
        for name, at in (("r_floor", "floor"), ("r_top", "top")):
            if (name == "r_top" and not use_top_radius) or not np.isfinite(rows[name]) or not np.isfinite(rows[at]).all():
                continue
            side, up = cam.slopes(rows[at])
            out.append(f * R / (d * cam.axial(up, side)) - rows[name])
        return np.array(out)

    got = least_squares(miss, np.array([0.0, 1.0, f * 1.7 / 950]), x_scale=np.array([5.0, 0.3, 1.0]),
                        bounds=([-40, 0.02, 0.8], [40, 2.5, 12]), loss="soft_l1", f_scale=4.0)
    cam = Camera(f, float(got.x[0]), 0.0, size, float(got.x[1]))
    return cam, float(got.x[2]), float(np.sqrt(np.mean(miss(got.x) ** 2)))
