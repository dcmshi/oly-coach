"""How far the bar goes forward and back, from a camera that is off to one side, and how well that is known.

What is wanted is travel along the lifter's forward direction. What the picture has is travel across
it. For a camera an angle a off side-on, a metre forward shows as cos(a) of a metre, and so three other
things have to be told apart from it (docs/how-it-works.md has the derivation):

- the camera's own roll, which turns height into sideways travel. `camera.py` reads it from the room;
- the lifter shifting sideways, along the bar. A metre of that looks like tan(a) of a metre forward. One
  picture of the bar cannot tell the two apart, but the feet can: they are on the floor, and
  a point on the floor has one place for each place in the picture;
- the bar turning about the vertical. That moves its two plates apart or together in the picture and
  leaves the middle where it was, so it is seen on its own.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

from .kinematics import BarKinematics, metres_per_pixel
from .signal import fill_gaps, smooth
from .trackers.barbell import PLATE_SEPARATION_M
from .types import BarTrack, PoseTrack, RepAnalysis

SIDE_ON = 0.85  # view aspect down to which horizontal travel counts as measured: 32 degrees off side-on
FARTHEST_DEG = 50.0  # beyond this off side-on, whatever hides part of a plate for a moment moves the bar several cm
TURN_FROM_DEG = 25.0  # nearer to side-on than this, the plates' spacing hardly says which way the bar points
POINTS = 20  # points of the exported path in each phase

# One standard error of each part of a forward distance. The first is the plates' centres, after filtering; the
# tilt is what is left after the room's uprights were used, or a phone set down by eye if they could not be.
PLATE_M = 0.006
TILT_DEG, TILT_UNKNOWN_DEG = 0.3, 1.5
PLANTED_M, LANDED_M = 0.010, 0.015  # sideways shift not accounted for, before and after the feet have moved


def _median(x: np.ndarray, t: int, half: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x[max(0, t - half): t + half + 1], axis=0)


@dataclass
class Horizontal:
    """What the horizontal numbers of one clip rest on."""

    k: BarKinematics
    quality: str  # "measured" | "approximate" | "left_out"
    why: str  # why they are left out; empty otherwise
    feet: np.ndarray | None = None  # (N, 2) middle of both feet as a level camera sees it, pixels right and below the horizon
    bar: np.ndarray | None = None  # (N, 2) the middle of the bar, likewise
    yaw: np.ndarray | None = None  # (N,) degrees the bar is turned to the lifter's left, about its usual heading

    def margin(self, rise: float, landed: bool = False) -> float:
        """Two standard errors, in metres, of a forward distance measured over `rise` metres of bar travel."""
        a = self.k.off_side
        tilt = np.tan(np.radians(TILT_DEG if self.k.camera is not None else TILT_UNKNOWN_DEG))
        parts = (PLATE_M / np.cos(a), abs(rise) * tilt / np.cos(a), (LANDED_M if landed else PLANTED_M) * np.tan(a))
        return 2.0 * float(np.linalg.norm(parts))

    def step(self, start: int, t: int, half: int = 2) -> tuple[float, float] | None:
        """(forward, toward the nearer plate) in metres that the feet moved over the floor between two frames.

        A point on the floor is as far away as it is close to the horizon, so where the feet are in the picture
        gives both. None if a foot was not seen, or without the camera's tilt.
        """
        k, cam = self.k, self.k.camera
        if self.feet is None or cam is None or not k.near:
            return None
        a, b = _median(self.feet, start, 4), _median(self.feet, t, half)
        if not np.isfinite([*a, *b]).all() or min(a[1], b[1]) < 0.05 * cam.focal:
            return None
        away = k.m_per_px * cam.focal
        then = away * a[1] / b[1]
        across, deeper = (b[0] * then - a[0] * away) / cam.focal, then - away
        c, s = np.cos(k.off_side), np.sin(k.off_side)
        return float(k.facing * (across * c + deeper * k.near * s)), float(across * k.near * s - deeper * c)

    def ahead_of_feet(self, t: int, half: int = 2) -> float | None:
        """Metres the bar is in front of the middle of the feet at a frame. None if that cannot be seen."""
        k = self.k
        if self.feet is None or self.bar is None or k.camera is None or not k.near or self.quality == "left_out":
            return None
        foot, bar = _median(self.feet, t, 2), _median(self.bar, t, half)
        if not np.isfinite([foot[0], bar[0]]).all():
            return None
        f = k.camera.focal
        ahead = k.facing * k.near * np.sin(k.off_side)
        return float(k.m_per_px * (bar[0] - foot[0]) / (k.facing * np.cos(k.off_side) - bar[0] / f * ahead))

    def rep(self, ev: dict[str, int]) -> BarKinematics:
        """The kinematics with the sideways shift of the lifter during this rep taken out of `fwd`.

        The feet are planted up to peak bar speed and have landed by the top of the pull (the catch, in a
        jerk). The bar goes with them, so their shift is spread over the time between.
        """
        k = self.k
        moves: list[tuple[int, list[int]]] = []  # when the feet leave the floor, and when they are down again
        if "liftoff" in ev:
            moves.append((ev["peak_velocity"], [ev["peak_height"], ev["catch"], ev["recovery_end"]]))
        if "jerk_dip_start" in ev:
            moves.append((ev["jerk_peak_velocity"], [ev["jerk_catch"], ev["jerk_end"]]))
        if not moves:
            return k
        start = ev.get("liftoff", ev.get("jerk_dip_start", 0))
        at, by = [start], [0.0]
        for leave, stops in moves:
            if leave > at[-1]:  # planted since the last stop
                at.append(leave)
                by.append(by[-1])
            for t in stops:
                moved = self.step(start, t)
                if moved is not None and t > at[-1] and abs(moved[1]) < 0.25:  # more, and it is a foot misplaced, not a step
                    at.append(t)
                    by.append(moved[1])
        if not any(by):
            return k
        return replace(k, fwd=k.fwd - k.sideways_lever * np.interp(np.arange(len(k.fwd)), at, by))

    def turn(self, start: int, t: int) -> float | None:
        """Degrees the bar has turned about the vertical since `start`, + = to the lifter's left (right end leading)."""
        if self.yaw is None:
            return None
        a, b = _median(self.yaw, start, 3), _median(self.yaw, t, 2)
        return float(b - a) if np.isfinite([a, b]).all() else None


def horizontal(k: BarKinematics, bar: BarTrack, pose: PoseTrack | None, in_rep: np.ndarray | None = None) -> Horizontal:
    """What can be said about forward and backward travel in this clip. `in_rep` marks the frames inside lifts."""
    quality, why = "measured", ""
    if k.view_aspect < SIDE_ON:
        seen = bar.conf > 0.5
        share = float(seen[in_rep].mean()) if in_rep is not None and in_rep.any() else float(seen.mean())
        quality = "approximate"
        if not k.near:
            quality, why = "left_out", "only one plate was followed, and from this angle it takes both to place the bar"
        elif np.degrees(k.off_side) > FARTHEST_DEG:
            quality, why = "left_out", "the angle is too great"
        elif share < 0.7:
            quality, why = "left_out", "the plates were not seen for enough of the lift"
    h = Horizontal(k, quality, why)
    if k.camera is None:
        return h
    if pose is not None:
        points = [k.camera.level(pose.point(f"{s}_{part}")) for s in "lr" for part in ("heel", "big_toe")]
        h.feet = np.mean(points, axis=0)  # NaN where any of them is not seen: half a foot is not in the middle of two
        h.bar = k.camera.level(fill_gaps(bar.xy_px, max_gap=15))
    if bar.plates_px is not None and k.near and quality != "left_out" and np.degrees(k.off_side) >= TURN_FROM_DEG:
        h.yaw = _heading(k, bar, in_rep)
    return h


def _heading(k: BarKinematics, bar: BarTrack, in_rep: np.ndarray | None) -> np.ndarray | None:
    """`Horizontal.yaw`, or None without enough frames with both plates.

    The plates are sin(angle off side-on) of the bar's length apart across the picture, so a bar that turns
    brings them together or takes them apart. Whether one end is higher is not read: how much lower the
    farther plate looks changes with height through perspective too, and a tilt that comes on as the bar goes
    up cannot be told from it (tried on made-up lifts, 5 cm read as 1).
    """
    assert k.camera is not None and bar.plates_px is not None
    near, far = k.camera.level(bar.plates_px[:, 0]), k.camera.level(bar.plates_px[:, 1])
    apart = np.abs(near[:, 0] - far[:, 0])
    ok = np.isfinite(apart) & (in_rep if in_rep is not None else True)
    if ok.sum() < 30:
        return None
    ratio = apart * metres_per_pixel(bar) / PLATE_SEPARATION_M  # in the plates' own scale, as the viewing angle is found
    fps = 1.0 / (k.t[1] - k.t[0])
    ratio[~np.isfinite(ratio)] = np.nan
    ratio = smooth(ratio, fps, 4.0)
    with np.errstate(invalid="ignore"):
        ratio[ratio > 0.98] = np.nan  # as good as end-on: the distance no longer changes with the angle
        # with the nearer plate on the right, plates farther apart mean a turn to the left, whichever way the lifter faces
        return np.degrees(np.arcsin(ratio)) * k.near


# ----------------------------------------------------------------------------- the path itself


PHASES = ("liftoff", "peak_velocity", "peak_height", "catch", "recovery_end", "jerk_dip_start", "jerk_dip_bottom",
          "jerk_peak_velocity", "jerk_peak_height", "jerk_catch", "jerk_end")
SQUAT_PHASES = ("descent_start", "bottom", "ascent_end")


def exported(ev: dict[str, int], k: BarKinematics) -> dict:
    """The rep's path for drawing: metres forward of and above its start, `POINTS` points in each phase.

    A phase runs from one event to the next; its points are evenly spaced in time, so the same index is the
    same moment of every rep. The last point is the last event.
    """
    names = [n for n in (SQUAT_PHASES if "descent_start" in ev else PHASES) if n in ev]
    names = [n for i, n in enumerate(names) if i == 0 or ev[n] >= ev[names[i - 1]]]
    at = [np.linspace(ev[a], ev[b], POINTS, endpoint=False) for a, b in pairwise(names)]
    frames = np.concatenate([*at, [float(ev[names[-1]])]])
    i, start = np.arange(len(k.fwd)), ev[names[0]]
    return {"phases": names, "points_per_phase": POINTS,
            "forward_m": [round(float(v), 4) for v in np.interp(frames, i, k.fwd) - k.fwd[start]],
            "height_m": [round(float(v), 4) for v in np.interp(frames, i, k.y) - k.y[start]]}


def deviation(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Furthest the bar goes in front of and behind the vertical line through its start, and how high up."""
    f, b = int(np.argmax(x)), int(np.argmin(x))
    return {"path_max_forward_m": max(0.0, float(x[f])), "path_max_forward_height_m": float(y[f]),
            "path_max_backward_m": max(0.0, float(-x[b])), "path_max_backward_height_m": float(y[b])}


def consistency(reps: Sequence[RepAnalysis], paths: Sequence[BarKinematics]) -> dict:
    """How alike the paths of a clip's reps are: their spread at matched heights, and at the catch.

    Compared from the start of the rep to the top of the pull, of the drive, or to the bottom of the
    squat, every 5 cm of height. The spread is the standard deviation between reps. Needs three. In a clip
    of cleans and jerks only one of the two parts is compared, and `of` says which.
    """
    spans = (("liftoff", "peak_height", "catch", "cleans"), ("jerk_dip_bottom", "jerk_peak_height", "jerk_catch", "jerks"),
             ("descent_start", "bottom", "bottom", "reps"))
    for start, top, caught, compared in spans:
        part = compared
        same = [(r.events, k) for r, k in zip(reps, paths) if not r.failed and {start, top, caught} <= r.events.keys()]
        if len(same) >= 3:
            break
    else:
        return {}
    curves, reach = [], []
    for ev, k in same:
        s = slice(ev[start], ev[top] + 1)
        x, y = k.fwd[s] - k.fwd[ev[start]], np.abs(k.y[s] - k.y[ev[start]])
        up = np.maximum.accumulate(y)
        first = np.concatenate([[True], np.diff(up) > 1e-6])
        curves.append((up[first], x[first]))
        reach.append(up[-1])
    heights = np.arange(0.05, min(reach), 0.05)
    both = all(any(e in r.events for r in reps) for e in ("liftoff", "jerk_dip_start"))
    out: dict = {"reps": float(len(same)), "of": part if both else "reps"}
    if len(heights):
        spread = np.std([np.interp(heights, y, x) for y, x in curves], axis=0, ddof=1)
        out |= {"path_spread_m": float(np.sqrt(np.mean(spread ** 2))), "path_spread_max_m": float(spread.max()),
                "path_spread_max_height_m": float(heights[int(spread.argmax())])}
    ends = [float(k.fwd[ev[caught]] - k.fwd[ev[start]]) for ev, k in same]
    out["catch_spread_m"] = float(np.std(ends, ddof=1))
    return out
