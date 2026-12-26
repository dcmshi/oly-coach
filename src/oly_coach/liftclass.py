"""Learned lift-type classification from the lifter's pose alone.

`features()` turns a pose track into a fixed-length description of how the body moved:
where the hands spent their time relative to the body (floor, shoulders, overhead), how
they travelled between those zones, how deep the hips went, and how the arms were held.
Everything is normalised by the lifter's standing height, so it does not depend on
camera distance or resolution.

`LiftClassifier` is a small multinomial logistic regression stored as plain arrays, so
using it needs nothing beyond numpy. Train one with training/train_lift_classifier.py.
"""

from __future__ import annotations

import itertools
import os
import warnings
from pathlib import Path

import numpy as np

from .signal import fill_gaps
from .types import PoseTrack

# hand height above the ankles as a fraction of standing height
FLOOR, RACK_LO, RACK_HI, OVERHEAD = 0.30, 0.62, 0.95, 1.02
_PCT = (5, 25, 50, 75, 95)

FEATURE_NAMES = (
    [f"hand_p{p}" for p in _PCT] + [f"hip_p{p}" for p in _PCT] + [f"knee_p{p}" for p in _PCT]
    + ["t_floor", "t_mid", "t_rack", "t_overhead", "hand_range", "hip_range",
       "floor_to_overhead", "floor_to_rack", "rack_to_overhead", "rack_dips", "rises_from_floor",
       "hand_speed_p95", "hand_hip_corr", "hip_low_at_rack", "hip_low_overhead",
       "grip_width_floor", "grip_width_rack", "grip_width_overhead",
       "elbow_rise_rack", "wrist_over_shoulder_rack", "time_held_overhead", "time_at_rack_before_overhead"]
)


def _mean_lr(pose: PoseTrack, name: str, gap: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean([fill_gaps(pose.point(f"{s}_{name}"), max_gap=gap) for s in "lr"], axis=0)


def _zone(h: np.ndarray) -> np.ndarray:
    """0 floor, 1 between, 2 shoulders, 3 overhead, -1 unknown. The band between rack and overhead counts as rack."""
    z = np.full(len(h), -1)
    z[h < FLOOR] = 0
    z[(h >= FLOOR) & (h < RACK_LO)] = 1
    z[(h >= RACK_LO) & (h < OVERHEAD)] = 2
    z[h >= OVERHEAD] = 3
    z[~np.isfinite(h)] = -1
    return z


def features(pose: PoseTrack, fps: float) -> np.ndarray | None:
    """Feature vector for one clip, or None if the lifter was not seen well enough.

    `fps` is the rate of the pose samples (video fps divided by any frame step).
    """
    from .trackers.barbell import stature_px

    try:
        stature = stature_px(pose)
    except ValueError:
        return None
    gap = max(2, int(0.5 * fps))
    ankle, wrist, hip, shoulder, elbow = (_mean_lr(pose, n, gap) for n in ("ankle", "wrist", "hip", "shoulder", "elbow"))
    # only frames with the lifter standing where they lift: not walking to or from the camera
    home = np.nanmedian(ankle[:, 1])
    on = np.isfinite(ankle[:, 1]) & (np.abs(ankle[:, 1] - home) < 0.08 * stature) & np.isfinite(wrist[:, 1])
    if on.sum() < max(10, int(2 * fps)):
        return None
    hand = np.where(on, (ankle[:, 1] - wrist[:, 1]) / stature, np.nan)
    hips = np.where(on, (ankle[:, 1] - hip[:, 1]) / stature, np.nan)
    knee = np.full(len(pose), np.nan)
    for s in "lr":
        a, b, c = (pose.point(f"{s}_{n}") for n in ("hip", "knee", "ankle"))
        v1, v2 = a - b, c - b
        ang = np.degrees(np.arccos(np.clip(np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9), -1, 1)))
        knee = np.fmin(knee, ang)
    knee = np.where(on, knee, np.nan)
    zone = _zone(hand)
    known = zone >= 0

    def pct(x: np.ndarray) -> list[float]:
        x = x[np.isfinite(x)]
        return [float(np.percentile(x, p)) for p in _PCT] if len(x) else [0.0] * len(_PCT)

    def frac(mask: np.ndarray) -> float:
        return float(mask.sum() / max(1, known.sum()))

    def med(x: np.ndarray, mask: np.ndarray, default: float = 0.0) -> float:
        v = x[mask & np.isfinite(x)]
        return float(np.median(v)) if len(v) else default

    def span(x: np.ndarray) -> float:
        x = x[np.isfinite(x)]
        return float(x.max() - x.min()) if len(x) else 0.0

    # journeys between zones: collapse the zone sequence, dropping brief visits
    seq: list[tuple[int, int]] = []  # (zone, frames)
    for z in zone[known]:
        if seq and seq[-1][0] == z:
            seq[-1] = (z, seq[-1][1] + 1)
        else:
            seq.append((int(z), 1))
    seq = [(z, n) for z, n in seq if n >= max(1, int(0.15 * fps)) or z in (0, 3)]
    merged: list[tuple[int, int]] = []
    for z, n in seq:
        if merged and merged[-1][0] == z:
            merged[-1] = (z, merged[-1][1] + n)
        else:
            merged.append((z, n))
    floor_to_overhead = floor_to_rack = rack_to_overhead = rises = 0
    rack_wait = []
    for i, (z, _n) in enumerate(merged):
        if z != 0:
            continue
        rest = list(merged[i + 1:])
        stops = []
        for z2, n2 in rest:
            if z2 == 0:
                break
            stops.append((z2, n2))
        if any(z2 >= 2 for z2, _ in stops):
            rises += 1
        first_high = next(((z2, n2) for z2, n2 in stops if z2 >= 2), None)
        if first_high is None:
            continue
        if first_high[0] == 3 or (first_high[0] == 2 and first_high[1] < 0.4 * fps and any(z2 == 3 for z2, _ in stops)):
            floor_to_overhead += 1
        else:
            floor_to_rack += 1
            if any(z2 == 3 for z2, _ in stops):
                rack_to_overhead += 1
                rack_wait.append(first_high[1] / fps)
    if not any(z == 0 for z, _ in merged):  # never at the floor: lifts from the rack
        rack_to_overhead += sum(1 for (z, _), (z2, _) in itertools.pairwise(merged) if z == 2 and z2 == 3)
    rack_dips = sum(1 for (a, _), (b, _), (c, _) in zip(merged, merged[1:], merged[2:]) if a == 2 and b == 1 and c == 2)

    v = np.diff(hand) * fps
    v = v[np.isfinite(v)]
    both = np.isfinite(hand) & np.isfinite(hips)
    corr = float(np.corrcoef(hand[both], hips[both])[0, 1]) if both.sum() > 5 and np.std(hand[both]) > 1e-6 and np.std(hips[both]) > 1e-6 else 0.0
    width = np.linalg.norm(fill_gaps(pose.point("l_wrist"), max_gap=gap) - fill_gaps(pose.point("r_wrist"), max_gap=gap), axis=1) / stature
    torso = np.abs(hip[:, 1] - shoulder[:, 1]) + 1e-6
    elbow_rise = (shoulder[:, 1] - elbow[:, 1]) / torso  # +: elbows above the shoulders
    wrist_over = (shoulder[:, 1] - wrist[:, 1]) / torso
    over_runs = [n for z, n in merged if z == 3]

    out = (
        pct(hand) + pct(hips) + pct(knee)
        + [frac(zone == 0), frac(zone == 1), frac(zone == 2), frac(zone == 3),
           span(hand), span(hips),
           float(floor_to_overhead), float(floor_to_rack), float(rack_to_overhead), float(rack_dips), float(rises),
           float(np.percentile(v, 95)) if len(v) else 0.0, 0.0 if not np.isfinite(corr) else corr,
           float(np.nanmin(hips[zone == 2])) if (zone == 2).any() and np.isfinite(hips[zone == 2]).any() else 0.5,
           float(np.nanmin(hips[zone == 3])) if (zone == 3).any() and np.isfinite(hips[zone == 3]).any() else 0.5,
           med(width, zone == 0), med(width, zone == 2), med(width, zone == 3),
           med(elbow_rise, zone == 2), med(wrist_over, zone == 2),
           float(max(over_runs) / fps) if over_runs else 0.0, float(np.median(rack_wait)) if rack_wait else 0.0]
    )
    return np.asarray(out, dtype=np.float64)


class LiftClassifier:
    """Multinomial logistic regression on standardised features, stored as an .npz."""

    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as z:
            self.classes = [str(c) for c in z["classes"]]
            self.mean, self.scale, self.coef, self.intercept = z["mean"], z["scale"], z["coef"], z["intercept"]
            names = [str(f) for f in z["features"]] if "features" in z else FEATURE_NAMES
        # a model trained on a different feature list would be applied to the wrong columns
        if names != FEATURE_NAMES or self.coef.shape != (len(self.classes), len(FEATURE_NAMES)):
            raise ValueError(f"{path} was trained with different features; retrain it")

    def predict(self, pose: PoseTrack, fps: float) -> tuple[str, float] | None:
        """(class name, probability), or None when the pose is too sparse to say."""
        x = features(pose, fps)
        if x is None:
            return None
        logits = ((x - self.mean) / self.scale) @ self.coef.T + self.intercept
        p = np.exp(logits - logits.max())
        p /= p.sum()
        i = int(np.argmax(p))
        return self.classes[i], float(p[i])


def find_model() -> Path | None:
    for c in (os.environ.get("OLY_COACH_LIFT_MODEL"), "models/lift_classifier.npz",
              Path.home() / ".cache" / "oly-coach" / "lift_classifier.npz"):
        if c and Path(c).exists():
            return Path(c)
    return None
