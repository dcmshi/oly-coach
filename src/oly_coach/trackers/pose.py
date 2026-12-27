"""2D body + feet keypoints with RTMPose (Halpe-26) through ONNX Runtime."""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterable
from typing import cast

import numpy as np

from ..types import KEYPOINTS, PoseTrack


def pick_device(device: str = "auto") -> str:
    """Map 'auto' to the best ONNX Runtime provider present, and teach rtmlib about DirectML."""
    import onnxruntime as ort
    from rtmlib.tools import base

    ort.set_default_logger_severity(3)  # hide "some nodes not assigned to the preferred provider" chatter
    settings = cast("dict[str, str]", base.RTMLIB_SETTINGS["onnxruntime"])
    settings.setdefault("directml", "DmlExecutionProvider")
    if device != "auto":
        return device
    available = ort.get_available_providers()
    for name in ("cuda", "directml", "mps"):
        if settings.get(name) in available:
            return name
    return "cpu"


class PoseEstimator:
    def __init__(self, mode: str = "balanced", device: str = "auto"):
        from rtmlib import BodyWithFeet

        self.device = pick_device(device)
        self.model = BodyWithFeet(mode=mode, backend="onnxruntime", device=self.device, to_openpose=False)

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (P, 26, 2) keypoints and (P, 26) scores for every person found."""
        kpts, scores = self.model(frame)
        return np.asarray(kpts, dtype=float).reshape(-1, len(KEYPOINTS), 2), np.asarray(scores, dtype=float).reshape(
            -1, len(KEYPOINTS)
        )


def _box(k: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, float]:
    good = k[s > 0.3] if (s > 0.3).sum() >= 4 else k
    lo, hi = good.min(axis=0), good.max(axis=0)
    return (lo + hi) / 2, float(np.prod(hi - lo))


def track_lifter(frames: Iterable[np.ndarray], estimator: PoseEstimator, progress=None) -> PoseTrack:
    """Run pose on every frame, link people into tracks, and return the lifter's.

    Gyms are busy, and the lifter is often not the first person on screen. Everyone is
    tracked by nearest box centre, then the lifter is taken to be whoever is biggest in
    frame for longest (closest to the camera). Other tracks of similar size that do not
    overlap in time are stitched on, which covers the lifter walking out of shot and back.
    """
    tracks: list[dict] = []  # each: frames -> (kpts, scores), plus last centre/size/frame
    n = 0
    for i, frame in enumerate(frames):
        n = i + 1
        kpts, scores = estimator(frame)
        people = [(k, s_, *_box(k, s_)) for k, s_ in zip(kpts, scores) if (s_ > 0.3).sum() >= 6]
        people = [person for person in people if person[3] > 1.0]  # a box with no area is not a person
        people.sort(key=lambda person: -person[3])
        taken = set()
        for k, s_, centre, area in people:
            best, best_d = None, np.inf
            for j, t in enumerate(tracks):
                if j in taken or i - t["last"] > 20:
                    continue
                d = np.linalg.norm(centre - t["centre"])
                if d < 0.6 * np.sqrt(max(area, t["area"])) and d < best_d and 0.4 < area / t["area"] < 2.5:
                    best, best_d = j, d
            if best is None:
                tracks.append({"frames": {}, "areas": []})
                best = len(tracks) - 1
            t = tracks[best]
            t["frames"][i] = (k, s_)
            t["areas"].append(area)
            t.update(centre=centre, area=area, last=i)
            taken.add(best)
        if progress:
            progress(i)

    xy = np.full((n, len(KEYPOINTS), 2), np.nan)
    conf = np.zeros((n, len(KEYPOINTS)))
    if not tracks:
        return PoseTrack(xy_px=xy, conf=conf)
    size = [float(np.median(t["areas"])) for t in tracks]
    order = sorted(range(len(tracks)), key=lambda j: -size[j] * np.sqrt(len(tracks[j]["frames"])))
    main = order[0]
    used: set[int] = set()
    for j in order:
        if j != main and not (0.4 * size[main] <= size[j] and len(tracks[j]["frames"]) >= 15):
            continue
        # A track that mostly coincides with one already taken is someone else. A brief overlap is
        # not: when a passer-by hides the lifter, the lifter's old track can follow the passer-by for
        # a few frames while the lifter, back in view, has already started a new one.
        fresh = tracks[j]["frames"].keys() - used
        if len(fresh) < 0.8 * len(tracks[j]["frames"]):
            continue
        for i in fresh:
            xy[i], conf[i] = tracks[j]["frames"][i]
        used |= tracks[j]["frames"].keys()
    return PoseTrack(xy_px=xy, conf=conf)


def on_someone_else(pose: PoseTrack, fps: float, leap: float = 0.25, speed: float = 4.0, settled_s: float = 1.5,
                    away_s: float = 3.0, back: float = 0.5) -> np.ndarray:
    """(N,) frames in which the skeleton sits on another person, usually one walking in front of the lifter.

    The track is cut wherever the body jumps: more than `leap` body heights, at more than `speed`
    body heights a second, which nobody can do. What lies between two stretches of at least
    `settled_s` seconds is someone else if it lasts no longer than `away_s` and the later stretch
    starts within `back` body heights of where the earlier one ended: the lifter was there all
    along. A lifter who really walks off, to the camera for example, does not come back like that.
    """
    out = np.zeros(len(pose), dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        centre = np.nanmean([pose.point(f"{s}_{n}") for s in "lr" for n in ("shoulder", "hip")], axis=0)
        ankle = np.nanmean([pose.point("l_ankle"), pose.point("r_ankle")], axis=0)
        height = np.nanmedian(np.linalg.norm(ankle - pose.point("head"), axis=1))
    seen = np.flatnonzero(np.isfinite(centre).all(axis=1))
    if len(seen) < 2 or not np.isfinite(height) or height <= 0:
        return out
    step = np.linalg.norm(np.diff(centre[seen], axis=0), axis=1) / height
    cuts = np.flatnonzero((step > leap) & (step * fps / np.diff(seen) > speed)) + 1
    settled = [p for p in np.split(seen, cuts) if p[-1] - p[0] >= settled_s * fps]
    for before, after in itertools.pairwise(settled):
        a, b = int(before[-1]), int(after[0])
        if b - a <= away_s * fps and np.linalg.norm(centre[b] - centre[a]) < back * height:
            out[a + 1: b] = True
    return out


def only_the_lifter(pose: PoseTrack, fps: float) -> PoseTrack:
    """The pose with the frames that sit on someone else marked as not seen."""
    other = on_someone_else(pose, fps)
    return PoseTrack(pose.xy_px, np.where(other[:, None], 0.0, pose.conf)) if other.any() else pose
