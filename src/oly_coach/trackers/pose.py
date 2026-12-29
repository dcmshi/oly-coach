"""2D body + feet keypoints with RTMPose (Halpe-26) through ONNX Runtime."""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterable
from typing import cast

import numpy as np

from ..types import KEYPOINTS, KP, PoseTrack

PLATE_LOOKS = 40  # frames of a clip in which plates are looked for to tell who has the bar
AT_THE_BAR = 2.5  # plate radii: hands no further than this from the middle of a plate may be holding its bar
PLATE_FITS = (0.5, 2.3)  # sizes of a plate that can be someone's, over what their height leads one to expect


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


def track_lifter(frames: Iterable[np.ndarray], estimator: PoseEstimator, progress=None, detector=None,
                 n_frames: int | None = None) -> PoseTrack:
    """Run pose on every frame, link people into tracks, and return the lifter's.

    Gyms are busy, and the lifter is often not the first person on screen, nor the biggest: a
    spotter or a spectator can be nearer the camera. See `People.lifter` for how they are told apart.
    With a plate `detector`, `PLATE_LOOKS` of the `n_frames` frames are searched for plates to help with that.
    """
    people = People()
    every = max(1, (n_frames or 30 * PLATE_LOOKS) // PLATE_LOOKS)
    for i, frame in enumerate(frames):
        people.add(*estimator(frame), plates=detector(frame) if detector is not None and i % every == 0 else None)
        if progress:
            progress(i)
    return people.lifter()


class People:
    """Everyone seen in a clip, linked from frame to frame."""

    def __init__(self) -> None:
        self.tracks: list[dict] = []  # each: frames -> (kpts, scores), plus last centre/size/frame
        self.plates: dict[int, np.ndarray] = {}  # the frames searched for plates: rows of (cx, cy, width, height, score)
        self.n = 0

    def add(self, kpts: np.ndarray, scores: np.ndarray, plates: np.ndarray | None = None) -> None:
        """The next frame's people, as the estimator gives them, and its plates if they were looked for."""
        i, tracks = self.n, self.tracks
        self.n += 1
        if plates is not None:
            self.plates[i] = np.asarray(plates, dtype=float).reshape(-1, 5)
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

    def _lifting(self, track: dict) -> float:
        """How much someone looks like the one lifting: 1.1 squared at most, 0.01 for a spectator.

        The lifter's hands go up and down, with the bar or, in a squat, with the shoulders, and there is a plate
        within their reach. Both are asked for because either can be true of someone else: a loader's hands travel
        as well, and a spotter stands next to the bar. Neither rules anyone out, for a lifter can be half hidden.
        """
        at = sorted(track["frames"])
        xy = np.stack([np.where(track["frames"][i][1][:, None] > 0.3, track["frames"][i][0], np.nan) for i in at])
        wrists, ankles = xy[:, [KP["l_wrist"], KP["r_wrist"]]], xy[:, [KP["l_ankle"], KP["r_ankle"]], 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ground = np.nanmean(ankles, axis=1)  # the camera may move, so heights are above the ankles where they are seen
            height = float(np.nanpercentile(ground - xy[:, KP["head"], 1], 90))
            if not np.isfinite(height):
                height = float(np.nanpercentile(np.nanmax(xy[..., 1], axis=1) - np.nanmin(xy[..., 1], axis=1), 90))
            ground = np.where(np.isfinite(ground), ground, np.nanmedian(ground) if np.isfinite(ground).any() else 0.0)
            hands = ground - np.nanmean(wrists[..., 1], axis=1)
        hands = hands[np.isfinite(hands)]
        if not height > 0:
            return 0.01
        travel = float(np.ptp(np.percentile(hands, [5, 95]))) / height if len(hands) >= 8 else 0.0
        looks = [t for t, i in enumerate(at) if i in self.plates]
        at_bar = 0.0
        for t in looks:
            plates, w = self.plates[at[t]], wrists[t][np.isfinite(wrists[t]).all(axis=1)]
            r = np.maximum(plates[:, 2], plates[:, 3]) / 2
            fits = (r > PLATE_FITS[0] * 0.225 / 1.70 * height) & (r < PLATE_FITS[1] * 0.225 / 1.70 * height)
            if len(w) and fits.any():
                at_bar += bool((np.linalg.norm(w[:, None] - plates[None, fits, :2], axis=2) < AT_THE_BAR * r[fits]).any())
        return (0.1 + min(travel, 1.0)) * (0.1 + (at_bar / len(looks) if looks else 0.0) if self.plates else 1.0)

    def lifter(self) -> PoseTrack:
        """The track of the one lifting, with the other tracks that are the same person stitched on.

        That is whoever is big in frame (close to the camera) for long, lifts their hands and has a plate within
        reach. Other tracks of similar size that do not overlap theirs in time are stitched on, the likeliest
        first, which covers the lifter walking out of shot and back.
        """
        tracks = self.tracks
        xy = np.full((self.n, len(KEYPOINTS), 2), np.nan)
        conf = np.zeros((self.n, len(KEYPOINTS)))
        if not tracks:
            return PoseTrack(xy_px=xy, conf=conf)
        size = [float(np.median(t["areas"])) for t in tracks]
        score = [size[j] * np.sqrt(len(t["frames"])) * self._lifting(t) for j, t in enumerate(tracks)]
        order = sorted(range(len(tracks)), key=lambda j: -score[j])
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
