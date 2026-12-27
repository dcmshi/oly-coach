"""Shared data containers passed between tracking, analysis and visualisation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Halpe-26 body + feet layout (the first 17 are COCO-17). Trackers map into this.
KEYPOINTS = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
    "head", "neck", "pelvis",
    "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe", "l_heel", "r_heel",
]
KP = {name: i for i, name in enumerate(KEYPOINTS)}

SKELETON = [
    ("l_ankle", "l_knee"), ("l_knee", "l_hip"), ("r_ankle", "r_knee"), ("r_knee", "r_hip"),
    ("l_hip", "r_hip"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
    ("l_shoulder", "r_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("neck", "head"),
    ("l_ankle", "l_heel"), ("l_ankle", "l_big_toe"), ("r_ankle", "r_heel"), ("r_ankle", "r_big_toe"),
]

SHAFT_CONF = 0.45  # confidence of a bar position read from the shaft: above one carried by the hands (0.35),
#                    below any plate detection (0.5 and up)

LIFTS = ("back_squat", "front_squat", "snatch", "clean_and_jerk", "clean", "jerk", "push_press")


@dataclass
class VideoMeta:
    path: Path
    fps: float
    width: int
    height: int
    n_frames: int


@dataclass
class BarTrack:
    """Plate (bar end) centre per frame, in pixels. NaN where the tracker lost it."""

    xy_px: np.ndarray  # (N, 2)
    radius_px: np.ndarray  # (N,) semi-major axis of the plate's ellipse, used for metric scale
    conf: np.ndarray  # (N,)
    aspect: np.ndarray | None = None  # (N,) minor/major axis ratio; 1 = camera exactly side-on
    at_lifter: bool = False  # True: positions and radius were brought to the depth of the middle of the bar (the lifter's)
    ends_px: np.ndarray | None = None  # (N, 2, 2) the two tips of the bar, when both plates place it; NaN where unknown
    shaft_px: np.ndarray | None = None  # (N, 5) the bar's shaft as found in the image: x, y of a point on it, its
    #                                     direction (unit dx, dy) and a score; NaN where it was not found
    plates_px: np.ndarray | None = None  # (N, 2, 2) the nearer and the farther plate as seen, when both place the bar
    near: int = 0  # +1 if the nearer plate is on the right of the picture, -1 on the left, 0 when that is not known

    def __len__(self) -> int:
        return len(self.xy_px)

    def view_aspect(self) -> float:
        """Typical minor/major ratio of the plate: the cosine of how far the camera is from side-on."""
        if self.aspect is None:
            return 1.0
        a = self.aspect[np.isfinite(self.aspect) & (self.conf > 0.5)]
        return float(np.clip(np.median(a), 0.3, 1.0)) if len(a) else 1.0


@dataclass
class PoseTrack:
    """2D keypoints for the lifter per frame, in pixels, in KEYPOINTS order."""

    xy_px: np.ndarray  # (N, K, 2)
    conf: np.ndarray  # (N, K)

    def __len__(self) -> int:
        return len(self.xy_px)

    def point(self, name: str, min_conf: float = 0.3) -> np.ndarray:
        """(N, 2) track of one keypoint, NaN where confidence is low."""
        i = KP[name]
        out = self.xy_px[:, i].astype(float).copy()
        out[self.conf[:, i] < min_conf] = np.nan
        return out

    def side(self) -> str:
        """Which body side faces the camera ('l' or 'r'), by mean leg/arm confidence."""
        names = ("shoulder", "hip", "knee", "ankle")
        left = np.nanmean([self.conf[:, KP[f"l_{n}"]].mean() for n in names])
        right = np.nanmean([self.conf[:, KP[f"r_{n}"]].mean() for n in names])
        return "l" if left >= right else "r"


@dataclass
class Finding:
    """One piece of feedback: what was measured, how it compares, and what to do."""

    code: str
    severity: str  # "good" | "info" | "warn" | "fault"
    message: str
    value: float | None = None
    unit: str = ""
    threshold: str = ""
    source: str = ""
    rep: int | None = None


@dataclass
class RepAnalysis:
    index: int
    start: int  # frame indices
    end: int
    events: dict[str, int] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    failed: bool = False  # an attempt that was not completed (the lockout was missed); not counted as a rep
    path: dict | None = None  # the bar's path for drawing, see barpath.exported


@dataclass
class LiftAnalysis:
    lift: str
    fps: float
    m_per_px: float
    facing: int  # +1 lifter faces image right, -1 faces image left
    reps: list[RepAnalysis] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    horizontal: dict = field(default_factory=dict)  # how far the forward and backward numbers can be trusted
    consistency: dict = field(default_factory=dict)  # how alike the paths of the reps are, and of which part of them
