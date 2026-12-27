"""Which way is up in the picture: the camera's tilt, from the straight uprights in the room.

A phone leaned against something is rarely level. Rolled by 3 degrees it makes a bar that goes
straight up 1.2 m look as if it had moved 6 cm sideways, as much as the bar-path findings are
about. Racks, wall edges and pillars are vertical in the world, so in the image they all point at
one vanishing point, and where that is gives the roll and the pitch. The lifter and the bar are
not used, so what is measured from them later does not depend on itself.

`Camera` is also where the focal length comes from, for everything that needs one: the bar's forward
travel, the point cloud and the 3D body pass.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

# Focal length over the long side of the picture. Not measured per clip: a phone's main camera is 0.72 to
# 0.87, more when video stabilisation crops it. In the bar path only second-order terms and depth along the
# floor use it. In the point cloud it sets how deep things are for their width. `--focal-px` gives another.
FOCAL = 0.86
PLAUSIBLE = (0.3, 5.0)  # shares of the long side, from a very wide lens to a long one; a value in mm falls below
STEEP_DEG = 25.0  # a segment this close to the image's vertical may be an upright
TOLERANCE_DEG = 0.6
MIN_UPRIGHTS = 12
MIN_LENGTH = 1.0  # total length of the uprights that agree, in picture heights


class BadFocal(ValueError):
    """A focal length no camera would have for this picture."""


@dataclass
class Camera:
    """A fixed pinhole camera. Pitch > 0 looks up; roll > 0 makes uprights lean right in the picture. Degrees."""

    width: float
    height: float
    roll: float = 0.0
    pitch: float = 0.0
    focal: float = 0.0  # pixels; 0 = the usual share of the long side

    def __post_init__(self) -> None:
        self.focal = self.focal or FOCAL * max(self.width, self.height)

    def matrix(self, width: int, height: int) -> np.ndarray:
        """3x3 intrinsics for the picture resized to `width` x `height`, with the axis through its middle.

        A camera has one focal length: the two on the diagonal differ only by as much as the resizing
        changed the picture's proportions.
        """
        fx, fy = self.focal * width / self.width, self.focal * height / self.height
        return np.array([[fx, 0, width / 2], [0, fy, height / 2], [0, 0, 1]], dtype=np.float32)

    def level(self, xy: np.ndarray) -> np.ndarray:
        """(..., 2) pixels -> where a level camera at the same spot would see them, in pixels right of its
        axis and below its horizon. There a vertical line stays at one x whatever its height."""
        r, p = np.radians(self.roll), np.radians(self.pitch)
        x, y = xy[..., 0] - self.width / 2, xy[..., 1] - self.height / 2
        across, down = x * np.cos(r) + y * np.sin(r), y * np.cos(r) - x * np.sin(r)
        ahead = np.cos(p) + down * np.sin(p) / self.focal
        return np.stack([across, down * np.cos(p) - self.focal * np.sin(p)], axis=-1) / ahead[..., None]


def uprights(img: np.ndarray, min_len: float = 45 / 1920) -> np.ndarray:
    """(S, 2, 2) ends of the straight, steep edges in a picture. `min_len` is a share of its long side."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    found = cv2.createLineSegmentDetector().detect(gray)[0]
    if found is None:
        return np.empty((0, 2, 2))
    seg = found.reshape(-1, 2, 2).astype(float)
    d = seg[:, 1] - seg[:, 0]
    length = np.hypot(d[:, 0], d[:, 1])
    return seg[(length >= min_len * max(gray.shape)) & (np.abs(d[:, 1]) > np.cos(np.radians(STEEP_DEG)) * length)]


def from_uprights(seg: np.ndarray, width: float, height: float, focal: float = 0.0) -> Camera | None:
    """The roll and pitch under which the most length of steep edges is vertical. None if too few agree."""
    if len(seg) < MIN_UPRIGHTS:
        return None
    length = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)

    def off(roll: float, pitch: float) -> np.ndarray:
        d = np.diff(Camera(width, height, roll, pitch, focal).level(seg), axis=1)[:, 0]
        return np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1])))

    def miss(at: np.ndarray, tol: float = TOLERANCE_DEG) -> float:
        return -float((length * np.exp(-0.5 * (off(at[0], at[1]) / tol) ** 2)).sum())

    start = min((miss(np.array([r, p]), 2 * TOLERANCE_DEG), r, p) for r in np.arange(-10, 10.1, 1.0) for p in np.arange(-24, 24.1, 1.5))
    best = minimize(miss, np.array(start[1:]), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-2}).x
    good = off(best[0], best[1]) < 2 * TOLERANCE_DEG
    if good.sum() < MIN_UPRIGHTS or length[good].sum() < MIN_LENGTH * height:
        return None
    return Camera(width, height, float(best[0]), float(best[1]), focal)


def from_video(path: str | Path, samples: int = 15, focal: float = 0.0) -> Camera | None:
    """The camera's tilt from the empty scene (median of frames spread through the clip), or None if the
    room shows too few uprights to tell."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    grays = []
    for i in np.linspace(0.05 * n, 0.95 * n, min(samples, max(1, n))).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(grays) < 5:
        return None
    empty = np.median(np.stack(grays), axis=0).astype(np.uint8)
    return from_uprights(uprights(empty), empty.shape[1], empty.shape[0], focal)


def check_focal(focal: float, width: float, height: float) -> None:
    """Raise BadFocal if `focal`, in pixels, cannot be right for a picture of this size. 0 stands for the usual one."""
    long = max(width, height)
    if focal and not PLAUSIBLE[0] * long <= focal <= PLAUSIBLE[1] * long:
        raise BadFocal(f"a focal length of {focal:g} pixels cannot be right for a {width:.0f}x{height:.0f} video; about "
                       f"{FOCAL * long:.0f} is usual. It is given in pixels of the video, not in millimetres.")


def given_focal(saved: Path) -> float:
    """The focal length someone gave for this clip, in pixels, as kept by `cached`. 0 if nobody did."""
    try:
        return float(json.loads(saved.read_text(encoding="utf-8")).get("focal_px", 0.0))
    except (OSError, ValueError, AttributeError, TypeError):
        return 0.0


def cached(path: str | Path, saved: Path, redo: bool = False, focal: float | None = None) -> Camera | None:
    """`from_video`, kept in a small JSON file next to the clip's tracks.

    `focal` is the focal length in pixels, for when it is known. It is kept in the file and used from then
    on. None stands for whatever was given before, 0 for the usual one.
    """
    before = given_focal(saved)
    focal = before if focal is None else focal
    if saved.exists() and not redo and focal == before:
        try:
            d = json.loads(saved.read_text(encoding="utf-8"))
            return Camera(**d["camera"]) if d["camera"] else None
        except (OSError, ValueError, KeyError, TypeError):
            pass
    cam = from_video(path, focal=focal)
    kept = {"camera": asdict(cam) if cam else None} | ({"focal_px": focal} if focal else {})
    saved.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return cam
