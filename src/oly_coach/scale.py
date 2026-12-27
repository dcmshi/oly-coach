"""The lifter's height in pixels where they lift, not where they stand and wait.

`stature_px` reads the standing height wherever the lifter is upright, which is mostly between lifts. People
step back from the bar, and filmed from in front or behind at an angle that is a step away from the camera or
towards it: 5% in the picture at 3 m. The bar is where the lift is, so its scale has to be read there.

With a level camera a point on the floor is as far below the middle of the picture as it is near: a lifter
who looks 5% larger also has their ankles 5% farther below it. The ankles are seen all through a lift, when
the lifter is bent over or under the bar and their height cannot be read. So the standing height is moved
to the lift by the ratio of the two. Nothing but the lifter's height is needed for it, no focal length either.
Tried out in experiments/scale_calibration (there: "level, one scale").
"""

from __future__ import annotations

import numpy as np

from .camera import Camera
from .types import PoseTrack

ANKLE = 0.04  # ankle joint above the sole, as a share of stature (as in trackers/barbell.stature_px)
LEVEL_DEG = 5.0  # pitch and roll up to which the camera counts as level; tried up to 3.5
LOW_CAMERA = 0.25  # ankles less than this share of the stature below the middle of the picture: the camera is so low
#                    that a few pixels of error in them outweigh the step that is being measured
MOST = 0.15  # a larger change than this is a misread, not a step: about 45 cm at 3 m
MIN_FRAMES = 10


def stature_at_the_lift(pose: PoseTrack, lifting: np.ndarray, camera: Camera | None, standing_px: float) -> tuple[float | None, str]:
    """The lifter's height in pixels at the distance they lift at, or None and the reason it cannot be told.

    `lifting` marks the frames inside lifts and `standing_px` is what `stature_px` reads over the whole clip.
    """
    if camera is None:
        return None, "the room shows too few uprights to tell whether the camera was level"
    if max(abs(camera.pitch), abs(camera.roll)) > LEVEL_DEG:
        return None, f"the camera was tilted by {max(abs(camera.pitch), abs(camera.roll)):.0f}°"
    if not lifting.any():
        return None, "no lift was found"
    # Both ankles or neither: one foot is nearer than the other, by more than the step that is being measured, so
    # a middle that is now of two and now of one would pass for a step.
    ankle = (pose.point("l_ankle")[:, 1] + pose.point("r_ankle")[:, 1]) / 2
    below = ankle - camera.height / 2
    seen = below[lifting & np.isfinite(below)]
    if len(seen) < MIN_FRAMES:
        return None, "the ankles were not both seen during the lifts"
    lower = float(np.median(seen))
    if lower < LOW_CAMERA * standing_px:
        return None, "the camera was too low"
    # Height over how far the ankles are below the middle does not change as the lifter walks nearer or away, so its
    # top end is the lifter upright, wherever that was. The same share of frames as in `stature_px`.
    with np.errstate(invalid="ignore", divide="ignore"):
        tall = (ankle - pose.point("head")[:, 1]) / below
    ok = np.isfinite(tall) & (below > 0.5 * lower)
    ok &= np.abs(below - np.median(below[ok])) < 0.12 * np.median(below[ok]) if ok.any() else False  # not up at the camera
    if ok.sum() < MIN_FRAMES:
        return None, "the lifter was not seen standing"
    px = float(np.percentile(tall[ok], 90)) * lower / (1 - ANKLE)
    if abs(px / standing_px - 1) > MOST:
        return None, "the feet say the lifter moved farther than is likely"
    return px, ""
