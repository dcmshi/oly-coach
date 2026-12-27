"""Turn pixel tracks into metric bar kinematics and joint angles."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import Camera
from .signal import CUTOFF_HZ, angle_deg, despike, fill_gaps, from_vertical_deg, residual_cutoff, smooth
from .types import BarTrack, PoseTrack

PLATE_DIAMETER_M = 0.450  # IWF bumper plate


@dataclass
class BarKinematics:
    """Bar end trajectory in metres. x is forward (the way the lifter faces), y is up.

    The origin is the bar position in the first valid frame; per-rep metrics
    re-reference to the bar position at the start of that rep.
    """

    t: np.ndarray  # (N,) seconds
    x: np.ndarray  # (N,) m, + = forward / away from lifter
    y: np.ndarray  # (N,) m, + = up
    vx: np.ndarray  # m/s
    vy: np.ndarray
    ay: np.ndarray  # m/s^2
    valid: np.ndarray  # (N,) bool, False where the track was interpolated
    m_per_px: float
    facing: int
    view_aspect: float = 1.0
    cutoff_hz: float = CUTOFF_HZ  # low-pass applied to the bar path
    residual_cutoff_hz: float | None = None  # what residual analysis of the vertical path would choose
    fwd: np.ndarray = field(default_factory=lambda: np.empty(0))  # (N,) m, + = forward: x with the camera's tilt and
    #                 viewing angle taken out. The same as x when neither is known. Measured from; x is for drawing
    camera: Camera | None = None  # the camera's tilt, if the room showed it
    near: int = 0  # +1 the nearer plate is on the right of the picture, -1 on the left, 0 not known

    def __post_init__(self) -> None:
        if not len(self.fwd):
            self.fwd = self.x

    @property
    def speed(self) -> np.ndarray:
        return np.hypot(self.vx, self.vy)

    @property
    def off_side(self) -> float:
        """How far the camera is from side-on, in radians."""
        return float(np.arccos(np.clip(self.view_aspect, 0.0, 1.0)))

    @property
    def sideways_lever(self) -> float:
        """How many metres forward the bar seems to go for each metre it moves toward the nearer plate."""
        return self.near * self.facing * float(np.tan(self.off_side))


def metres_per_pixel(bar: BarTrack, plate_diameter_m: float = PLATE_DIAMETER_M) -> float:
    """Scale from the apparent plate size.

    A plate seen off-axis projects to an ellipse whose major axis is still the
    true diameter, so trackers should report the semi-major axis as radius.
    The median is taken over confident frames to ignore blur and occlusion.
    """
    r = bar.radius_px[np.isfinite(bar.radius_px) & (bar.conf > 0.3)]
    if len(r) == 0:
        raise ValueError("no valid plate radius measurements; cannot set metric scale")
    return plate_diameter_m / (2.0 * float(np.median(r)))


def facing_direction(pose: PoseTrack) -> int:
    """+1 if the lifter faces image right, -1 if left, from toe-vs-heel and nose-vs-hip."""
    votes = []
    for s in ("l", "r"):
        toe, heel = pose.point(f"{s}_big_toe"), pose.point(f"{s}_heel")
        d = np.nanmedian(toe[:, 0] - heel[:, 0]) if np.isfinite(toe[:, 0] - heel[:, 0]).any() else np.nan
        votes.append(d)
    nose = pose.point("nose")[:, 0]
    with np.errstate(all="ignore"):
        lh, rh = pose.point("l_hip")[:, 0], pose.point("r_hip")[:, 0]
        hips = np.where(np.isfinite(lh) & np.isfinite(rh), (lh + rh) / 2, np.where(np.isfinite(lh), lh, rh))
    if np.isfinite(nose - hips).any():
        votes.append(np.nanmedian(nose - hips))
    votes = [v for v in votes if np.isfinite(v)]
    if not votes:
        return 1
    return 1 if np.sum(np.sign(votes)) >= 0 else -1


def bar_kinematics(
    bar: BarTrack,
    fps: float,
    facing: int = 1,
    m_per_px: float | None = None,
    max_gap_s: float = 0.5,
    camera: Camera | None = None,
) -> BarKinematics:
    scale = m_per_px or metres_per_pixel(bar)
    raw = bar.xy_px.astype(float).copy()
    raw[bar.conf < 0.3] = np.nan
    valid = np.isfinite(raw).all(axis=1)
    if not valid.any():
        raise ValueError("bar was not tracked in any frame")
    xy = fill_gaps(raw, max_gap=int(max_gap_s * fps))
    xy = despike(fill_gaps(xy))  # hold ends; long gaps are flagged through `valid`
    origin = xy[np.argmax(valid)]
    # The plate face lies in the plane the bar moves in, so when the camera is off to one
    # side, horizontal travel is foreshortened by the same ratio as the plate's width.
    aspect = bar.view_aspect() if camera is None else _true_aspect(bar, xy, camera)
    x = (xy[:, 0] - origin[0]) * scale * facing / aspect
    y = -(xy[:, 1] - origin[1]) * scale
    fwd = _forward(xy, origin, scale, facing, aspect, bar.near, camera) if camera is not None else x
    return BarKinematics(
        t=np.arange(len(x)) / fps,
        x=smooth(x, fps),
        y=smooth(y, fps),
        vx=smooth(x, fps, deriv=1),
        vy=smooth(y, fps, deriv=1),
        ay=smooth(y, fps, deriv=2),
        cutoff_hz=CUTOFF_HZ,
        residual_cutoff_hz=residual_cutoff(y, fps),
        valid=valid,
        m_per_px=scale,
        facing=facing,
        view_aspect=aspect,
        fwd=smooth(fwd, fps),
        camera=camera,
        near=bar.near,
    )


def _true_aspect(bar: BarTrack, xy: np.ndarray, camera: Camera) -> float:
    """The cosine of the angle between the camera's axis and the bar.

    The plates' spacing and shape tell the angle between the bar and the line of sight to it. The two
    differ by how far to one side of the picture the lifter is, some 5 degrees at a quarter of the way out.
    """
    seen = np.clip(bar.view_aspect(), 0.0, 1.0)
    if not bar.near:
        return float(seen)
    to_side = float(np.arctan(np.median(camera.level(xy)[bar.conf > 0.5, 0]) / camera.focal)) if (bar.conf > 0.5).any() else 0.0
    angle = np.arcsin(np.sqrt(1.0 - seen ** 2) * np.cos(to_side)) - bar.near * to_side
    return float(np.clip(np.cos(np.clip(angle, 0.0, np.pi / 2)), 0.3, 1.0))


def _forward(xy: np.ndarray, origin: np.ndarray, scale: float, facing: int, aspect: float, near: int, camera: Camera) -> np.ndarray:
    """(N,) metres the bar has gone forward from `origin`, for a level bar seen from any angle.

    Seen by a level camera, a point X to the right and Z away is at X / Z across the picture. The
    lifter's forward direction is square to the bar: (cos a, +-sin a) in X and Z with the camera a off
    side-on, so a bar that starts at (X0, Z0) and goes s forward is seen at (X0 + s cos a) / (Z0 +- s sin a),
    and s follows from where it is seen. Going forward also brings it nearer the lens or takes it
    farther away, which matters a little when the lifter is not in the middle of the picture.
    """
    across = camera.level(xy)[:, 0] / camera.focal
    start = float(camera.level(origin)[0]) / camera.focal
    away = scale * camera.focal
    ahead = facing * near * float(np.sqrt(1.0 - aspect * aspect))
    return away * (across - start) / (facing * aspect - across * ahead)


@dataclass
class JointAngles:
    """Sagittal-plane angles in degrees from the camera-side limbs (N,)."""

    knee: np.ndarray  # 180 = straight
    hip: np.ndarray  # shoulder-hip-knee, 180 = straight
    elbow: np.ndarray
    ankle: np.ndarray  # knee-ankle-toe
    torso_lean: np.ndarray  # from vertical, + = forward
    shin_lean: np.ndarray
    side: str


def joint_angles(pose: PoseTrack, fps: float, facing: int = 1, side: str | None = None) -> JointAngles:
    s = side or pose.side()

    def p(name: str) -> np.ndarray:
        return smooth(fill_gaps(pose.point(f"{s}_{name}"), max_gap=int(0.5 * fps)), fps)

    sh, el, wr, hip, knee, ank, toe = (p(n) for n in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "big_toe"))
    return JointAngles(
        knee=angle_deg(hip, knee, ank),
        hip=angle_deg(sh, hip, knee),
        elbow=angle_deg(sh, el, wr),
        ankle=angle_deg(knee, ank, toe),
        torso_lean=from_vertical_deg(hip, sh, facing),
        shin_lean=from_vertical_deg(ank, knee, facing),
        side=s,
    )
