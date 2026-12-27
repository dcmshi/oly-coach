"""Synthetic bar trajectories, lifter poses, frames and videos with known ground truth.

Everything here is deterministic and cheap: no model, no GPU, no files outside the paths passed in.
Distances are metres unless a name ends in `_px`; the plate radius is 50 px, so one pixel is 4.5 mm.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from oly_coach.body3d import NAMES as BODY3D_NAMES
from oly_coach.camera import Camera
from oly_coach.types import KEYPOINTS, KP, BarTrack, PoseTrack

FPS = 60.0
R_PX = 50.0  # plate radius -> 4.5 mm per pixel
SCALE = 0.45 / (2 * R_PX)

# Stick-figure proportions for a 1.70 m lifter (metres).
ANKLE_H, SHIN, THIGH, TORSO, NOSE_UP, HEAD_UP = 0.07, 0.42, 0.42, 0.50, 0.18, 0.29
STATURE = 1.70


def _curve(knots: list[tuple[float, float]], t: np.ndarray) -> np.ndarray:
    kt, kv = zip(*knots)
    return PchipInterpolator(kt, kv)(np.clip(t, kt[0], kt[-1]))


def to_track(x_m: np.ndarray, y_m: np.ndarray, facing: int = 1, origin=(400.0, 900.0)) -> BarTrack:
    xy = np.stack([origin[0] + facing * x_m / SCALE, origin[1] - y_m / SCALE], axis=1)
    return BarTrack(xy_px=xy, radius_px=np.full(len(xy), R_PX), conf=np.ones(len(xy)))


def metric(bar: BarTrack, facing: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `to_track`: forward and upward travel in metres from the first frame."""
    x = (bar.xy_px[:, 0] - bar.xy_px[0, 0]) * SCALE * facing
    y = -(bar.xy_px[:, 1] - bar.xy_px[0, 1]) * SCALE
    return x, y


def times(bar: BarTrack) -> np.ndarray:
    return np.arange(len(bar)) / FPS


# ------------------------------------------------------------------ lifts from the floor


def pull(
    peak: float = 1.25,
    drop: float = 0.15,
    finish: float = 1.75,
    sweep: float = 0.06,
    top_x: float = 0.0,
    catch_x: float = -0.10,
    tempo: float = 1.0,
    duration: float = 4.5,
    facing: int = 1,
) -> BarTrack:
    """A lift from the floor: rest 0.5 s, pull to `peak`, drop `drop` into the catch, stand up to `finish`.

    Horizontally the bar sweeps `sweep` toward the lifter, comes out to `top_x` near the top of
    the pull and is caught at `catch_x` (forward-positive, relative to the start).
    `tempo` stretches the pull in time (2 = half the bar speed).
    """
    t = np.arange(0, duration + (tempo - 1.0) * 0.95, 1 / FPS)
    t_peak = 0.5 + 0.95 * tempo
    y = _curve([(0, 0), (0.5, 0), (0.5 + 0.5 * tempo, 0.36 * peak), (0.5 + 0.75 * tempo, 0.8 * peak), (t_peak, peak),
                (t_peak + 0.25, peak - drop), (t_peak + 0.45, peak - drop), (t_peak + 1.35, finish), (t[-1] + 1, finish)],
               t)
    x = _curve([(0, 0), (0.5, 0), (0.5 + 0.5 * tempo, -sweep), (0.5 + 0.8 * tempo, top_x), (t_peak + 0.25, catch_x),
                (t[-1] + 1, catch_x)], t)
    return to_track(x, y, facing=facing)


def snatch(caught_forward: bool = False, drop: float = 0.15) -> tuple[BarTrack, dict]:
    """Floor -> 1.25 m peak -> catch -> stand. x sweeps back 6 cm, out, then back to the catch."""
    peak = 1.25
    catch_x = 0.05 if caught_forward else -0.10
    bar = pull(peak=peak, drop=drop, top_x=0.06 if caught_forward else 0.0, catch_x=catch_x)
    return bar, {"peak": peak, "drop": drop, "catch_x": catch_x}


def clean(**kw) -> BarTrack:
    """Floor -> 0.95 m -> racked on the shoulders at 1.15 m. No jerk."""
    return pull(**({"peak": 0.95, "drop": 0.15, "finish": 1.15, "sweep": 0.05, "catch_x": -0.08} | kw))


def clean_and_jerk() -> BarTrack:
    t = np.arange(0, 8.0, 1 / FPS)
    y = _curve([(0, 0), (0.5, 0), (1.0, 0.40), (1.3, 0.85), (1.45, 0.95), (1.70, 0.80), (1.9, 0.80), (2.8, 1.25),
                (4.5, 1.25), (4.85, 1.08), (5.1, 1.45), (5.25, 1.62), (5.45, 1.55), (5.6, 1.55), (6.3, 1.85),
                (8.0, 1.85)], t)
    x = _curve([(0, 0), (0.5, 0), (1.0, -0.05), (1.3, -0.01), (1.7, -0.08), (8.0, -0.08)], t)
    return to_track(x, y)


def repeat_from_floor(single: BarTrack, reps: int, lower_s: float = 1.0, rest_s: float = 1.0) -> BarTrack:
    """`reps` copies of a lift from the floor, the bar lowered back to the platform between them."""
    x, y = metric(single)
    n_low, n_rest = int(lower_s * FPS), int(rest_s * FPS)
    u = np.linspace(0, 1, n_low)
    ease = 0.5 - 0.5 * np.cos(np.pi * u)
    xs, ys = [], []
    for _ in range(reps):
        xs += [x, x[-1] * (1 - ease), np.zeros(n_rest)]
        ys += [y, y[-1] * (1 - ease), np.zeros(n_rest)]
    return to_track(np.concatenate(xs), np.concatenate(ys))


# ------------------------------------------------------------------------------- jerks


def jerks(
    reps: int = 1,
    dip: float = 0.17,
    dip_s: float = 0.35,
    drive: float = 1.0,
    forward: float = 0.0,
    lead: float = 1.0,
) -> BarTrack:
    """Jerks from the rack: bar starts at the shoulders (y = 0), dips, is driven overhead to +0.60 m.

    `drive` stretches the drive in time (2 = half the speed); `forward` is how far the bar
    travels forward during the dip and drive. Between reps the bar is lowered to the shoulders.
    """
    period = dip_s + 0.4 * drive + 3.6
    t = np.arange(0, lead + reps * period, 1 / FPS)
    y, x = np.zeros_like(t), np.zeros_like(t)
    for i in range(reps):
        t0 = lead + i * period
        tb = t0 + dip_s
        tp = tb + 0.40 * drive
        on = (t >= t0) & (t < t0 + period)
        y += on * _curve([(t0 - 0.5, 0), (t0, 0), (tb, -dip), (tb + 0.25 * drive, 0.20), (tp, 0.37), (tp + 0.2, 0.30),
                          (tp + 0.35, 0.30), (tp + 1.05, 0.60), (tp + 1.9, 0.60), (tp + 2.9, 0.0), (t0 + period, 0.0)], t)
        x += on * _curve([(t0 - 0.5, 0), (t0, 0), (tp, forward), (tp + 1.9, forward), (tp + 2.9, 0.0), (t0 + period, 0.0)], t)
    return to_track(x, y, origin=(400.0, 600.0))


def push_presses(reps: int = 1, dip: float = 0.17, top: float = 0.55) -> BarTrack:
    """Push presses from the rack: dip, drive, straight on to lockout at `top`, back to the shoulders."""
    period = 3.2
    t = np.arange(0, 1.5 + reps * period, 1 / FPS)
    knots = [(0.0, 0.0), (1.0, 0.0)]
    for i in range(reps):
        t0 = 1.0 + i * period
        knots += [(t0 + 0.35, -dip), (t0 + 0.6, 0.20), (t0 + 1.0, top), (t0 + 1.6, top), (t0 + 2.4, 0.0), (t0 + period, 0.0)]
    return to_track(np.zeros_like(t), _curve([*knots, (t[-1] + 1, 0.0)], t), origin=(400.0, 600.0))


# ------------------------------------------------------------------------------ squats


def squats(
    reps: int = 3,
    depth: float = 0.55,
    pause: float = 0.0,
    drift: float = 0.0,
    ascent: list[tuple[float, float]] | None = None,
) -> BarTrack:
    """Squats from standing. `pause` holds the bottom; `drift` moves the bar forward at the bottom.

    `ascent` shapes the way up as (seconds after the bottom, height above the bottom) knots;
    the last knot must be back at `depth`. Default: one smooth second.
    """
    ascent = ascent or [(1.0, depth)]
    up_s = ascent[-1][0]
    period = 1.2 + pause + up_s + 0.8
    t = np.arange(0, 1.0 + reps * period, 1 / FPS)
    y = np.zeros_like(t)
    for i in range(reps):
        t0 = 1.0 + i * period
        tb = t0 + 1.2 + pause
        knots = [(t0 - 0.5, 0.0), (t0, 0.0), (t0 + 1.2, -depth)] + ([(tb, -depth)] if pause else []) + [(tb + dt, h - depth) for dt, h in ascent]
        y += _curve(knots, t) * ((t >= t0) & (t <= tb + up_s))
    return to_track(0.01 * np.sin(t) + drift * (-y / depth), y, origin=(400.0, 300.0))


# --------------------------------------------------------------------- track degradation


def with_conf(bar: BarTrack, conf: float | np.ndarray) -> BarTrack:
    return BarTrack(bar.xy_px.copy(), bar.radius_px.copy(), np.broadcast_to(conf, (len(bar),)).astype(float).copy(),
                    None if bar.aspect is None else bar.aspect.copy())


def with_aspect(bar: BarTrack, aspect: float) -> BarTrack:
    """The same pixel track as seen by a camera off side-on (plate minor/major ratio `aspect`)."""
    return BarTrack(bar.xy_px.copy(), bar.radius_px.copy(), bar.conf.copy(), np.full(len(bar), aspect))


# -------------------------------------------------------------------------------- pose


def _arr(v, n: int) -> np.ndarray:
    return np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy()


def make_pose(
    wrist_px: np.ndarray,
    ankle_px: tuple[float, float],
    facing: int = 1,
    crouch=0.0,
    torso_lean=10.0,
    elbow_deg=None,
    elbow_offset: tuple[float, float] | None = None,
    feet_dx=0.0,
    body_scale: float = 1.0,
    m_per_px: float = SCALE,
) -> PoseTrack:
    """A side-on stick figure whose wrists are at `wrist_px` (N, 2) and whose ankles stay at `ankle_px`.

    crouch       0 = standing, 1 = full squat (hip just below the knee); scalar or (N,)
    torso_lean   degrees forward from vertical; scalar or (N,)
    elbow_deg    interior elbow angle; None = arm straight between shoulder and wrist
    elbow_offset (forward, up) metres from the shoulder; overrides elbow_deg
    feet_dx      metres the feet have moved forward of `ankle_px`; scalar or (N,)
    body_scale   1.0 = a 1.70 m lifter
    Left and right keypoints coincide; the left side has the higher confidence.
    """
    n = len(wrist_px)
    c, lean, dx = _arr(crouch, n), np.radians(_arr(torso_lean, n)), _arr(feet_dx, n)
    s = body_scale
    zero = np.zeros(n)

    ankle = np.stack([dx, zero + ANKLE_H * s], axis=1)
    hip = ankle + np.stack([-0.10 * s * c, (SHIN + THIGH) * s * (1 - 0.75 * c)], axis=1)
    d = np.linalg.norm(hip - ankle, axis=1)
    along = (hip - ankle) / d[:, None]
    forward = np.stack([along[:, 1], -along[:, 0]], axis=1)  # perpendicular, toward the toes
    knee = (ankle + hip) / 2 + forward * np.sqrt(np.maximum((SHIN * s) ** 2 - (d / 2) ** 2, 0.0))[:, None]
    shoulder = hip + TORSO * s * np.stack([np.sin(lean), np.cos(lean)], axis=1)
    pts = {
        "ankle": ankle, "knee": knee, "hip": hip, "shoulder": shoulder,
        "heel": ankle + np.array([-0.05, -0.05]) * s,
        "big_toe": ankle + np.array([0.18, -0.06]) * s,
        "small_toe": ankle + np.array([0.15, -0.06]) * s,
        "nose": shoulder + np.array([0.08, NOSE_UP]) * s,
        "head": shoulder + np.array([0.0, HEAD_UP]) * s,
        "neck": shoulder, "pelvis": hip,
    }
    floor_y = ankle_px[1] + ANKLE_H * s / m_per_px

    def px(p: np.ndarray) -> np.ndarray:
        return np.stack([ankle_px[0] + facing * p[:, 0] / m_per_px, floor_y - p[:, 1] / m_per_px], axis=1)

    out = {name: px(p) for name, p in pts.items()}
    wrist = np.asarray(wrist_px, dtype=float)
    sh = out["shoulder"]
    if elbow_offset is not None:
        elbow = sh + np.array([facing * elbow_offset[0], -elbow_offset[1]]) / m_per_px
    elif elbow_deg is not None:
        # isosceles triangle shoulder-elbow-wrist with the requested apex angle, elbow behind the arm line
        half = np.radians(_arr(elbow_deg, n)) / 2
        v = wrist - sh
        perp = np.stack([-v[:, 1], v[:, 0]], axis=1) * facing  # unnormalised: |perp| = |v|
        elbow = (sh + wrist) / 2 + perp * (0.5 / np.tan(half))[:, None]
    else:
        elbow = (sh + wrist) / 2
    out |= {"wrist": wrist, "elbow": elbow}

    xy = np.zeros((n, len(KEYPOINTS), 2))
    conf = np.ones((n, len(KEYPOINTS)))
    for name in KEYPOINTS:
        base = name[2:] if name[:2] in ("l_", "r_") else name
        xy[:, KP[name]] = out[base] if base in out else out["nose"]  # eyes and ears sit on the nose
        if name.startswith("r_"):
            conf[:, KP[name]] = 0.9
    return PoseTrack(xy_px=xy, conf=conf)


def pose_for_pull(bar: BarTrack, facing: int = 1, crouch=None, torso_lean=None, **kw) -> PoseTrack:
    """Lifter for a lift from the floor: wrists on the bar, feet planted 8 cm behind it.

    By default the lifter starts crouched and leaning over the bar and straightens as it rises.
    """
    _, y = metric(bar)
    if crouch is None:
        crouch = 0.6 * np.clip(1 - y / 0.55, 0, 1)
    if torso_lean is None:
        torso_lean = 10 + 35 * np.clip(1 - y / 0.9, 0, 1)
    x0, y0 = bar.xy_px[0]
    ankle = (x0 - facing * 0.08 / SCALE, y0 + (0.225 - ANKLE_H * kw.get("body_scale", 1.0)) / SCALE)
    return make_pose(bar.xy_px, ankle, facing=facing, crouch=crouch, torso_lean=torso_lean, **kw)


def pose_for_rack(bar: BarTrack, facing: int = 1, rack: str = "back", crouch_max: float = 1.0, torso_lean=None,
                  **kw) -> PoseTrack:
    """Lifter with the bar on the shoulders (squats, jerks from the rack). Crouch follows the bar down.

    rack = "back": elbows under and behind the shoulders; "front": elbows up in front of them.
    """
    _, y = metric(bar)
    down = np.clip(-y / max(1e-6, -y.min()), 0, 1) if y.min() < 0 else np.zeros_like(y)
    crouch = crouch_max * down
    if torso_lean is None:
        torso_lean = 10 + 25 * down
    s = kw.get("body_scale", 1.0)
    x0, y0 = bar.xy_px[0]
    shoulder_above_ankle = ((SHIN + THIGH) + TORSO * np.cos(np.radians(10))) * s
    ankle = (x0 - facing * 0.08 * s / SCALE, y0 + shoulder_above_ankle / SCALE)
    offset = (0.25 * s, -0.05 * s) if rack == "front" else (-0.05 * s, -0.25 * s)
    return make_pose(bar.xy_px, ankle, facing=facing, crouch=crouch, torso_lean=torso_lean, elbow_offset=offset, **kw)


def pose_for_jerk(bar: BarTrack, stand: float = 0.60) -> PoseTrack:
    """Lifter for `jerks`: as `pose_for_rack`, but dropping under the bar after each drive.

    From the bar passing 0.25 m on the way up until it is at `stand`, the arms are straight and the
    knees bent by whatever the bar is short of its height with the lifter standing.
    """
    _, y = metric(bar)
    crouch = np.clip(-y / 0.63, 0, 1)
    under = False
    for i in range(1, len(y)):
        under = (under or y[i - 1] < 0.25 <= y[i]) and y[i] < stand - 0.01
        if under:
            crouch[i] = (stand - y[i]) / 0.63
    x0, y0 = bar.xy_px[0]
    ankle = (x0 - 0.08 / SCALE, y0 + (SHIN + THIGH + TORSO * np.cos(np.radians(10))) / SCALE)
    return make_pose(bar.xy_px, ankle, crouch=crouch, elbow_offset=(0.25, -0.05))


# ---------------------------------------------------------------------- frames and video


def background(size=(540, 720), seed: int = 0) -> np.ndarray:
    """A cluttered, softly textured gym wall with a rack upright."""
    rng = np.random.default_rng(seed)
    h, w = size
    bg = cv2.GaussianBlur(rng.integers(60, 200, (h, w, 3), dtype=np.uint8), (0, 0), 6)
    cv2.rectangle(bg, (40, 60), (140, min(480, h - 20)), (90, 90, 90), -1)  # a rack upright
    return bg


def draw_plate(img: np.ndarray, centre, radius: float, aspect: float = 1.0) -> None:
    """A dark bumper plate with a pale hub; `aspect` < 1 squashes it horizontally (camera off side-on)."""
    c = (round(centre[0]), round(centre[1]))
    axes = (max(1, round(radius * aspect)), round(radius))
    cv2.ellipse(img, c, axes, 0, 0, 360, (25, 25, 25), -1, cv2.LINE_AA)
    cv2.ellipse(img, c, (max(1, axes[0] // 4), axes[1] // 4), 0, 0, 360, (170, 170, 170), -1, cv2.LINE_AA)


def plate_frames(n: int = 60, size=(540, 720), radius: int = 40, seed: int = 0, aspect: float = 1.0,
                 static_plate: tuple[float, float] | None = None):
    """Frames with a dark plate moving up over a cluttered background. Returns frames and true centres.

    `static_plate` adds a second, identical plate that never moves (one stored on a rack).
    """
    bg = background(size, seed)
    if static_plate is not None:
        draw_plate(bg, static_plate, radius, aspect)
    centres, frames = [], []
    for i in range(n):
        c = (300 + 0.3 * i, 460 - 5.0 * i)
        img = bg.copy()
        draw_plate(img, c, radius, aspect)
        frames.append(img)
        centres.append(c)
    return frames, np.array(centres)


def squat_centres(reps: int = 1, fps: float = 30.0, radius: int = 40, top=(200.0, 120.0), depth_m: float = 0.55,
                  lead_s: float = 0.6) -> np.ndarray:
    """Plate centres (N, 2) in pixels for a bar going down and up like a squat."""
    period = 2.6
    t = np.arange(0, lead_s + reps * period + 0.4, 1 / fps)
    depth_px = depth_m / 0.45 * 2 * radius
    y = np.zeros_like(t)
    for i in range(reps):
        t0 = lead_s + i * period
        y += _curve([(t0, 0), (t0 + 1.0, depth_px), (t0 + 2.0, 0)], t) * ((t >= t0) & (t <= t0 + 2.0))
    return np.stack([np.full_like(t, top[0]), top[1] + y], axis=1)


def write_video(path: Path, centres: np.ndarray, fps: float = 30.0, size=(400, 360), radius: int = 40,
                seed: int = 0) -> Path:
    """An H.264 clip of a plate following `centres` over the textured background. `size` is (height, width)."""
    from oly_coach.video import Writer

    bg = background(size, seed)
    with Writer(path, fps, (size[1], size[0])) as w:
        for c in centres:
            img = bg.copy()
            draw_plate(img, c, radius)
            w.write(img)
    return Path(path)


def squat_video(path: Path, reps: int = 1, fps: float = 30.0) -> tuple[Path, np.ndarray]:
    """A tiny squat-like clip (plate radius 40 px). Returns the path and the true plate centres."""
    centres = squat_centres(reps, fps)
    return write_video(path, centres, fps), centres


# --------------------------------------------------------------- a lift filmed from anywhere


def _noise(n: int, sd: float, rng: np.random.Generator) -> np.ndarray:
    """Detector noise as the real tracks have it: half of it new in every frame, half wandering over a few."""
    white = rng.normal(0, sd, n)
    slow = np.convolve(rng.normal(0, 1, n + 8), np.ones(9) / 3.0, mode="valid") * sd
    return (white + slow) / np.sqrt(2)


def filmed(
    bar: BarTrack,
    pose: PoseTrack,
    angle: float = 40.0,
    near: int = 1,
    facing: int = 1,
    side: np.ndarray | float = 0.0,
    turn: np.ndarray | float = 0.0,
    tilt: np.ndarray | float = 0.0,
    start_height: float = 0.225,
    roll: float = 0.0,
    pitch: float = 0.0,
    eye: float = 1.0,
    distance: float = 3.0,
    off_centre: float = 0.0,
    noise_px: float = 0.0,
    sleeve: bool = False,
    seed: int = 0,
) -> tuple[list[BarTrack], PoseTrack, Camera]:
    """A side-on lift put into the world in 3D and filmed by a phone `angle` degrees off side-on.

    `bar` and `pose` are the lift as this module's other functions make it (facing right, side-on); they are read
    back as metres forward and up. The bar is level with the lifter square to it, except that it turns
    `turn` degrees to the lifter's left, has its right end `tilt` metres higher than its left, and goes `side`
    metres toward the nearer plate along with the lifter's whole body. `near` is the side of the picture the nearer
    plate is on; with `facing` (+1 = right in the picture) it says whether the camera is in front or behind.
    `sleeve` puts the bar's sleeve into the nearer plate's box while the bar is low, as the detector does.
    Returns the plate tracks, the pose and the camera.
    """
    n, rng = len(bar), np.random.default_rng(seed)
    a = np.radians(angle)
    cam = Camera(1080.0, 1920.0, roll, pitch)
    ahead = facing * np.array([np.cos(a), near * np.sin(a)])  # in X (right) and Z (away)
    to_near = np.array([near * np.sin(a), -np.cos(a)])
    left = facing * np.array([-near * np.sin(a), np.cos(a)])
    middle = np.array([off_centre, distance])

    def metres(px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # forward of the bar's start, and up from the floor
        return (px[:, 0] - bar.xy_px[0, 0]) * SCALE, start_height - (px[:, 1] - bar.xy_px[0, 1]) * SCALE

    def seen(ground: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 2) pixels and (N,) distance along the lens axis of points over `ground` (X, Z) at height `up`."""
        r, p = np.radians(roll), np.radians(pitch)
        y = up - eye
        z = ground[:, 1] * np.cos(p) + y * np.sin(p)
        v = y * np.cos(p) - ground[:, 1] * np.sin(p)
        x = ground[:, 0] * np.cos(r) + v * np.sin(r)
        v = v * np.cos(r) - ground[:, 0] * np.sin(r)
        return np.stack([cam.width / 2 + cam.focal * x / z, cam.height / 2 - cam.focal * v / z], axis=1), z

    shift = _arr(side, n)[:, None] * to_near
    fwd, up = metres(bar.xy_px)
    at = middle + fwd[:, None] * ahead + shift
    phi, lean = np.radians(_arr(turn, n)), _arr(tilt, n)
    along_left = np.stack([left[0] * np.cos(phi) - left[1] * np.sin(phi), left[0] * np.sin(phi) + left[1] * np.cos(phi)], axis=1)
    plates = []
    for sign in (1, -1):  # the left-hand plate, the right-hand one
        xy, z = seen(at + sign * 0.68 * along_left, up - sign * lean / 2)
        r_px = cam.focal * 0.225 / z
        aspect = np.full(n, max(0.35, float(np.cos(a))))
        if noise_px:
            xy = xy + np.stack([_noise(n, noise_px, rng), _noise(n, noise_px / 2, rng)], axis=1)
        nearer = float(np.median(z)) < distance
        if sleeve and nearer:
            low = up < up[0] + 0.4 if start_height < 0.5 else up < np.median(up)
            xy[low, 0] += near * 0.25 * r_px[low]
            aspect[low] += 0.25
        plates.append(BarTrack(xy, r_px, np.full(n, 0.9), aspect))
    plates.sort(key=lambda p: float(np.median(p.xy_px[:, 0])))

    apart = {"wrist": 0.40, "elbow": 0.30, "shoulder": 0.20, "hip": 0.12}
    pts = np.zeros_like(pose.xy_px)
    for name, i in KP.items():
        f, h = metres(pose.xy_px[:, i])
        lateral = apart.get(name[2:], 0.15) * (1 if name.startswith("l_") else -1) if name[:2] in ("l_", "r_") else 0.0
        xy, _ = seen(middle + f[:, None] * ahead + lateral * left + shift, h)
        pts[:, i] = xy + (np.stack([_noise(n, 0.8 * noise_px, rng), _noise(n, 0.8 * noise_px, rng)], axis=1) if noise_px else 0.0)
    return plates, PoseTrack(pts, pose.conf.copy()), cam


# ------------------------------------------------------------------------------ helpers


def codes(rep) -> dict[str, str]:
    """Finding code -> severity for one analysed rep, without `path_deviation`, which describes every rep."""
    return {f.code: f.severity for f in rep.findings if f.code != "path_deviation"}


def kin(bar: BarTrack, pose: PoseTrack | None = None):
    """Bar kinematics the way `analyse` builds them."""
    from oly_coach.kinematics import bar_kinematics, facing_direction

    return bar_kinematics(bar, FPS, facing=facing_direction(pose) if pose is not None else 1)


# ------------------------------------------------------------------------------ 3D body


def figure3d(knee: float = 180.0, trunk: float = 0.0, shin: float = 0.0, yaw: float = 0.0, n: int = 60) -> np.ndarray:
    """(n, 15, 3) joints of a symmetric lifter with the given knee angle, trunk lean and shin lean (degrees).

    Built facing +x in a frame with y up, then turned `yaw` degrees about the vertical and put
    in camera coordinates (y down), 4 m in front of the lens. Angles must not depend on `yaw`.
    """
    def lean(deg: float, length: float) -> np.ndarray:  # a segment tilted forward from vertical
        return length * np.array([np.sin(np.radians(deg)), np.cos(np.radians(deg)), 0.0])

    pts = {}
    for s, z in (("l", -0.15), ("r", 0.15)):
        ankle = np.array([0.0, 0.08, z])
        knee_p = ankle + lean(shin, 0.42)
        hip = knee_p + lean(shin - (180.0 - knee), 0.45)  # the thigh leans back by what the knee is bent
        shoulder = hip + lean(trunk, 0.50)
        pts |= {f"{s}_ankle": ankle, f"{s}_toe": ankle + np.array([0.18, -0.06, 0.0]), f"{s}_knee": knee_p,
                f"{s}_hip": hip, f"{s}_shoulder": shoulder, f"{s}_elbow": shoulder + np.array([0.0, -0.28, 0.0]),
                f"{s}_wrist": shoulder + np.array([0.1, -0.5, 0.0])}
    pts["head"] = (pts["l_shoulder"] + pts["r_shoulder"]) / 2 + lean(trunk, 0.25)
    c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    turn = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    world = np.array([turn @ pts[name] for name in BODY3D_NAMES])
    cam = world * np.array([1.0, -1.0, 1.0]) + np.array([0.0, 1.0, 4.0])
    return np.repeat(cam[None], n, axis=0)
