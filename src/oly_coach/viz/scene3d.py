"""The viewer recording (Rerun): the clip with its tracking drawn on, a metric point cloud of the gym
and lifter with a 3D skeleton and bar path, the 3D body model when there is one, and the coaching output.

Single static camera, so there is no parallax to triangulate from. Geometry
comes from per-frame monocular depth, made consistent like this:

  1. one focal length, the same up and down as across: that of camera.py, which the bar path uses too.
     The depth model's own is not used (see depth.py)
  2. each frame's depth is rescaled so its static background agrees with the first frame
  3. absolute scale comes from the lifter: standing upright they are as far away as the report's scale
     says, from their height if it was given and otherwise from the plates
  4. the model puts the lifter a little nearer or farther from one frame to the next, which makes them
     grow and shrink; their distance is smoothed over a second
  5. the background is the per-pixel temporal median (steady, and fills in behind the lifter);
     only the lifter and barbell region is re-logged every frame
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .. import report, video
from ..analysis import Result
from ..body3d import NAMES as BODY_NAMES
from ..body3d import Body3D
from ..camera import Camera
from ..depth import DepthEstimator, backproject, edge_mask
from ..trackers.barbell import stature_px
from ..types import KP, SHAFT_CONF, SKELETON, BarTrack, PoseTrack
from .overlay import speed_colour

MAX_LIFTER_POINTS = 12000
TRUNK = ("l_shoulder", "r_shoulder", "neck", "l_hip", "r_hip", "pelvis")
UPRIGHT = 0.05  # ankle to head within this share of standing height: the lifter is upright, and where they usually stand
STEADY_S = 1.0  # the lifter's distance is a running median over this long
JITTER = 1.25  # a distance off from that by more than this factor is not the model wavering: someone is in front
BODY_BONES = [("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
              ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
              ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("l_ankle", "l_toe"),
              ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("r_ankle", "r_toe")]
_SEEN, _ON_SHAFT, _CARRIED = (80, 255, 80), (0, 200, 255), (255, 200, 0)  # RGB: plate seen, on the shaft, carried by the hands


def coaching_now(res: Result) -> list[tuple[int, str]]:
    """(frame, markdown) for the panel that follows the timeline: what to say from that frame on."""
    an = res.analysis
    head = f"# {an.lift.replace('_', ' ').capitalize()}: {len(an.reps)} rep{'' if len(an.reps) == 1 else 's'} found\n\n"
    out = [(0, head + ("Scrub to a rep to see its feedback here. The whole report is in the Report tab."
                       if an.reps else "No complete rep was found, so there is no feedback."))]
    for r in an.reps:
        text = "\n".join(report.rep_lines(r, metrics=False)[1:]).strip() or "No findings for this rep."
        out.append((r.start, f"# Rep {r.index} of {len(an.reps)}\n\n{text}"))
    return out


def layout(rrb, body: bool, coaching: bool):
    """Clip, point cloud and body model side by side, with the coaching output and the bar's time series."""
    views = [rrb.Spatial2DView(origin="world/camera/image", name="Clip"),
             rrb.Spatial3DView(origin="world", contents=["+ world/**", "- world/camera/image/**"], name="Point cloud")]
    if body:
        views.append(rrb.Spatial3DView(origin="body", name="Body model"))
    series = [rrb.TimeSeriesView(origin="bar/height_m", name="Bar height (m)"),
              rrb.TimeSeriesView(origin="bar/vertical_speed_mps", name="Bar vertical speed (m/s)")]
    side = [rrb.TextDocumentView(origin="coaching/now", name="Coaching: this rep"),
            rrb.Tabs(rrb.TextDocumentView(origin="coaching/report", name="Report"), *series)] if coaching else series
    return rrb.Blueprint(rrb.Horizontal(*views, rrb.Vertical(*side), column_shares=[*[3] * len(views), 2]), collapse_panels=True)


def _lifter_mask(shape, s: float | np.ndarray, pose: PoseTrack | None, bar: BarTrack, t: int) -> np.ndarray:
    """Generous box around the lifter plus the plate, at depth-map resolution. `s` takes full-size pixels to
    the depth map's: one factor, or one for x and one for y."""
    h, w = shape
    m = np.zeros((h, w), dtype=bool)
    if pose is not None:
        pts = pose.xy_px[t][pose.conf[t] > 0.3]
        if len(pts) >= 4:
            lo, hi = pts.min(axis=0) * s, pts.max(axis=0) * s
            pad = np.array([0.6, 0.2]) * (hi - lo) + 4  # wide: the bar sticks out well past the body
            x0, y0 = np.maximum(0, np.floor(lo - pad)).astype(int)
            x1, y1 = np.ceil(hi + pad).astype(int)
            m[y0:y1, x0:x1] = True
    if np.isfinite(bar.xy_px[t]).all() and np.isfinite(bar.radius_px[t]):
        tmp = np.zeros((h, w), dtype=np.uint8)
        c = bar.xy_px[t] * s
        cv2.circle(tmp, (int(c[0]), int(c[1])), int(bar.radius_px[t] * np.mean(s) * 1.3) + 2, 1, -1)
        m |= tmp.astype(bool)
    return m


def lifter_scale(res: Result, pose: PoseTrack | None) -> float:
    """Metres per full-size pixel where the lifter stands: from their height if it was given, else the report's."""
    if pose is not None and res.stature_given and res.stature_m:
        return res.stature_m / stature_px(pose)
    return res.bar.m_per_px


def _depth_at(depth: np.ndarray, at: np.ndarray, half: int) -> float:
    """Median of the depth map in a small square about a pixel of it; NaN off the map."""
    h, w = depth.shape
    if not (np.isfinite(at).all() and 0 <= at[0] < w and 0 <= at[1] < h):
        return float("nan")
    u, v = int(at[0]), int(at[1])
    return float(np.median(depth[max(0, v - half): v + half + 1, max(0, u - half): u + half + 1]))


def _lifter_depth(depths: list[np.ndarray], idx: list[int], s: np.ndarray, pose: PoseTrack | None, bar: BarTrack) -> np.ndarray:
    """Per logged frame, how deep the depth map has the lifter, by their trunk. Without a pose, the plate that
    was followed. The middle of the bar will not do: overhead the map shows the wall behind it."""
    out = np.full(len(idx), np.nan)
    for i, t in enumerate(idx):
        if pose is not None:
            seen = [_depth_at(depths[i], pose.xy_px[t, KP[n]] * s, 2) for n in TRUNK if pose.conf[t, KP[n]] > 0.3]
            seen = [z for z in seen if np.isfinite(z)]
            if len(seen) >= 3:
                out[i] = np.median(seen)
        elif bar.conf[t] > 0.5 and np.isfinite(bar.radius_px[t]):
            out[i] = _depth_at(depths[i], bar.xy_px[t] * s, max(1, int(bar.radius_px[t] * s.mean() * 0.5)))
    return out


def _upright(idx: list[int], pose: PoseTrack | None) -> np.ndarray:
    """Which logged frames show the lifter standing up straight, as far away as the scale from their height is for."""
    if pose is None:
        return np.ones(len(idx), dtype=bool)
    ankles = (pose.point("l_ankle")[idx, 1] + pose.point("r_ankle")[idx, 1]) / 2
    standing = 0.96 * stature_px(pose)  # the ankle joints are 4% of standing height above the floor
    return np.abs((ankles - pose.point("head")[idx, 1]) / standing - 1.0) < UPRIGHT


def _steady(x: np.ndarray, half: int) -> np.ndarray:
    """Running median that leaves gaps as they are."""
    out = np.full(len(x), np.nan)
    for i in np.flatnonzero(np.isfinite(x)):
        out[i] = np.nanmedian(x[max(0, i - half): i + half + 1])
    return out


def _log_tracking(rr, pose: PoseTrack | None, bar: BarTrack, t: int, s: np.ndarray) -> None:
    """What was tracked in this frame, drawn on the clip: skeleton, bar position and the barbell."""
    if pose is not None:
        ok = pose.conf[t] > 0.3
        strips = [[pose.xy_px[t, KP[a]] * s, pose.xy_px[t, KP[b]] * s] for a, b in SKELETON if ok[KP[a]] and ok[KP[b]]]
        rr.log("world/camera/image/skeleton", rr.LineStrips2D(strips, colors=[255, 255, 255], radii=1.0) if strips else rr.Clear(recursive=False))
    if not np.isfinite(bar.xy_px[t]).all():
        rr.log("world/camera/image/bar", rr.Clear(recursive=True))
        return
    colour = _SEEN if bar.conf[t] > 0.5 else _ON_SHAFT if bar.conf[t] >= SHAFT_CONF else _CARRIED
    rr.log("world/camera/image/bar/middle", rr.Points2D([bar.xy_px[t] * s], colors=[colour], radii=3.0))
    if bar.ends_px is not None and np.isfinite(bar.ends_px[t]).all():
        rr.log("world/camera/image/bar/barbell", rr.LineStrips2D([bar.ends_px[t] * s], colors=[colour], radii=1.0))
    else:
        rr.log("world/camera/image/bar/barbell", rr.Clear(recursive=False))


def _log_body(rr, body: Body3D, j: int | None) -> None:
    """The 3D body model's joints for this frame; nothing outside the lifts it was run on."""
    if j is None:
        rr.log("body", rr.Clear(recursive=True))
        return
    pts = body.joints[j]
    at = {n: pts[i] for i, n in enumerate(BODY_NAMES)}
    with np.errstate(invalid="ignore"):
        mid = [(at["l_shoulder"] + at["r_shoulder"]) / 2, (at["l_hip"] + at["r_hip"]) / 2]
    strips = [[at[a], at[b]] for a, b in BODY_BONES] + [[mid[1], mid[0]], [mid[0], at["head"]]]
    strips = [st for st in strips if np.isfinite(st).all()]
    rr.log("body/skeleton", rr.LineStrips3D(strips, colors=[255, 255, 255], radii=0.012))
    rr.log("body/joints", rr.Points3D(pts[np.isfinite(pts).all(axis=1)], colors=[255, 200, 60], radii=0.03))


def log_scene(
    src: Path,
    out_path: Path,
    res: Result,
    bar: BarTrack,
    pose: PoseTrack | None = None,
    every: int = 2,
    device: str = "auto",
    model: str = "small",
    spawn: bool = False,
    debug: dict | None = None,
    body3d: Body3D | None = None,
    title: str = "",
    camera: Camera | None = None,
) -> Path:
    """Write the recording. `camera` is the one the clip was filmed with; its focal length is used here. By default it
    is the one the bar path was measured with, or the usual phone."""
    import rerun as rr
    import rerun.blueprint as rrb

    k, fps = res.bar, res.analysis.fps
    est = DepthEstimator(model, device)

    # ---- pass 1: depth for every Nth frame
    idx, depths, confs, images = [], [], [], []
    full_w = full_h = 0
    for t, frame in enumerate(video.frames(src)):
        if t % every or t >= len(bar):
            continue
        d, c = est(frame)
        idx.append(t)
        depths.append(d.astype(np.float32))
        confs.append(c)
        images.append(cv2.resize(frame, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        full_h, full_w = frame.shape[:2]
    if not idx:
        raise ValueError("no frames for the point cloud")
    h, w = depths[0].shape
    s = np.array([w / full_w, h / full_h])  # full-size pixels -> depth-map pixels; not quite the same both ways
    camera = camera or k.camera or Camera(full_w, full_h)
    K = camera.matrix(w, h)

    # ---- consistent scale across frames from the static background
    masks = [_lifter_mask((h, w), s, pose, bar, t) for t in idx]
    ref, ref_static = depths[0], ~masks[0]
    for i in range(1, len(depths)):
        both = ref_static & ~masks[i]
        if both.sum() > 500:
            depths[i] *= float(np.median(ref[both] / depths[i][both]))

    # ---- absolute scale from the lifter: something that is m metres per pixel is focal * m away
    away = camera.focal * lifter_scale(res, pose)
    near = _lifter_depth(depths, idx, s, pose, bar)
    steady = _steady(near, half=max(1, round(STEADY_S * fps / every / 2)))
    known = np.isfinite(steady)
    standing = known & _upright(idx, pose)
    metric = away / float(np.median(steady[standing if standing.any() else known])) if known.any() else 1.0
    depths = [d * metric for d in depths]
    with np.errstate(invalid="ignore"):
        hold = steady / near
        hold = np.where((hold > 1 / JITTER) & (hold < JITTER), hold, 1.0)  # what puts the lifter at the steady distance

    # ---- recording
    rr.init("oly-coach", spawn=spawn, default_blueprint=layout(rrb, body3d is not None, coaching=True))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rr.save(str(out_path))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)
    rr.log("world/camera", rr.Pinhole(image_from_camera=K, resolution=[w, h], image_plane_distance=0.4), static=True)
    rr.log("coaching/report", rr.TextDocument(report.to_markdown(res, title), media_type=rr.MediaType.MARKDOWN), static=True)
    now = coaching_now(res)
    body_at = {int(f): j for j, f in enumerate(body3d.frames)} if body3d is not None else {}
    if body3d is not None:
        rr.log("body", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)

    # static background: temporal median over the frames where each pixel is not covered by the lifter
    stack = np.stack(depths)
    cover = np.stack(masks)
    bg = np.ma.median(np.ma.array(stack, mask=cover), axis=0).filled(np.nan)
    bg_rgb = np.ma.median(np.ma.array(np.stack(images), mask=np.repeat(cover[..., None], 3, axis=-1)), axis=0).filled(0)
    conf_ok = np.median(np.stack(confs), axis=0) > 1.05
    keep_bg = np.isfinite(bg) & conf_ok & edge_mask(np.nan_to_num(bg, nan=0.0))
    rr.log("world/background", rr.Points3D(backproject(np.nan_to_num(bg), K)[keep_bg], colors=bg_rgb[keep_bg].astype(np.uint8),
                                           radii=0.004), static=True)

    # the bar in 3D: its place in the picture, at the lifter's distance. With a fixed camera that is nearly
    # constant, and what the pictures say about the small changes is too noisy to use, so it is one for the clip.
    first = int(np.argmax(k.valid))
    origin = bar.xy_px[first]
    path_px = np.stack([origin[0] + k.x * k.view_aspect * k.facing / k.m_per_px, origin[1] - k.y / k.m_per_px], axis=1)
    path_px = (path_px - (path_px[first] - origin)) * s
    path3d = np.concatenate([(path_px - K[:2, 2]) / np.diag(K)[:2], np.ones((len(bar), 1))], axis=1) * away
    rep_of = np.full(len(k.y), -1)
    for i, r in enumerate(res.analysis.reps):
        rep_of[r.start: r.end + 1] = i

    rng = np.random.default_rng(0)
    for i, t in enumerate(idx):
        rr.set_time("time", duration=t / fps)
        rr.set_time("frame", sequence=t)
        d, m = depths[i], masks[i]
        # inside the lifter's box, keep only what stands in front of the empty-gym background
        in_front = ~np.isfinite(bg) | (bg - d > 0.08)
        keep = m & in_front & (confs[i] > 1.02) & edge_mask(d)
        d = d * hold[i]
        pts, cols = backproject(d, K)[keep], images[i][keep]
        if len(pts) > MAX_LIFTER_POINTS:  # keeps a 10 s clip to a few tens of MB
            pick = rng.choice(len(pts), MAX_LIFTER_POINTS, replace=False)
            pts, cols = pts[pick], cols[pick]
        rr.log("world/lifter", rr.Points3D(pts, colors=cols, radii=0.008))
        if debug is not None:
            debug.setdefault("lifter", []).append((pts, cols))
        rr.log("world/camera/image", rr.Image(images[i]).compress(jpeg_quality=80))
        while now and now[0][0] <= t:
            rr.log("coaching/now", rr.TextDocument(now.pop(0)[1], media_type=rr.MediaType.MARKDOWN))
        _log_tracking(rr, pose, bar, t, s)
        if body3d is not None:
            _log_body(rr, body3d, body_at.get(t))

        if pose is not None:
            pts2 = pose.xy_px[t] * s
            ok = pose.conf[t] > 0.3
            pts3 = np.full((len(pts2), 3), np.nan)
            for j in np.flatnonzero(ok):
                z = _depth_at(d, np.clip(pts2[j], 0, [w - 1, h - 1]), 2)
                pts3[j] = ((pts2[j, 0] - K[0, 2]) / K[0, 0] * z, (pts2[j, 1] - K[1, 2]) / K[1, 1] * z, z)
            strips = [[pts3[KP[a]], pts3[KP[b]]] for a, b in SKELETON if ok[KP[a]] and ok[KP[b]]]
            if strips:
                rr.log("world/skeleton", rr.LineStrips3D(strips, colors=[255, 255, 255], radii=0.008))
                rr.log("world/joints", rr.Points3D(pts3[ok], colors=[255, 200, 60], radii=0.02))

        ri = rep_of[t]
        if ri >= 0:
            r = res.analysis.reps[ri]
            seg = path3d[r.start: t + 1]
            if len(seg) >= 2:
                cols = [speed_colour(v)[::-1] for v in k.speed[r.start + 1: t + 1]]
                rr.log(f"world/bar_path/rep_{r.index}",
                       rr.LineStrips3D([[seg[j], seg[j + 1]] for j in range(len(seg) - 1)], colors=cols, radii=0.008))
        rr.log("world/bar_end", rr.Points3D([path3d[t]], colors=[80, 255, 80], radii=0.03))
        rr.log("bar/height_m", rr.Scalars(float(k.y[t] - k.y[first])))
        rr.log("bar/vertical_speed_mps", rr.Scalars(float(k.vy[t])))
    rr.disconnect()
    if debug is not None:
        debug.update(K=K, bg=backproject(np.nan_to_num(bg), K)[keep_bg], bg_rgb=bg_rgb[keep_bg], path3d=path3d,
                     metric=metric, away=away, standing=standing, hold=hold, idx=idx)
    return out_path
