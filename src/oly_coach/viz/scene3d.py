"""The viewer recording (Rerun): the clip with its tracking drawn on, a metric point cloud of the gym
and lifter with a 3D skeleton and bar path, the 3D body model when there is one, and the coaching output.

Single static camera, so there is no parallax to triangulate from. Geometry
comes from per-frame monocular depth, made consistent like this:

  1. one focal length for the whole clip (median of the model's per-frame estimates)
  2. each frame's depth is rescaled so its static background agrees with the first frame
  3. absolute scale comes from the plate: a 450 mm disc of known pixel size sits at a known distance
  4. the background is the per-pixel temporal median (steady, and fills in behind the lifter);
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
from ..depth import DepthEstimator, backproject, edge_mask
from ..kinematics import PLATE_DIAMETER_M
from ..types import KP, SHAFT_CONF, SKELETON, BarTrack, PoseTrack
from .overlay import speed_colour

MAX_LIFTER_POINTS = 12000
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


def _lifter_mask(shape, s: float, pose: PoseTrack | None, bar: BarTrack, t: int) -> np.ndarray:
    """Generous box around the lifter plus the plate, at depth-map resolution."""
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
        cv2.circle(tmp, (int(c[0]), int(c[1])), int(bar.radius_px[t] * s * 1.3) + 2, 1, -1)
        m |= tmp.astype(bool)
    return m


def _log_tracking(rr, pose: PoseTrack | None, bar: BarTrack, t: int, s: float) -> None:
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
) -> Path:
    import rerun as rr
    import rerun.blueprint as rrb

    k, fps = res.bar, res.analysis.fps
    est = DepthEstimator(model, device)

    # ---- pass 1: depth for every Nth frame
    idx, depths, confs, focals, images = [], [], [], [], []
    for t, frame in enumerate(video.frames(src)):
        if t % every or t >= len(bar):
            continue
        d, c, K = est(frame)
        idx.append(t)
        depths.append(d.astype(np.float32))
        confs.append(c)
        focals.append((K[0, 0], K[1, 1]))
        images.append(cv2.resize(frame, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        full_w = frame.shape[1]
    if not idx:
        raise ValueError("no frames for the point cloud")
    h, w = depths[0].shape
    s = w / full_w  # full-res pixels -> depth-map pixels
    fx, fy = np.median(np.array(focals), axis=0)
    K = np.array([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]], dtype=np.float32)

    # ---- consistent scale across frames from the static background
    masks = [_lifter_mask((h, w), s, pose, bar, t) for t in idx]
    ref, ref_static = depths[0], ~masks[0]
    for i in range(1, len(depths)):
        both = ref_static & ~masks[i]
        if both.sum() > 500:
            depths[i] *= float(np.median(ref[both] / depths[i][both]))

    # ---- absolute scale from the plate: Z = f * (true radius) / (pixel radius)
    ratios = []
    for i, t in enumerate(idx):
        if bar.conf[t] > 0.5 and np.isfinite(bar.radius_px[t]):
            c = (bar.xy_px[t] * s).astype(int)
            r = max(1, int(bar.radius_px[t] * s * 0.5))
            patch = depths[i][max(0, c[1] - r): c[1] + r + 1, max(0, c[0] - r): c[0] + r + 1]
            if patch.size:
                ratios.append(fx * (PLATE_DIAMETER_M / 2) / (bar.radius_px[t] * s) / float(np.median(patch)))
    metric = float(np.median(ratios)) if ratios else 1.0
    depths = [d * metric for d in depths]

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

    # bar end in 3D: pixel track plus distance from the plate's apparent size
    # With a fixed camera the bar stays at a near-constant distance, and the per-frame radius is
    # too noisy to resolve the small changes, so one robust distance is used for the whole clip.
    seen = (bar.conf > 0.5) & np.isfinite(bar.radius_px)
    r_typ = float(np.median(bar.radius_px[seen])) if seen.any() else float(np.nanmedian(bar.radius_px))
    z_plate = np.full(len(bar), fx * (PLATE_DIAMETER_M / 2) / (r_typ * s))
    first = int(np.argmax(k.valid))
    origin = bar.xy_px[first]
    path_px = np.stack([origin[0] + k.x * k.view_aspect * k.facing / k.m_per_px, origin[1] - k.y / k.m_per_px], axis=1)
    path_px = (path_px - (path_px[first] - origin)) * s
    path3d = np.stack([(path_px[:, 0] - K[0, 2]) / fx * z_plate, (path_px[:, 1] - K[1, 2]) / fy * z_plate, z_plate], axis=1)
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
                u, v = int(np.clip(pts2[j, 0], 0, w - 1)), int(np.clip(pts2[j, 1], 0, h - 1))
                z = float(np.median(d[max(0, v - 2): v + 3, max(0, u - 2): u + 3]))
                pts3[j] = ((pts2[j, 0] - K[0, 2]) / fx * z, (pts2[j, 1] - K[1, 2]) / fy * z, z)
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
                     metric=metric, n_ratios=len(ratios), idx=idx)
    return out_path
