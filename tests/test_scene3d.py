"""Depth helpers and the 3D recording, with the depth model replaced by a flat wall."""

import numpy as np
import pytest

from oly_coach import depth as depth_module
from oly_coach import video
from oly_coach.analysis import analyse
from oly_coach.camera import Camera
from oly_coach.depth import backproject, edge_mask
from oly_coach.types import KP, BarTrack
from oly_coach.viz import scene3d

from . import synth

FOCAL = 0.86 * 400 / 2  # the usual one for the 360x400 clip, in the pixels of a depth map half its size


def intrinsics(w: int, h: int, f: float) -> np.ndarray:
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float32)


# --------------------------------------------------------------- depth helpers


def test_backproject_flat_wall():
    h, w = 40, 60
    pts = backproject(np.full((h, w), 2.0, np.float32), intrinsics(w, h, 100.0))
    assert pts.shape == (h, w, 3)
    assert np.allclose(pts[..., 2], 2.0)
    # pixel centres: the four pixels around the principal point are half a pixel off-axis
    assert pts[20, 30, :2] == pytest.approx([0.5 / 100 * 2, 0.5 / 100 * 2])
    assert pts[0, 0, :2] == pytest.approx([(0.5 - 30) / 100 * 2, (0.5 - 20) / 100 * 2])
    # x grows to the right, y downward
    assert np.all(np.diff(pts[..., 0], axis=1) > 0) and np.all(np.diff(pts[..., 1], axis=0) > 0)


def test_backproject_scales_with_depth():
    K = intrinsics(8, 8, 50.0)
    near, far = backproject(np.full((8, 8), 1.0, np.float32), K), backproject(np.full((8, 8), 3.0, np.float32), K)
    assert np.allclose(far, 3 * near)


def test_edge_mask_flags_depth_discontinuities_only():
    d = np.full((40, 60), 2.0, np.float32)
    d[:, 30:] = 4.0  # a step: the lifter in front of a wall
    smooth = edge_mask(d)
    assert smooth.dtype == bool and smooth.shape == d.shape
    assert not smooth[:, 29:31].any()
    assert smooth[:, :28].all() and smooth[:, 32:].all()
    ramp = np.tile(np.linspace(2.0, 2.2, 60, dtype=np.float32), (40, 1))  # a wall seen at an angle
    assert edge_mask(ramp).all()
    assert not edge_mask(d, rel=0.0).any()


class FakeDepthSession:
    def __init__(self):
        self.shapes = []

    def run(self, _outputs, feed):
        x = feed["pixel_values"]
        self.shapes.append(x.shape)
        h, w = x.shape[-2:]
        return [np.full((1, 1, h, w), 1.5, np.float32), np.full((1, 1, h, w), 2.0, np.float32), None,
                intrinsics(w, h, 300.0)[None, None]]


def test_depth_estimator_preprocessing(monkeypatch, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    session = FakeDepthSession()
    made = {}

    def fake_session(path, providers):
        made.update(path=path, providers=providers)
        return session

    monkeypatch.setattr(ort, "InferenceSession", fake_session)
    monkeypatch.setattr(depth_module, "model_path", lambda size="small": tmp_path / f"{size}.onnx")  # no download
    est = depth_module.DepthEstimator("small", device="cpu")
    d, conf = est(np.zeros((400, 360, 3), np.uint8))
    assert made == {"path": str(tmp_path / "small.onnx"), "providers": ["CPUExecutionProvider", "CPUExecutionProvider"]}
    # long side 518, both sides multiples of the 14 px patch
    assert session.shapes == [(1, 1, 3, 518, 462)]
    assert d.shape == conf.shape == (518, 462)
    assert np.allclose(d, 1.5) and np.allclose(conf, 2.0)


# ------------------------------------------------------------------ lifter mask


def test_lifter_mask_covers_the_body_and_the_plate(snatch_bar, snatch_pose):
    shape, s = (500, 400), 0.5
    m = scene3d._lifter_mask(shape, s, snatch_pose, snatch_bar, 0)
    assert m.shape == shape and m.dtype == bool
    pts = (snatch_pose.xy_px[0] * s).astype(int)
    assert all(m[y, x] for x, y in pts if 0 <= x < 400 and 0 <= y < 500)
    cx, cy = (snatch_bar.xy_px[0] * s).astype(int)
    assert m[cy, cx] and m[cy, cx - 30]  # plate radius is 25 px at this scale, padded by 30 %
    assert not m[5, 5] and 0.02 < m.mean() < 0.6


def test_lifter_mask_without_pose_is_just_the_plate(snatch_bar):
    m = scene3d._lifter_mask((500, 400), 0.5, None, snatch_bar, 0)
    cx, cy = (snatch_bar.xy_px[0] * 0.5).astype(int)
    assert m[cy, cx]
    assert m.sum() == pytest.approx(np.pi * (25 * 1.3 + 2) ** 2, rel=0.1)


def test_lifter_mask_with_nothing_tracked_is_empty(snatch_bar):
    lost = BarTrack(np.full((3, 2), np.nan), np.full(3, np.nan), np.zeros(3))
    assert not scene3d._lifter_mask((100, 80), 0.5, None, lost, 1).any()


# ---------------------------------------------------------------- the recording


class FlatWall:
    """Stands in for DepthEstimator: everything is a wall 1.0 (arbitrary units) away, at half resolution."""

    calls = 0

    def __init__(self, model="small", device="auto"):
        self.model, self.device = model, device

    def __call__(self, frame):
        type(self).calls += 1
        h, w = frame.shape[0] // 2, frame.shape[1] // 2
        return np.ones((h, w), np.float32), np.full((h, w), 2.0, np.float32)


@pytest.fixture
def scene(squat_clip, tmp_path, monkeypatch):
    rr = pytest.importorskip("rerun")
    path, centres = squat_clip
    bar = BarTrack(centres.copy(), np.full(len(centres), 40.0), np.ones(len(centres)), np.ones(len(centres)))
    res = analyse(bar, 30.0)
    assert len(res.analysis.reps) == 1
    FlatWall.calls = 0
    monkeypatch.setattr(scene3d, "DepthEstimator", FlatWall)
    debug: dict = {}
    out = scene3d.log_scene(path, tmp_path / "sub" / "scene.rrd", res, bar, every=6, debug=debug)
    del rr
    return out, debug, bar, res, tmp_path


def test_log_scene_writes_a_recording(scene):
    out, debug, bar, _, tmp_path = scene
    assert out == tmp_path / "sub" / "scene.rrd" and out.stat().st_size > 10_000
    assert debug["idx"] == list(range(0, len(bar), 6))
    assert FlatWall.calls == len(debug["idx"])
    assert len(debug["lifter"]) == len(debug["idx"])


def test_log_scene_takes_metric_scale_from_the_plate(scene):
    """Z = f * (true radius) / (pixel radius): a 40 px plate, seen at half resolution."""
    _, debug, _, _, _ = scene
    z = FOCAL * 0.225 / 20.0
    assert debug["metric"] == pytest.approx(z, rel=0.01)  # the wall was 1.0 unit away
    assert debug["K"][0, 0] == debug["K"][1, 1] == pytest.approx(FOCAL) and tuple(debug["K"][:2, 2]) == (90.0, 100.0)
    assert np.allclose(debug["bg"][:, 2], z, rtol=0.01)
    assert debug["bg"].shape[1] == 3 and debug["bg_rgb"].shape == debug["bg"].shape


def test_log_scene_bar_path_is_in_metres(scene):
    _, debug, bar, res, _ = scene
    path = debug["path3d"]
    assert path.shape == (len(bar), 3)
    assert np.ptp(path[:, 1]) == pytest.approx(0.55, abs=0.02)  # the squat's depth, y down
    assert np.ptp(path[:, 0]) < 0.01
    bottom = res.analysis.reps[0].events["bottom"]
    assert abs(int(np.argmax(path[:, 1])) - bottom) <= 2
    assert np.allclose(path[:, 2], FOCAL * 0.225 / 20.0)


def test_log_scene_with_pose_and_no_frames(squat_clip, tmp_path, monkeypatch):
    pytest.importorskip("rerun")
    path, centres = squat_clip
    bar = BarTrack(centres.copy(), np.full(len(centres), 40.0), np.ones(len(centres)), np.ones(len(centres)))
    pose = synth.pose_for_rack(bar, body_scale=0.8)
    res = analyse(bar, 30.0, pose)
    monkeypatch.setattr(scene3d, "DepthEstimator", FlatWall)
    debug: dict = {}
    out = scene3d.log_scene(path, tmp_path / "scene.rrd", res, bar, pose, every=12, debug=debug)
    assert out.exists() and len(debug["idx"]) == 9

    short = BarTrack(centres[:0], np.zeros(0), np.zeros(0))
    with pytest.raises(ValueError, match="no frames"):
        scene3d.log_scene(path, tmp_path / "none.rrd", res, short, every=6)
    assert video.probe(path).n_frames == len(centres)


class Standee:
    """A depth model that sees a flat lifter in front of a wall, in units of its own. Its map is not quite in the
    picture's proportions, as the real one's is not, and the lifter's depth wavers from frame to frame."""

    unit, lifter, wall = 0.17, 3.0, 5.0  # metres
    wobble: tuple[float, ...] = (1.0,)
    box = (0, 0, 0, 0)  # the lifter's x0, y0, x1, y1 in the video

    def __init__(self, model="small", device="auto"):
        self.i = 0

    def __call__(self, frame):
        h, w = 210, 168  # 400 -> 210, 360 -> 168
        sx, sy = w / frame.shape[1], h / frame.shape[0]
        d = np.full((h, w), self.wall * self.unit, np.float32)
        x0, y0, x1, y1 = self.box
        d[round(y0 * sy): round(y1 * sy), round(x0 * sx): round(x1 * sx)] = self.lifter * self.unit * self.wobble[self.i % len(self.wobble)]
        self.i += 1
        return d, np.full((h, w), 2.0, np.float32)


@pytest.fixture
def standee(squat_clip, tmp_path, monkeypatch):
    """Builds the scene of a lifter who stands still, 1.75 m tall and 3 m away, for a camera with a known focal length."""
    pytest.importorskip("rerun")
    path, centres = squat_clip
    n, focal = len(centres), 380.0
    tall = focal * 1.75 / 3.0  # pixels
    bar = BarTrack(centres.copy(), np.full(n, 40.0), np.ones(n), np.ones(n))
    pose = synth.pose_for_rack(bar, body_scale=0.8)
    x = 180.0
    for name, up in {"head": 1.0, "nose": 0.93, "neck": 0.85, "l_shoulder": 0.82, "r_shoulder": 0.82, "pelvis": 0.55, "l_hip": 0.53,
                     "r_hip": 0.53, "l_knee": 0.28, "r_knee": 0.28, "l_ankle": 0.04, "r_ankle": 0.04}.items():
        side = {"l": -12, "r": 12}.get(name[0], 0) if "_" in name else 0
        pose.xy_px[:, KP[name]] = x + side, 390 - up * tall
        pose.conf[:, KP[name]] = 0.9
    monkeypatch.setattr(scene3d, "DepthEstimator", Standee)
    monkeypatch.setattr(Standee, "box", (x - 40, 390 - tall, x + 40, 390))

    def build(height=1.75, camera=None, **wavers):
        for name, value in wavers.items():
            monkeypatch.setattr(Standee, name, value)
        res = analyse(bar, 30.0, pose, height_m=height)
        debug: dict = {}
        scene3d.log_scene(path, tmp_path / "scene.rrd", res, bar, pose, every=6, debug=debug, camera=camera or Camera(360, 400, focal=focal))
        return debug

    return build


def lifters(debug) -> list[np.ndarray]:
    """The lifter's points per frame. They never move, so the wall about them is never seen without them and comes along."""
    return [pts[pts[:, 2] < 4.0] for pts, _ in debug["lifter"]]


def test_the_cloud_has_true_proportions_up_across_and_away(standee):
    """The depth model has units of its own and a map of other proportions; the cloud has to come out in metres all three ways."""
    debug = standee()
    assert debug["metric"] == pytest.approx(1 / Standee.unit, rel=0.01)
    wall = debug["bg"]
    assert np.allclose(wall[:, 2], 5.0, rtol=0.01)
    assert np.ptp(wall[:, 0]) == pytest.approx(360 / 380 * 5.0, rel=0.02) and np.ptp(wall[:, 1]) == pytest.approx(400 / 380 * 5.0, rel=0.02)
    for pts in lifters(debug):
        assert np.allclose(pts[:, 2], 3.0, rtol=0.01)
        assert np.ptp(pts[:, 1]) == pytest.approx(1.75, rel=0.03) and np.ptp(pts[:, 0]) == pytest.approx(80 / 380 * 3.0, rel=0.08)  # its edge pixels are left out


def test_a_wrong_focal_length_only_stretches_the_cloud_away_from_the_camera(standee):
    """What an unknown phone costs: heights and widths at the lifter stay right, distances go with the focal length."""
    pts = lifters(standee(camera=Camera(360, 400, focal=0.9 * 380.0)))[0]
    assert np.ptp(pts[:, 1]) == pytest.approx(1.75, rel=0.03)
    assert np.allclose(pts[:, 2], 0.9 * 3.0, rtol=0.01)


def test_the_scale_comes_from_the_lifter_and_not_from_a_plate_that_says_otherwise(standee):
    """The bar is put at the lifter's distance too, and moves as far as it does in the picture at that distance."""
    debug = standee()
    assert debug["away"] == pytest.approx(3.0, rel=0.01)  # the plate, 40 px, would say 380 * 0.225 / 40 = 2.1 m
    assert np.allclose(debug["path3d"][:, 2], debug["away"])
    assert np.ptp(debug["path3d"][:, 1]) == pytest.approx(0.55 / (0.225 / 40) * 3.0 / 380, rel=0.05)
    assert debug["standing"].all()


def test_the_lifter_does_not_grow_and_shrink_as_the_depth_wavers(standee):
    waver = (1.0, 1.08, 0.93, 1.0, 1.05, 0.95, 1.0)
    debug = standee(wobble=waver)
    tall = [np.ptp(pts[:, 1]) for pts in lifters(debug)]
    assert np.ptp([1.75 * w for w in waver]) > 0.2 and np.ptp(tall) < 0.12
    assert np.median(tall) == pytest.approx(1.75, rel=0.04)


def test_someone_in_front_of_the_lifter_is_left_where_they_are(standee):
    """For a frame the trunk's depth is that of a person walking past: not to be pushed back to the lifter's distance."""
    debug = standee(wobble=(1.0,) * 6 + (0.4,) + (1.0,) * 30)
    z = [np.median(pts[:, 2]) for pts in lifters(debug)]
    assert z[6] == pytest.approx(0.4 * 3.0, rel=0.02) and z[5] == pytest.approx(3.0, rel=0.02)


def test_lifter_depth_needs_the_trunk_or_a_plate(snatch_bar, snatch_pose):
    depths, s = [np.full((500, 400), 2.0, np.float32)], np.array([0.5, 0.5])
    assert scene3d._lifter_depth(depths, [0], s, snatch_pose, snatch_bar) == pytest.approx([2.0])
    assert scene3d._lifter_depth(depths, [0], s, None, snatch_bar) == pytest.approx([2.0])
    unseen = type(snatch_pose)(snatch_pose.xy_px, np.zeros_like(snatch_pose.conf))
    assert np.isnan(scene3d._lifter_depth(depths, [0], s, unseen, snatch_bar)).all()
    assert np.isnan(scene3d._depth_at(depths[0], np.array([-3.0, 10.0]), 2)) and np.isnan(scene3d._depth_at(depths[0], np.array([np.nan, 1.0]), 2))


# ---------------------------------------------------------------- the viewer's panels


def test_coaching_now_follows_the_reps(scene):
    _, _, _, res, _ = scene
    notes = scene3d.coaching_now(res)
    rep = res.analysis.reps[0]
    assert [f for f, _ in notes] == [0, rep.start]
    assert "1 rep found" in notes[0][1] and notes[1][1].startswith("# Rep 1 of 1")
    assert "| metric |" not in notes[1][1] and "**good**" in notes[1][1]  # findings only; the numbers are in the report
    res.analysis.reps.clear()
    assert len(scene3d.coaching_now(res)) == 1 and "No complete rep" in scene3d.coaching_now(res)[0][1]


def test_layout_puts_clip_cloud_and_body_side_by_side_with_the_coaching():
    rrb = pytest.importorskip("rerun.blueprint")
    assert scene3d.layout(rrb, body=True, coaching=True) is not None
    assert scene3d.layout(rrb, body=False, coaching=False) is not None
    names = {b for bone in scene3d.BODY_BONES for b in bone}
    assert names <= set(scene3d.BODY_NAMES) and "head" not in names  # the head hangs off the shoulders' midpoint


def test_log_scene_with_a_body_model_and_tracking_drawn_on_the_clip(squat_clip, tmp_path, monkeypatch):
    pytest.importorskip("rerun")
    from oly_coach.body3d import NAMES, Body3D

    path, centres = squat_clip
    n = len(centres)
    bar = BarTrack(centres.copy(), np.full(n, 40.0), np.ones(n), np.ones(n),
                   ends_px=np.stack([centres - np.array([60, 0]), centres + np.array([60, 0])], axis=1))
    bar.conf[10:20] = 0.45  # placed on the shaft
    bar.ends_px[30:40] = np.nan
    bar.xy_px[50:55] = np.nan
    pose = synth.pose_for_rack(BarTrack(centres.copy(), bar.radius_px, np.ones(n)), body_scale=0.8)
    res = analyse(BarTrack(centres.copy(), bar.radius_px, np.ones(n), np.ones(n)), 30.0, pose)
    joints = np.random.default_rng(0).normal(0, 0.3, (40, len(NAMES), 3)) + np.array([0, 0, 3])
    joints[5, 3] = np.nan  # one joint the model did not give
    body = Body3D(np.arange(20, 60), joints, np.array([0.0, -1.0, 0.0]))
    monkeypatch.setattr(scene3d, "DepthEstimator", FlatWall)
    plain = scene3d.log_scene(path, tmp_path / "plain.rrd", res, bar, pose, every=6)
    full = scene3d.log_scene(path, tmp_path / "full.rrd", res, bar, pose, every=6, body3d=body, title="clip.mp4")
    assert full.stat().st_size > plain.stat().st_size  # the body model is in it
