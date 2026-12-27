"""Depth helpers and the 3D recording, with the depth model replaced by a flat wall."""

import numpy as np
import pytest

from oly_coach import depth as depth_module
from oly_coach import video
from oly_coach.analysis import analyse
from oly_coach.depth import backproject, edge_mask
from oly_coach.types import BarTrack
from oly_coach.viz import scene3d

from . import synth

FOCAL = 300.0  # of the fake depth model, in depth-map pixels


def intrinsics(w: int, h: int, f: float = FOCAL) -> np.ndarray:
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
                intrinsics(w, h)[None, None]]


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
    d, conf, K = est(np.zeros((400, 360, 3), np.uint8))
    assert made == {"path": str(tmp_path / "small.onnx"), "providers": ["CPUExecutionProvider", "CPUExecutionProvider"]}
    # long side 518, both sides multiples of the 14 px patch
    assert session.shapes == [(1, 1, 3, 518, 462)]
    assert d.shape == conf.shape == (518, 462) and K.shape == (3, 3)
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
        return np.ones((h, w), np.float32), np.full((h, w), 2.0, np.float32), intrinsics(w, h)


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
    """Z = f * (true radius) / (pixel radius): a 40 px plate, seen at half resolution, with f = 300."""
    _, debug, _, _, _ = scene
    z = FOCAL * 0.225 / 20.0
    assert debug["n_ratios"] == len(debug["idx"])
    assert debug["metric"] == pytest.approx(z, rel=0.01)  # the wall was 1.0 unit away
    assert debug["K"][0, 0] == FOCAL and tuple(debug["K"][:2, 2]) == (90.0, 100.0)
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
