import numpy as np
import pytest

from oly_coach import body3d
from oly_coach.analysis import analyse
from oly_coach.kinematics import joint_angles
from oly_coach.types import KP, PoseTrack

from . import synth

FPS = 30.0
UP = np.array([0.0, -1.0, 0.0])  # camera frame: y points down


def body(joints: np.ndarray, frames=None) -> body3d.Body3D:
    return body3d.Body3D(np.arange(len(joints)) if frames is None else np.asarray(frames), joints, UP, "test model")


# ------------------------------------------------------------------------- angles


@pytest.mark.parametrize("yaw", [0, 35, 90, 140, -60, 180])
def test_angles_do_not_depend_on_where_the_camera_stands(yaw):
    a = body3d.angles(body(synth.figure3d(knee=110, trunk=30, shin=20, yaw=yaw)), 60, FPS)
    assert np.allclose(a["knee"], 110, atol=0.01)
    assert np.allclose(a["torso_lean"], 30, atol=0.01)
    assert np.allclose(a["shin_lean"], 20, atol=0.01)
    assert np.allclose(a["asymmetry"], 0, atol=0.01)


def test_standing_straight():
    a = body3d.angles(body(synth.figure3d()), 60, FPS)
    assert np.allclose(a["knee"], 180, atol=0.01) and np.allclose(a["hip"], 180, atol=0.01)
    assert np.allclose(a["torso_lean"], 0, atol=0.01) and np.allclose(a["shin_lean"], 0, atol=0.01)


def test_hip_angle_closes_as_the_trunk_leans_and_the_knees_bend():
    upright = body3d.angles(body(synth.figure3d(knee=120, trunk=0, shin=15)), 60, FPS)["hip"][30]
    leaning = body3d.angles(body(synth.figure3d(knee=120, trunk=40, shin=15)), 60, FPS)["hip"][30]
    assert leaning == pytest.approx(upright - 40, abs=0.01)


def test_backward_lean_is_negative():
    a = body3d.angles(body(synth.figure3d(knee=120, trunk=-10, yaw=70)), 60, FPS)  # knees bent: not a standing posture
    assert np.allclose(a["torso_lean"], -10, atol=0.01)


def test_asymmetry_reports_legs_that_disagree():
    j = synth.figure3d(knee=120, shin=15)
    j[:, body3d.NAMES.index("r_knee")] += (0.0, 0.0, 0.08)  # right knee pushed away from the lens
    a = body3d.angles(body(j), 60, FPS)
    assert np.nanmean(a["asymmetry"]) > 1.0


def test_frames_the_model_was_not_run_on_are_nan():
    j = synth.figure3d(knee=100, n=20)
    a = body3d.angles(body(j, frames=np.arange(40, 60)), 100, FPS)
    assert np.isnan(a["knee"][:40]).all() and np.isnan(a["knee"][60:]).all()
    assert np.allclose(a["knee"][40:60], 100, atol=0.01)


def test_a_short_gap_is_bridged_but_stays_marked_missing():
    j = synth.figure3d(knee=100, n=37)
    frames = np.r_[0:20, 23:40]
    a = body3d.angles(body(j, frames=frames), 40, FPS)
    assert np.isnan(a["knee"][20:23]).all() and np.isfinite(a["knee"][frames]).all()


def test_frames_outside_the_clip_are_ignored():
    a = body3d.angles(body(synth.figure3d(n=10), frames=np.arange(95, 105)), 100, FPS)
    assert np.isfinite(a["knee"][95:]).all() and len(a["knee"]) == 100


def test_merge_takes_legs_and_trunk_from_3d_and_keeps_the_elbow_and_side():
    bar = synth.to_track(*synth.metric(synth.squats(reps=1)), origin=(120.0, 150.0))
    pose = synth.pose_for_rack(bar)
    flat = joint_angles(pose, synth.FPS)
    n = len(flat.knee)
    solid = body(synth.figure3d(knee=95, trunk=25, shin=18, n=30), frames=np.arange(40, 70))
    merged = body3d.merge(flat, solid, synth.FPS)
    assert np.allclose(merged.knee[40:70], 95, atol=0.01) and np.allclose(merged.torso_lean[40:70], 25, atol=0.01)
    outside = np.r_[0:40, 70:n]
    assert np.array_equal(merged.knee[outside], flat.knee[outside], equal_nan=True)
    assert np.array_equal(merged.elbow, flat.elbow, equal_nan=True) and merged.side == flat.side


# ---------------------------------------------------------------- frames and boxes


def test_lift_frames_pads_each_lift_and_merges_overlaps():
    frames = body3d.lift_frames([(100, 130), (140, 160)], 300, FPS, pad_s=0.5)
    assert frames[0] == 85 and frames[-1] == 175 and len(frames) == 91  # one run: the pads meet
    assert body3d.lift_frames([(2, 10)], 12, FPS, pad_s=1.0).tolist() == list(range(12))  # clipped to the clip
    assert len(body3d.lift_frames([], 100, FPS)) == 0


def test_lifter_boxes_surround_the_confident_keypoints():
    bar = synth.to_track(*synth.metric(synth.squats(reps=1)), origin=(120.0, 150.0))
    pose = synth.pose_for_rack(bar)
    kept, boxes = body3d.lifter_boxes(pose, np.array([10, 20]), pad=0.1)
    assert kept.tolist() == [10, 20] and boxes.shape == (2, 4)
    pts = pose.xy_px[10][pose.conf[10] > 0.3]
    assert boxes[0, 0] < pts[:, 0].min() and boxes[0, 2] > pts[:, 0].max()
    assert boxes[0, 1] < pts[:, 1].min() and boxes[0, 3] > pts[:, 1].max()


def test_lifter_boxes_skip_frames_without_a_lifter():
    bar = synth.to_track(*synth.metric(synth.squats(reps=1)), origin=(120.0, 150.0))
    pose = synth.pose_for_rack(bar)
    conf = pose.conf.copy()
    conf[20] = 0.0
    kept, boxes = body3d.lifter_boxes(PoseTrack(pose.xy_px, conf), np.array([10, 20, 30]))
    assert kept.tolist() == [10, 30] and boxes.shape == (2, 4)
    kept, boxes = body3d.lifter_boxes(PoseTrack(pose.xy_px, np.zeros_like(conf)), np.array([10]))
    assert len(kept) == 0 and boxes.shape == (0, 4)


def test_covers():
    saved = body(synth.figure3d(n=50), frames=np.arange(100, 150))
    assert body3d.covers(saved, np.arange(100, 150)) and body3d.covers(saved, np.arange(98, 150))
    assert not body3d.covers(saved, np.arange(60, 150)) and not body3d.covers(saved, np.array([], dtype=int))


# ------------------------------------------------------------------ files and worker


def save(path, joints, frames, names=body3d.NAMES):
    np.savez(path, frames=frames, joints=joints.astype(np.float32), names=np.array(names), up=UP, model="m", focal_px=1920.0)
    return path


def test_load_round_trip_and_validation(tmp_path):
    j = synth.figure3d(n=5)
    got = body3d.load(save(tmp_path / "b.npz", j, np.arange(5)))
    assert got.frames.tolist() == [0, 1, 2, 3, 4] and got.model == "m" and np.allclose(got.joints, j, atol=1e-5)
    assert np.allclose(got.point("head"), j[:, -1], atol=1e-5)
    with pytest.raises(body3d.Body3DError, match="expected"):
        body3d.load(save(tmp_path / "wrong.npz", j, np.arange(5), names=body3d.NAMES[::-1]))
    with pytest.raises(body3d.Body3DError, match="shape"):
        body3d.load(save(tmp_path / "short.npz", j[:3], np.arange(5)))


@pytest.fixture
def squat():
    bar = synth.to_track(*synth.metric(synth.squats(reps=1)), origin=(120.0, 150.0))
    return bar, synth.pose_for_rack(bar)


def test_run_calls_the_worker_and_returns_its_joints(body3d_worker, squat, tmp_path):
    body3d_worker()
    said = []
    got = body3d.run("clip.mp4", squat[1], np.arange(30, 60), tmp_path / "body3d.npz", "directml", said.append)
    assert got.frames.tolist() == list(range(30, 60)) and got.model == "fake gpu"  # device names are translated
    assert said == ["body3d: 30/30", "body3d: done 0.1s on test"]
    assert (tmp_path / "body3d.npz").exists() and not (tmp_path / "body3d.boxes.npz").exists()


def test_run_tells_the_worker_the_focal_length(body3d_worker, squat, tmp_path):
    body3d_worker()
    out = tmp_path / "body3d.npz"
    for given, used in ((1651.2, 1651.2), (0.0, 1920.0)):  # 0: the worker's own
        body3d.run("clip.mp4", squat[1], np.arange(30, 60), out, say=lambda _: None, focal=given)
        with np.load(out) as z:
            assert float(z["focal_px"]) == used


def test_run_without_an_environment_says_how_to_get_one(squat, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(body3d.PYTHON_ENV, raising=False)
    monkeypatch.setattr(body3d, "_repo", lambda: tmp_path)
    assert body3d.find_python() is None and body3d.find_worker() is None
    with pytest.raises(body3d.Body3DError, match=r"not installed \(see tools/body3d/README.md\)"):
        body3d.run("clip.mp4", squat[1], np.arange(30, 60), tmp_path / "body3d.npz")
    monkeypatch.setenv(body3d.PYTHON_ENV, str(tmp_path / "nowhere" / "python"))
    assert body3d.find_python() is None


@pytest.mark.parametrize("mode, message", [
    ("print('weights missing: run install.py', file=sys.stderr); sys.exit(3)", "incomplete: weights missing: run install.py"),
    ("print('out of memory', file=sys.stderr); sys.exit(1)", r"failed \(1\): out of memory"),
    ("sys.exit(0)", r"failed \(0\): no message"),
])
def test_worker_failures_become_one_clear_error(body3d_worker, squat, tmp_path, mode, message):
    body3d_worker(mode)
    with pytest.raises(body3d.Body3DError, match=message):
        body3d.run("clip.mp4", squat[1], np.arange(30, 60), tmp_path / "body3d.npz", say=lambda _: None)


def test_run_needs_a_lifter_to_box(body3d_worker, squat, tmp_path):
    body3d_worker()
    unseen = PoseTrack(squat[1].xy_px, np.zeros_like(squat[1].conf))
    with pytest.raises(body3d.Body3DError, match="not seen well enough"):
        body3d.run("clip.mp4", unseen, np.arange(30, 60), tmp_path / "body3d.npz")


# ---------------------------------------------------------------------- analysis


def test_analysis_uses_3d_angles_at_the_bottom_of_a_squat_and_says_so(squat):
    bar, pose = squat
    flat = analyse(bar, synth.FPS, pose, lift="back_squat")
    rep = flat.analysis.reps[0]
    n = len(pose.conf)
    solid = body(synth.figure3d(knee=77, trunk=33, shin=21, yaw=50, n=n))
    res = analyse(bar, synth.FPS, pose, lift="back_squat", body3d=solid)
    m = res.analysis.reps[0].metrics
    assert m["knee_angle_bottom_deg"] == pytest.approx(77, abs=0.1)
    assert m["torso_lean_bottom_deg"] == pytest.approx(33, abs=0.1) and m["shin_lean_bottom_deg"] == pytest.approx(21, abs=0.1)
    assert m["knee_angle_bottom_deg"] != pytest.approx(rep.metrics["knee_angle_bottom_deg"], abs=1.0)
    note = [x for x in res.analysis.notes if "3D body model (test model)" in x]
    assert note and "Left and right legs differ by 0°" in note[0]
    assert not any("3D body model" in x for x in flat.analysis.notes)
    assert (res.analysis.reps[0].start, res.analysis.reps[0].end) == (rep.start, rep.end)  # the reps themselves do not move


def test_analysis_without_pose_ignores_the_3d_joints(squat):
    res = analyse(squat[0], synth.FPS, lift="back_squat", body3d=body(synth.figure3d(n=len(squat[0]))))
    assert not any("3D body model" in x for x in res.analysis.notes)


def test_keypoint_names_used_for_boxes_exist():
    assert {"l_ankle", "r_ankle", "head"} <= KP.keys()


def standing_then(knee: float, trunk: float, shin: float, yaw: float = 40.0, tilt: float = 0.0) -> body3d.Body3D:
    """30 frames standing straight, then 30 in the given position; `tilt` leans every trunk and shin as a biased model would."""
    j = np.concatenate([synth.figure3d(trunk=tilt, shin=tilt, yaw=yaw, n=30),
                        synth.figure3d(knee=knee, trunk=trunk + tilt, shin=shin + tilt, yaw=yaw, n=30)])
    return body(j)


def test_leans_are_measured_from_the_standing_posture():
    a = body3d.angles(standing_then(90, 30, 25, tilt=-9.0), 60, FPS)
    assert a["neutral_torso"][0] == pytest.approx(-9, abs=0.2) and a["neutral_shin"][0] == pytest.approx(-9, abs=0.2)
    assert np.allclose(a["torso_lean"][:20], 0, atol=0.2) and np.allclose(a["shin_lean"][:20], 0, atol=0.2)
    assert a["torso_lean"][50] == pytest.approx(30, abs=0.3) and a["shin_lean"][50] == pytest.approx(25, abs=0.3)


def test_without_enough_standing_frames_leans_are_left_as_the_model_gives_them():
    a = body3d.angles(body(synth.figure3d(knee=90, trunk=30, shin=25, n=60)), 60, FPS)  # never stands
    assert a["neutral_torso"][0] == 0 and np.allclose(a["torso_lean"], 30, atol=0.01)
