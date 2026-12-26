import numpy as np
import pytest

from oly_coach.kinematics import PLATE_DIAMETER_M, bar_kinematics, facing_direction, joint_angles, metres_per_pixel
from oly_coach.types import KP, BarTrack, PoseTrack

from . import synth

FPS = synth.FPS


def track(xy, r=50.0, conf=1.0, aspect=None) -> BarTrack:
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    return BarTrack(xy, np.broadcast_to(r, (n,)).astype(float).copy(), np.broadcast_to(conf, (n,)).astype(float).copy(),
                    None if aspect is None else np.broadcast_to(aspect, (n,)).astype(float).copy())


def line(n=120, vx_px=0.0, vy_px=0.0, **kw) -> BarTrack:
    """A bar moving at a constant number of pixels per frame."""
    i = np.arange(n)
    return track(np.stack([400 + vx_px * i, 500 + vy_px * i], axis=1), **kw)


# ------------------------------------------------------------------ scale


def test_scale_from_plate():
    bar, _ = synth.snatch()
    assert metres_per_pixel(bar) == pytest.approx(synth.SCALE)
    assert bar_kinematics(bar, FPS).m_per_px == pytest.approx(synth.SCALE)


def test_metres_per_pixel_uses_the_median_of_confident_frames():
    r = np.array([50.0, 50.0, 50.0, 200.0, np.nan, 10.0])
    conf = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.1])  # the 10 px reading is not trusted
    bar = track(np.zeros((6, 2)), r=r, conf=conf)
    assert metres_per_pixel(bar) == pytest.approx(PLATE_DIAMETER_M / 100.0)


def test_metres_per_pixel_custom_plate_diameter():
    assert metres_per_pixel(line(10, r=40.0), plate_diameter_m=0.40) == pytest.approx(0.005)


@pytest.mark.parametrize("r, conf", [(np.nan, 1.0), (50.0, 0.0)])
def test_metres_per_pixel_raises_without_a_usable_radius(r, conf):
    with pytest.raises(ValueError, match="plate radius"):
        metres_per_pixel(line(10, r=r, conf=conf))


# ----------------------------------------------------------- view aspect


def test_view_aspect_defaults_to_side_on():
    assert line(10).view_aspect() == 1.0
    assert line(10, aspect=np.nan).view_aspect() == 1.0
    assert line(10, aspect=0.6, conf=0.4).view_aspect() == 1.0  # nothing confident enough to judge


def test_view_aspect_is_the_median_of_confident_frames_and_is_clipped():
    aspect = np.array([0.7, 0.7, 0.72, 0.2, np.nan])
    conf = np.array([1.0, 1.0, 1.0, 0.2, 1.0])
    assert track(np.zeros((5, 2)), conf=conf, aspect=aspect).view_aspect() == pytest.approx(0.7)
    assert line(10, aspect=0.1).view_aspect() == pytest.approx(0.3)
    assert line(10, aspect=1.4).view_aspect() == pytest.approx(1.0)


@pytest.mark.parametrize("aspect", [1.0, 0.8, 0.5])
def test_foreshortening_correction_scales_horizontal_travel_only(aspect):
    side_on = line(120, vx_px=1.0, vy_px=-2.0)
    oblique = synth.with_aspect(side_on, aspect)
    a, b = bar_kinematics(side_on, FPS), bar_kinematics(oblique, FPS)
    assert b.view_aspect == pytest.approx(aspect)
    assert np.allclose(b.x, a.x / aspect, atol=1e-9)
    assert np.allclose(b.vx, a.vx / aspect, atol=1e-6)
    assert np.allclose(b.y, a.y) and np.allclose(b.vy, a.vy)


# ---------------------------------------------------------- bar kinematics


def test_constant_velocity():
    # 2 px/frame up and 1 px/frame right at 60 fps and 4.5 mm/px
    k = bar_kinematics(line(120, vx_px=1.0, vy_px=-2.0), FPS)
    assert np.allclose(k.t, np.arange(120) / FPS)
    assert np.allclose(k.vy, 2 * FPS * synth.SCALE, atol=1e-6)
    assert np.allclose(k.vx, 1 * FPS * synth.SCALE, atol=1e-6)
    assert np.allclose(k.ay, 0.0, atol=1e-4)
    assert k.x[0] == pytest.approx(0, abs=1e-8) and k.y[0] == pytest.approx(0, abs=1e-8)
    assert k.y[-1] == pytest.approx(119 * 2 * synth.SCALE)
    assert np.allclose(k.speed, np.hypot(k.vx, k.vy))
    assert k.valid.all() and k.facing == 1


def test_constant_acceleration():
    t = np.arange(0, 1.5, 1 / FPS)
    y_m = 0.5 * 2.0 * t**2  # 2 m/s^2 upward
    k = bar_kinematics(synth.to_track(np.zeros_like(t), y_m), FPS)
    inner = slice(12, -12)  # a low-pass filter cannot follow a curve right up to the ends of the record
    assert np.allclose(k.y[inner], y_m[inner], atol=2e-3)
    assert np.allclose(k.vy[inner], 2.0 * t[inner], atol=0.01)
    assert np.allclose(k.ay[inner], 2.0, atol=0.05)


def test_sinusoidal_motion_velocity():
    t = np.arange(0, 4, 1 / FPS)
    y_m = 0.3 * np.sin(2 * np.pi * 0.5 * t)
    k = bar_kinematics(synth.to_track(np.zeros_like(t), y_m), FPS)
    inner = slice(15, -15)
    assert np.allclose(k.vy[inner], 0.3 * np.pi * np.cos(np.pi * t)[inner], atol=0.01)
    assert np.max(np.abs(k.vy[inner])) == pytest.approx(0.3 * np.pi, rel=0.02)


def test_facing_left_gives_same_metrics():
    bar, truth = synth.snatch()
    mirrored = synth.to_track(*synth.metric(bar), facing=-1)
    assert mirrored.xy_px[:, 0].max() > mirrored.xy_px[0, 0]  # in the image the bar now moves right
    k = bar_kinematics(mirrored, FPS, facing=-1)
    assert k.x.min() == pytest.approx(truth["catch_x"], abs=0.015)
    assert np.allclose(k.x, bar_kinematics(bar, FPS).x, atol=1e-9)


def test_explicit_scale_overrides_the_plate():
    k = bar_kinematics(line(60, vy_px=-1.0), FPS, m_per_px=0.01)
    assert k.m_per_px == 0.01
    assert np.allclose(k.vy, FPS * 0.01, atol=1e-6)


def test_low_confidence_frames_are_interpolated_and_flagged():
    bar = line(120, vy_px=-2.0)
    bar.conf[40:50] = 0.1
    bar.xy_px[40:50] = 9999.0  # garbage where the tracker was not confident
    k = bar_kinematics(bar, FPS)
    assert not k.valid[40:50].any() and k.valid[:40].all() and k.valid[50:].all()
    assert np.allclose(k.y, np.arange(120) * 2 * synth.SCALE, atol=1e-6)


def test_nan_frames_are_interpolated_and_long_gaps_are_bridged():
    bar = line(240, vy_px=-1.0)
    bar.xy_px[60:140] = np.nan  # 1.3 s, longer than max_gap_s
    k = bar_kinematics(bar, FPS)
    assert np.isfinite(k.y).all() and np.isfinite(k.vy).all()
    assert not k.valid[60:140].any()
    assert np.allclose(k.y, np.arange(240) * synth.SCALE, atol=1e-6)


def test_origin_is_the_first_valid_frame():
    bar = line(60, vy_px=-2.0)
    bar.conf[:10] = 0.0
    k = bar_kinematics(bar, FPS)
    assert int(np.argmax(k.valid)) == 10
    # held at the first valid position (the smoothing window rounds the corner by a few mm)
    assert np.allclose(k.y[:11], 0.0, atol=0.01) and np.allclose(k.y[:3], 0.0, atol=1e-3)
    assert k.y[-1] == pytest.approx(49 * 2 * synth.SCALE, abs=1e-6)


def test_single_frame_glitch_is_removed():
    bar = line(120, vy_px=-2.0)
    bar.xy_px[60] += (300.0, -300.0)
    k = bar_kinematics(bar, FPS)
    assert np.allclose(k.y, np.arange(120) * 2 * synth.SCALE, atol=0.01)
    assert np.abs(k.x).max() < 0.01


def test_untracked_bar_raises():
    with pytest.raises(ValueError, match="not tracked"):
        bar_kinematics(track(np.full((20, 2), np.nan)), FPS)
    with pytest.raises(ValueError):
        bar_kinematics(line(20, conf=0.0), FPS)


# ------------------------------------------------------- facing direction


def standing(n=30, **kw) -> PoseTrack:
    wrist = np.tile([400.0, 700.0], (n, 1))
    return synth.make_pose(wrist, (380.0, 930.0), **kw)


@pytest.mark.parametrize("facing", [1, -1])
def test_facing_direction(facing):
    assert facing_direction(standing(facing=facing)) == facing


@pytest.mark.parametrize("facing", [1, -1])
def test_facing_direction_from_nose_alone_when_feet_are_hidden(facing):
    pose = standing(facing=facing)
    for name in ("l_big_toe", "r_big_toe", "l_heel", "r_heel"):
        pose.conf[:, KP[name]] = 0.0
    assert facing_direction(pose) == facing


@pytest.mark.parametrize("facing", [1, -1])
def test_facing_direction_feet_outvote_the_nose(facing):
    pose = standing(facing=facing)
    hips = pose.xy_px[:, KP["l_hip"], 0]
    pose.xy_px[:, KP["nose"], 0] = hips - facing * 30  # looking back over the shoulder
    assert facing_direction(pose) == facing


def test_facing_direction_defaults_to_right_when_nothing_is_visible():
    pose = standing(facing=-1)
    pose.conf[:] = 0.0
    assert facing_direction(pose) == 1


def test_facing_direction_with_one_hip_hidden():
    pose = standing(facing=-1)
    for name in ("l_big_toe", "r_big_toe", "l_heel", "r_heel", "r_hip"):
        pose.conf[:, KP[name]] = 0.0
    assert facing_direction(pose) == -1


# ----------------------------------------------------------- joint angles


@pytest.mark.parametrize("facing", [1, -1])
def test_joint_angles_standing(facing):
    ang = joint_angles(standing(facing=facing, torso_lean=10.0), FPS, facing)
    assert ang.side == "l"
    assert np.allclose(ang.knee, 180.0, atol=0.5)
    assert np.allclose(ang.hip, 170.0, atol=0.5)
    assert np.allclose(ang.torso_lean, 10.0, atol=0.1)
    assert np.allclose(ang.shin_lean, 0.0, atol=0.1)
    assert np.allclose(ang.elbow, 180.0, atol=0.5)
    # knee-ankle-toe: toe is 18 cm ahead of and 6 cm below the ankle
    assert np.allclose(ang.ankle, 90.0 + np.degrees(np.arctan2(0.06, 0.18)), atol=0.5)


def test_joint_angles_with_the_wrong_facing_flip_the_leans():
    ang = joint_angles(standing(facing=-1, torso_lean=10.0), FPS, facing=1)
    assert np.allclose(ang.torso_lean, -10.0, atol=0.1)


@pytest.mark.parametrize("elbow", [60.0, 90.0, 120.0, 150.0])
def test_joint_angles_elbow(elbow):
    ang = joint_angles(standing(elbow_deg=elbow), FPS)
    assert np.allclose(ang.elbow, elbow, atol=0.1)


@pytest.mark.parametrize("lean", [0.0, 25.0, 45.0, 80.0])
def test_joint_angles_torso_lean(lean):
    ang = joint_angles(standing(torso_lean=lean), FPS)
    assert np.allclose(ang.torso_lean, lean, atol=0.1)
    assert np.allclose(ang.hip, 180.0 - lean, atol=0.5)


def test_joint_angles_in_a_deep_squat():
    ang = joint_angles(standing(crouch=1.0, torso_lean=35.0), FPS)
    assert np.all(ang.knee < 45) and np.all(ang.shin_lean > 30)
    # thigh below horizontal: the hip angle closes well past 90 degrees
    assert np.all(ang.hip < 70)


def test_joint_angles_follow_a_changing_pose():
    n = 120
    crouch = np.concatenate([np.linspace(0, 1, n // 2), np.linspace(1, 0, n // 2)])
    pose = synth.make_pose(np.tile([400.0, 600.0], (n, 1)), (380.0, 930.0), crouch=crouch)
    ang = joint_angles(pose, FPS)
    assert int(np.argmin(ang.knee)) in range(n // 2 - 3, n // 2 + 3)
    assert ang.knee[0] > 170 and ang.knee[-1] > 170


def test_joint_angles_side_can_be_forced_and_bridges_short_dropouts():
    pose = standing(n=60)
    pose.conf[20:30, [KP["l_knee"], KP["r_knee"]]] = 0.0  # 10 frames, well under the half-second limit
    ang = joint_angles(pose, FPS)
    assert np.isfinite(ang.knee).all()
    assert joint_angles(pose, FPS, side="r").side == "r"


def test_joint_angles_long_dropout_stays_missing():
    pose = standing(n=120)
    pose.conf[30:90, [KP["l_knee"], KP["r_knee"]]] = 0.0
    ang = joint_angles(pose, FPS)
    assert np.isnan(ang.knee[40:80]).all() and np.isfinite(ang.elbow).all()


def test_pose_side_prefers_the_more_confident_side():
    pose = standing()
    assert pose.side() == "l"
    pose.conf[:, [KP[f"l_{n}"] for n in ("shoulder", "hip", "knee", "ankle")]] = 0.5
    assert pose.side() == "r"


def test_pose_point_masks_low_confidence():
    pose = standing(n=5)
    pose.conf[2, KP["l_wrist"]] = 0.1
    p = pose.point("l_wrist")
    assert np.isnan(p[2]).all() and np.isfinite(p[[0, 1, 3, 4]]).all()
    assert np.isfinite(pose.point("l_wrist", min_conf=0.05)).all()
    assert len(pose) == 5
