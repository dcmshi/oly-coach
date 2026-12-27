import cv2
import numpy as np
import pytest

from oly_coach.trackers import barbell as B
from oly_coach.trackers.barbell import (
    Background,
    Prior,
    drop_inconsistent,
    ellipse_support,
    fuse_with_hands,
    link,
    priors_from_pose,
    propose,
    propose_learned,
    stature_px,
    track_bar,
)
from oly_coach.types import KP, SHAFT_CONF, BarTrack, PoseTrack

from . import synth

H, W = 540, 720
PRIOR = Prior(0.04 * H, 0.22 * H)
STATIC = (560.0, 300.0)  # where the plate parked on a rack sits


def background_of(frames) -> Background:
    """What background_model builds, from frames in memory instead of a video file."""
    grays = [B._work_gray(f)[0] for f in frames]
    blur = cv2.GaussianBlur(np.median(np.stack(grays), axis=0).astype(np.uint8), (0, 0), 1.5)
    return Background(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3), blur)


def cand(x, y, r=40.0, support=1.0, aspect=1.0, static=0.0) -> np.ndarray:
    return np.array([[x, y, r, support, aspect, static]], dtype=float)


def nearest(cands: np.ndarray, xy) -> np.ndarray:
    return cands[np.argmin(np.linalg.norm(cands[:, :2] - xy, axis=1))]


@pytest.fixture(scope="module")
def cluttered():
    """Frames with a moving plate and an identical one parked on a rack, plus the background model."""
    frames, truth = synth.plate_frames(n=40, static_plate=STATIC)
    return frames, truth, background_of(frames)


# ----------------------------------------------------------------- propose


def test_propose_finds_a_circular_plate():
    frames, truth = synth.plate_frames(n=12)
    for i in (0, 5, 11):
        c = propose(frames[i], PRIOR)
        assert c.shape[1] == 6 and 1 <= len(c) <= B.MAX_CANDIDATES
        best = nearest(c, truth[i])
        assert np.linalg.norm(best[:2] - truth[i]) < 2.0
        assert best[2] == pytest.approx(40, abs=2)  # semi-major axis
        assert best[3] > 0.8  # edge support
        assert best[4] == pytest.approx(1.0, abs=0.05)  # aspect
        assert best[5] == 0.0  # no background model, so nothing is static


@pytest.mark.parametrize("aspect", [0.8, 0.6, 0.45])
def test_propose_fits_an_ellipse_when_the_plate_is_seen_off_axis(aspect):
    frames, truth = synth.plate_frames(n=6, aspect=aspect)
    best = nearest(propose(frames[5], PRIOR), truth[5])
    assert np.linalg.norm(best[:2] - truth[5]) < 2.0
    assert best[2] == pytest.approx(40, abs=2)  # the major axis is still the true radius
    assert best[4] == pytest.approx(aspect, abs=0.05)


@pytest.mark.parametrize("radius", [25, 40, 70])
def test_propose_reports_the_plate_size(radius):
    frames, truth = synth.plate_frames(n=3, radius=radius)
    best = nearest(propose(frames[2], PRIOR), truth[2])
    assert best[2] == pytest.approx(radius, abs=0.06 * radius + 1)


def test_propose_respects_the_radius_range():
    frames, _ = synth.plate_frames(n=3)
    assert len(propose(frames[2], Prior(60.0, 100.0))) == 0
    assert len(propose(frames[2], Prior(14.0, 22.0))) == 0
    hub = propose(frames[2], Prior(8.0, 14.0))  # the pale hub is a 10 px disc
    assert len(hub) == 1 and hub[0, 2] == pytest.approx(10, abs=1.5)


def test_propose_on_an_empty_scene():
    c = propose(synth.background((H, W)), PRIOR)
    assert c.shape == (0, 6)
    assert propose(np.full((H, W, 3), 128, np.uint8), PRIOR).shape == (0, 6)


def test_propose_works_in_full_resolution_pixels_on_large_frames():
    """Detection runs on a 960 px working copy; the answer comes back at the frame's own scale."""
    frames, truth = synth.plate_frames(n=3)
    big = cv2.resize(frames[2], (3 * W, 3 * H), interpolation=cv2.INTER_LINEAR)
    best = nearest(propose(big, Prior(0.04 * 3 * H, 0.22 * 3 * H)), 3 * truth[2])
    assert np.linalg.norm(best[:2] - 3 * truth[2]) < 6.0
    assert best[2] == pytest.approx(120, abs=6)


def test_propose_sees_both_plates_without_a_background(cluttered):
    frames, truth, _ = cluttered
    c = propose(frames[20], PRIOR)
    assert np.linalg.norm(nearest(c, truth[20])[:2] - truth[20]) < 2.0
    assert np.linalg.norm(nearest(c, STATIC)[:2] - STATIC) < 2.0


def test_propose_with_background_keeps_only_the_moving_plate(cluttered):
    frames, truth, bg = cluttered
    for i in (5, 20, 35):
        c = propose(frames[i], PRIOR, bg)
        assert len(c) >= 1
        assert np.all(np.linalg.norm(c[:, :2] - STATIC, axis=1) > 60), "the parked plate is not proposed"
        best = nearest(c, truth[i])
        assert np.linalg.norm(best[:2] - truth[i]) < 2.0 and best[5] == 0.0


def test_propose_flags_a_plate_that_is_part_of_the_background(cluttered):
    """With nothing moving the detector falls back to all edges and marks what the empty scene also has."""
    _, _, bg = cluttered
    empty_scene = synth.background((H, W))
    synth.draw_plate(empty_scene, STATIC, 40)
    c = propose(empty_scene, PRIOR, bg)
    best = nearest(c, STATIC)
    assert np.linalg.norm(best[:2] - STATIC) < 2.0
    assert best[5] == 1.0


def test_propose_searches_only_around_the_hands(cluttered):
    frames, truth, _ = cluttered
    near_moving = Prior(PRIOR.r_min, PRIOR.r_max, hands=np.array([truth[20] + np.array([50.0, 0.0])]), r_expected=40.0)
    c = propose(frames[20], near_moving)
    assert len(c) == 1 and np.linalg.norm(c[0, :2] - truth[20]) < 2.0  # full-frame coordinates, not the window's
    near_static = Prior(PRIOR.r_min, PRIOR.r_max, hands=np.array([[STATIC[0] + 60, STATIC[1] - 100]]), r_expected=30.0)
    c = propose(frames[20], near_static)
    assert len(c) == 1 and np.linalg.norm(c[0, :2] - STATIC) < 2.0


def test_propose_with_hands_in_a_corner_finds_nothing():
    frames, _ = synth.plate_frames(n=3)
    far = Prior(PRIOR.r_min, PRIOR.r_max, hands=np.array([[700.0, 20.0]]), r_expected=10.0)
    assert propose(frames[2], far).shape == (0, 6)


def test_ellipse_support():
    img = np.full((200, 200), 200, np.uint8)
    cv2.circle(img, (100, 100), 50, 20, -1, cv2.LINE_AA)
    blur = cv2.GaussianBlur(img, (0, 0), 1.5)
    gx, gy = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    assert ellipse_support(gx, gy, 100, 100, 50, 50) == 1.0
    assert ellipse_support(gx, gy, 100, 100, 30, 30) == 0.0  # inside the disc: no edge
    assert ellipse_support(gx, gy, 100, 100, 50, 25) < 0.5  # wrong shape: touches the rim only at the ends
    assert ellipse_support(gx, gy, 400, 400, 50, 50) == 0.0  # outside the image
    part = ellipse_support(gx[:, :110], gy[:, :110], 100, 100, 50, 50)  # the right-hand 40 % is off-frame
    assert 0.5 <= part <= 0.65
    assert ellipse_support(gx[:, :90], gy[:, :90], 100, 100, 50, 50) == 0.0  # under half in frame: no score


# -------------------------------------------------------- propose_learned


def fake_detector(rows):
    """A detector that returns the same (cx, cy, w, h, score) rows whatever the frame."""
    return lambda frame: np.array(rows, dtype=np.float32).reshape(-1, 5)


FRAME = np.zeros((H, W, 3), np.uint8)


def test_propose_learned_converts_boxes_to_candidates():
    c = propose_learned(FRAME, PRIOR, fake_detector([(300, 200, 48, 80, 0.9)]))
    assert c.shape == (1, 6)
    x, y, a, support, aspect, static = c[0]
    assert (x, y) == (300, 200)
    assert a == 40  # half the box's long side
    assert support == pytest.approx(0.95)  # 0.5 + 0.5 * score
    assert aspect == pytest.approx(0.6)
    assert static == 0.0


def test_propose_learned_uses_the_long_side_whichever_way_the_box_lies():
    c = propose_learned(FRAME, PRIOR, fake_detector([(300, 200, 80, 48, 0.5)]))
    assert c[0, 2] == 40 and c[0, 4] == pytest.approx(0.6) and c[0, 3] == pytest.approx(0.75)


def test_propose_learned_filters_by_size():
    det = fake_detector([(100, 100, 20, 20, 0.9), (300, 200, 80, 80, 0.9), (500, 300, 400, 400, 0.9)])
    c = propose_learned(FRAME, Prior(30.0, 60.0), det)
    assert len(c) == 1 and c[0, 0] == 300


def test_propose_learned_drops_plates_far_from_the_hands():
    det = fake_detector([(300, 200, 80, 80, 0.9), (650, 450, 80, 80, 0.95)])
    hands = np.array([[330.0, 190.0], [280.0, 195.0]])
    c = propose_learned(FRAME, Prior(30.0, 60.0, hands=hands, r_expected=40.0), det)
    assert len(c) == 1 and c[0, 0] == 300
    # without hands, or without an expected size, both are kept
    assert len(propose_learned(FRAME, Prior(30.0, 60.0), det)) == 2
    assert len(propose_learned(FRAME, Prior(30.0, 60.0, hands=hands), det)) == 2


def test_propose_learned_flags_plates_that_are_in_the_empty_scene():
    det = fake_detector([(300, 200, 80, 80, 0.9), (560, 300, 80, 80, 0.9), (100, 400, 80, 80, 0.9)])
    blank = np.zeros((2, 2), np.float32)
    bg = Background(blank, blank, blank, plates=np.array([[562.0, 301.0, 78.0, 82.0, 0.8], [140.0, 400.0, 80.0, 80.0, 0.8]]))
    c = propose_learned(FRAME, PRIOR, det, bg)
    # same place: static. Half a plate width away (IoU 1/3): a different plate.
    assert list(c[:, 5]) == [0.0, 1.0, 0.0]
    no_plates = Background(blank, blank, blank)
    assert not propose_learned(FRAME, PRIOR, det, no_plates)[:, 5].any()


def test_propose_learned_with_no_detections():
    assert propose_learned(FRAME, PRIOR, fake_detector([])).shape == (0, 6)


def test_box_iou():
    a = np.array([100.0, 100.0, 40.0, 40.0])
    assert B._box_iou(a, a) == pytest.approx(1.0)
    assert B._box_iou(a, np.array([120.0, 100.0, 40.0, 40.0])) == pytest.approx(1 / 3)
    assert B._box_iou(a, np.array([300.0, 100.0, 40.0, 40.0])) == 0.0
    assert B._box_iou(a, np.array([100.0, 100.0, 20.0, 20.0])) == pytest.approx(0.25)


# -------------------------------------------------------------------- link


def test_link_follows_the_only_candidate_and_marks_empty_frames():
    cands = [cand(100 + 2 * t, 300 - 4 * t) for t in range(20)]
    cands[7] = np.empty((0, 6))
    cands[8] = np.empty((0, 6))
    bar = link(cands, [Prior(20.0, 80.0)] * 20)
    assert len(bar) == 20
    seen = np.ones(20, bool)
    seen[7:9] = False
    assert np.allclose(bar.xy_px[seen], np.array([[100 + 2 * t, 300 - 4 * t] for t in range(20)])[seen])
    assert np.isnan(bar.xy_px[~seen]).all() and np.isnan(bar.radius_px[~seen]).all()
    assert (bar.conf[seen] == 1.0).all() and (bar.conf[~seen] == 0.0).all()
    assert np.allclose(bar.aspect[seen], 1.0) and np.isnan(bar.aspect[~seen]).all()


def test_link_with_no_candidates_at_all():
    bar = link([np.empty((0, 6))] * 5, [Prior(20.0, 80.0)] * 5)
    assert np.isnan(bar.xy_px).all() and (bar.conf == 0).all()
    assert len(link([], [])) == 0


def test_link_prefers_the_smooth_track_over_jumping_clutter():
    rng = np.random.default_rng(0)
    truth = np.array([[200 + 1.0 * t, 400 - 5.0 * t] for t in range(40)])
    cands = []
    for t in range(40):
        clutter = np.array([[*rng.uniform(50, 650, 2), 40.0, 0.8, 1.0, 0.0] for _ in range(3)])
        cands.append(np.vstack([clutter, cand(*truth[t], support=0.8)]))
    bar = link(cands, [Prior(20.0, 80.0)] * 40)
    assert np.allclose(bar.xy_px, truth)
    assert np.allclose(bar.conf, 0.8)


def test_link_prefers_a_moving_plate_to_a_static_one():
    """Equal edge support; the candidate that is also in the background model costs more."""
    truth = np.array([[200.0, 400 - 5.0 * t] for t in range(30)])
    cands = [np.vstack([cand(*STATIC, static=1.0), cand(*truth[t])]) for t in range(30)]
    bar = link(cands, [Prior(20.0, 80.0)] * 30)
    assert np.allclose(bar.xy_px, truth)


def test_link_skips_a_frame_rather_than_jump_to_a_poor_candidate():
    truth = np.array([[200.0, 400 - 5.0 * t] for t in range(20)])
    cands = [cand(*truth[t]) for t in range(20)]
    cands[10] = cand(600.0, 100.0, support=0.45)  # the plate is hidden; only clutter far away
    bar = link(cands, [Prior(20.0, 80.0)] * 20)
    assert np.isnan(bar.xy_px[10]).all() and bar.conf[10] == 0.0
    assert np.allclose(np.delete(bar.xy_px, 10, axis=0), np.delete(truth, 10, axis=0))


def test_link_keeps_to_one_plate_size():
    truth = np.array([[200.0, 400 - 5.0 * t] for t in range(20)])
    cands = [np.vstack([cand(*truth[t], r=40.0, support=0.8), cand(*truth[t], r=(20.0 if t % 2 else 40.0), support=0.9)])
             for t in range(20)]
    bar = link(cands, [Prior(10.0, 80.0)] * 20)
    assert np.ptp(bar.radius_px) == 0.0


def test_link_follows_the_plate_that_moves_with_the_hands():
    """Two equally plate-like candidates per frame: one rides with the grip, one is fixed to the rack."""
    n = 30
    grip = np.array([[300.0, 500 - 12.0 * t] for t in range(n)])  # 12 px a frame: fast for a 40 px plate
    priors = [Prior(24.0, 64.0, hands=grip[t][None], r_expected=40.0, grip=grip[t]) for t in range(n)]
    cands = [np.vstack([cand(360.0, 330.0), cand(*(grip[t] + np.array([-70.0, 5.0])))]) for t in range(n)]
    bar = link(cands, priors)
    assert np.allclose(bar.xy_px, grip + np.array([-70.0, 5.0]))


# ------------------------------------------------------ pose-derived priors


def lifter(bar: BarTrack, **kw) -> PoseTrack:
    return synth.pose_for_pull(bar, **kw)


def test_stature_px(snatch_bar, snatch_pose):
    assert stature_px(snatch_pose) == pytest.approx(synth.STATURE / synth.SCALE, rel=0.02)
    assert stature_px(lifter(snatch_bar, body_scale=0.8)) == pytest.approx(0.8 * synth.STATURE / synth.SCALE, rel=0.02)


def test_stature_px_ignores_frames_away_from_the_platform(snatch_bar, snatch_pose):
    """Walking toward the camera to stop the recording makes the lifter look taller for a few frames."""
    pose = PoseTrack(snatch_pose.xy_px.copy(), snatch_pose.conf.copy())
    ankle_y = pose.xy_px[0, KP["l_ankle"], 1]
    walk = slice(len(pose) - 30, len(pose))
    pose.xy_px[walk] = (pose.xy_px[walk] - (400, ankle_y)) * 1.6 + (400, ankle_y + 120)
    assert stature_px(pose) == pytest.approx(stature_px(snatch_pose), rel=0.01)


def test_stature_px_needs_head_and_ankles(snatch_pose):
    pose = PoseTrack(snatch_pose.xy_px.copy(), snatch_pose.conf.copy())
    pose.conf[:, KP["head"]] = 0.0
    with pytest.raises(ValueError, match="head and ankles"):
        stature_px(pose)


def test_priors_from_pose(snatch_bar, snatch_pose):
    pose = PoseTrack(snatch_pose.xy_px.copy(), snatch_pose.conf.copy())
    pose.conf[50:55, KP["l_wrist"]] = 0.0  # one wrist hidden
    pose.conf[100:110, [KP["l_wrist"], KP["r_wrist"]]] = 0.0  # both hidden briefly
    pose.conf[200:260, [KP["l_wrist"], KP["r_wrist"]]] = 0.0  # both hidden for a second
    priors = priors_from_pose(pose)
    assert len(priors) == len(pose)
    r_exp = 0.225 / 1.70 * stature_px(pose)
    assert r_exp == pytest.approx(synth.R_PX, rel=0.03)  # a 1.70 m lifter and a 450 mm plate
    p = priors[0]
    assert (p.r_expected, p.r_min, p.r_max) == pytest.approx((r_exp, 0.6 * r_exp, 1.6 * r_exp))
    assert p.hands.shape == (2, 2) and np.allclose(p.grip, snatch_bar.xy_px[0])
    assert priors[52].hands.shape == (1, 2)
    # short dropout: the gap-filled grip stands in for the hands
    assert priors[105].hands.shape == (1, 2) and np.allclose(priors[105].grip, snatch_bar.xy_px[105], atol=5)
    # long dropout: nothing to go on
    assert priors[230].hands is None and priors[230].grip is None


def test_priors_take_the_range_of_sizes(snatch_pose):
    narrow, wide = priors_from_pose(snatch_pose)[0], priors_from_pose(snatch_pose, sizes=B.PLATE_SIZES)[0]
    assert wide.r_expected == narrow.r_expected == pytest.approx(B.expected_radius(snatch_pose))
    assert wide.r_min < narrow.r_min and wide.r_max > narrow.r_max
    assert wide.r_max > 1.9 * wide.r_expected  # the near plate from 1.5 m away


def test_priors_scale_with_assumed_stature(snatch_pose):
    tall = priors_from_pose(snatch_pose, assumed_stature_m=2.0)[0]
    assert tall.r_expected == pytest.approx(0.225 / 2.0 * stature_px(snatch_pose))


# --------------------------------------------------------- drop_inconsistent


def test_drop_inconsistent_removes_detections_that_leave_the_hands():
    n = 60
    grip = np.array([[300.0 + t, 500.0 - 3 * t] for t in range(n)])
    priors = [Prior(24.0, 64.0, grip=g) for g in grip]
    xy = grip + np.array([-70.0, 5.0])
    xy[20] += (0.0, 60.0)  # 1.5 radii off: something else
    xy[40] += (10.0, 0.0)  # a quarter radius: fine
    bar = BarTrack(xy.copy(), np.full(n, 40.0), np.ones(n), np.full(n, 0.9))
    out = drop_inconsistent(bar, priors)
    assert np.isnan(out.xy_px[20]).all() and out.conf[20] == 0.0
    assert np.isnan(out.radius_px[20]) and np.isnan(out.aspect[20])
    keep = np.arange(n) != 20
    assert np.array_equal(out.xy_px[keep], xy[keep]) and (out.conf[keep] == 1.0).all()
    assert np.array_equal(bar.xy_px, xy), "the input track is not modified"


def test_drop_inconsistent_tolerance_is_in_plate_radii():
    n = 40
    grip = np.tile([300.0, 300.0], (n, 1))
    priors = [Prior(24.0, 64.0, grip=g) for g in grip]
    xy = grip + np.array([-70.0, 0.0])
    xy[10] += (0.0, 20.0)  # half a radius
    bar = BarTrack(xy, np.full(n, 40.0), np.ones(n))
    assert np.isfinite(drop_inconsistent(bar, priors).xy_px[10]).all()  # default tolerance is 0.6 radii
    assert np.isnan(drop_inconsistent(bar, priors, tol=0.4).xy_px[10]).all()
    assert drop_inconsistent(bar, priors).aspect is None


def test_drop_inconsistent_leaves_frames_without_a_grip_alone():
    n = 30
    priors = [Prior(24.0, 64.0)] * n  # no pose at all
    xy = np.random.default_rng(0).uniform(0, 500, (n, 2))
    out = drop_inconsistent(BarTrack(xy, np.full(n, 40.0), np.ones(n)), priors)
    assert np.array_equal(out.xy_px, xy)


# ------------------------------------------------------------ fuse_with_hands


R_NEAR, R_FAR = 56.0, 44.0
R_BAR = 2 / (1 / R_NEAR + 1 / R_FAR)  # the middle of the bar is midway in depth: the harmonic mean, 49.28


def plate_path(bar_xy: np.ndarray, r: float, offset) -> np.ndarray:
    """Where a plate of image radius `r` is while the middle of the bar follows `bar_xy`.

    Under perspective, something nearer the lens than the hands (bigger) travels further across
    the image than they do, in proportion to its size; `offset` is its place along the bar.
    """
    start = bar_xy[0]
    return start + (bar_xy - start) * (r / R_BAR) + np.asarray(offset, dtype=float)


NEAR = (-90.0, 6.0)
FAR = (90.0 * R_FAR / R_NEAR, -6.0 * R_FAR / R_NEAR)  # the same half-bar the other way, as seen that much further off


def two_plates(bar: BarTrack, near=NEAR, far=FAR):
    """Near and far plate tracks either side of the hands, as seen from off side-on."""
    n = len(bar)
    a = BarTrack(plate_path(bar.xy_px, R_NEAR, near), np.full(n, R_NEAR), np.full(n, 0.9), np.full(n, 0.7))
    b = BarTrack(plate_path(bar.xy_px, R_FAR, far), np.full(n, R_FAR), np.full(n, 0.8), np.full(n, 0.6))
    return a, b


def test_fuse_does_not_step_when_one_plate_takes_over_from_the_other(snatch_bar, snatch_pose):
    """The near plate moves 27% further in the image than the far one; neither is where the bar is."""
    a, b = two_plates(snatch_bar)
    n = len(snatch_bar)
    turn = np.arange(n) // 7 % 2 == 0  # they take turns being seen, as they do in a blurred pull
    for track, hidden in ((a, turn), (b, ~turn)):
        track.xy_px[hidden], track.conf[hidden] = np.nan, 0.0
    assert np.abs(a.xy_px[~turn] - snatch_bar.xy_px[~turn] - NEAR).max() > 30  # the plate alone is well off
    fused = fuse_with_hands([a, b], snatch_pose, fps=synth.FPS)
    assert np.allclose(fused.xy_px, snatch_bar.xy_px, atol=1.0)
    assert np.abs(np.diff(fused.xy_px, axis=0) - np.diff(snatch_bar.xy_px, axis=0)).max() < 1.0


def test_fuse_two_plates_puts_the_bar_at_the_hands(snatch_bar, snatch_pose):
    a, b = two_plates(snatch_bar)
    fused = fuse_with_hands([a, b], snatch_pose, fps=synth.FPS)
    assert len(fused) == len(snatch_bar)
    assert np.allclose(fused.xy_px, snatch_bar.xy_px, atol=0.5)  # the wrists are on the bar in this pose
    assert np.allclose(fused.radius_px, R_BAR)  # midway between the plates in depth: the scale at the lifter
    assert np.allclose(fused.aspect, 0.65)
    assert np.allclose(fused.conf, 0.9)  # the better of the two


def test_fuse_removes_wrist_jitter_using_the_plates(snatch_bar, snatch_pose):
    rng = np.random.default_rng(5)
    pose = PoseTrack(snatch_pose.xy_px.copy(), snatch_pose.conf.copy())
    for name in ("l_wrist", "r_wrist"):
        pose.xy_px[:, KP[name]] += rng.normal(0, 4.0, (len(pose), 2))
    fused = fuse_with_hands(list(two_plates(snatch_bar)), pose, fps=synth.FPS)
    grip_err = np.linalg.norm(B._grip(pose) - snatch_bar.xy_px, axis=1)
    fused_err = np.linalg.norm(fused.xy_px - snatch_bar.xy_px, axis=1)
    assert np.median(fused_err) < 0.5 * np.median(grip_err)


def test_fuse_falls_back_to_the_wrists_where_no_plate_is_seen(snatch_bar, snatch_pose):
    a, b = two_plates(snatch_bar)
    for pl in (a, b):
        pl.xy_px[60:90] = np.nan
        pl.conf[60:90] = 0.0
    b.xy_px[120:150] = np.nan  # only the far plate is lost here
    b.conf[120:150] = 0.0
    fused = fuse_with_hands([a, b], snatch_pose, fps=synth.FPS, carried_conf=0.35)
    assert np.allclose(fused.conf[60:90], 0.35)
    assert np.allclose(fused.xy_px[60:90], snatch_bar.xy_px[60:90], atol=1.5)
    assert np.allclose(fused.conf[120:150], 0.9)
    assert np.allclose(fused.xy_px, snatch_bar.xy_px, atol=1.5)
    assert np.isfinite(fused.radius_px).all()


def test_fuse_single_plate(snatch_bar, snatch_pose):
    a, _ = two_plates(snatch_bar)
    fused = fuse_with_hands([a], snatch_pose, fps=synth.FPS)
    assert np.allclose(fused.xy_px, snatch_bar.xy_px, atol=0.5)
    # the plate is nearer than the hands and travels 14% further: its size is brought to their depth
    assert np.allclose(fused.radius_px, R_BAR, rtol=0.01) and np.allclose(fused.aspect, 0.7)


def test_fuse_single_plate_seen_side_on_keeps_its_own_size(snatch_bar, snatch_pose):
    n = len(snatch_bar)
    a = BarTrack(snatch_bar.xy_px + np.array([0.0, 5.0]), np.full(n, 56.0), np.full(n, 0.9), np.full(n, 1.0))
    fused = fuse_with_hands([a], snatch_pose, fps=synth.FPS)
    assert np.allclose(fused.xy_px, snatch_bar.xy_px, atol=0.5) and np.allclose(fused.radius_px, 56.0, rtol=0.005)


def test_hands_per_plate_needs_travel_and_agreement():
    t = np.linspace(0, 1, 120)
    plate = np.column_stack([np.full(120, 300.0), 900 - 500 * t])
    grip = np.column_stack([np.full(120, 400.0), 880 - 400 * t])
    assert B._hands_per_plate(plate, grip, 50.0) == pytest.approx(0.8, abs=1e-6)
    close_up = np.column_stack([np.full(120, 400.0), 880 - 275 * t])  # filmed from 1.5 m, the near plate 1.8 times as large
    assert B._hands_per_plate(plate, close_up, 50.0) == pytest.approx(0.55, abs=1e-6)
    wild = grip.copy()
    wild[::9, 1] += 200.0  # the wrists are misplaced now and then: left out of the fit
    assert B._hands_per_plate(plate, wild, 50.0) == pytest.approx(0.8, abs=0.01)
    assert B._hands_per_plate(plate * [1, 0.2], grip, 50.0) is None  # the bar hardly moved
    noisy = grip + np.random.default_rng(0).normal(0, 60.0, grip.shape)
    assert B._hands_per_plate(plate, noisy, 50.0) is None  # hands and plate do not move together
    assert B._hands_per_plate(plate[:10], grip[:10], 50.0) is None


def test_fuse_with_a_plate_that_was_hardly_seen(snatch_bar, snatch_pose):
    """Fewer than five sightings is not enough to learn the plate's offset from the hands."""
    a, b = two_plates(snatch_bar)
    b.xy_px[3:] = np.nan
    b.conf[3:] = 0.0
    fused = fuse_with_hands([a, b], snatch_pose, fps=synth.FPS)
    assert np.allclose(fused.xy_px, snatch_bar.xy_px, atol=0.5)


def test_fuse_with_no_plate_at_all_is_the_wrists(snatch_bar, snatch_pose):
    n = len(snatch_bar)
    nothing = BarTrack(np.full((n, 2), np.nan), np.full(n, np.nan), np.zeros(n), np.full(n, np.nan))
    fused = fuse_with_hands([nothing], snatch_pose, fps=synth.FPS)
    assert np.allclose(fused.xy_px, snatch_bar.xy_px, atol=1.5)  # wrists, lightly median-filtered
    assert np.allclose(fused.conf, 0.35)
    assert np.isnan(fused.radius_px).all() and np.allclose(fused.aspect, 1.0)


def test_fuse_leaves_gaps_where_neither_plate_nor_hands_are_seen(snatch_bar, snatch_pose):
    pose = PoseTrack(snatch_pose.xy_px.copy(), snatch_pose.conf.copy())
    pose.conf[100:160, [KP["l_wrist"], KP["r_wrist"]]] = 0.0
    a, _ = two_plates(snatch_bar)
    a.xy_px[100:160], a.conf[100:160] = np.nan, 0.0
    fused = fuse_with_hands([a], pose, fps=synth.FPS)
    assert np.isnan(fused.xy_px[120:140]).all() and (fused.conf[120:140] == 0).all()


def side_on_squats(near: float = 1.8):
    """(plate track, bar, pose) of squats filmed from the side, close by: the plate looks `near` times its size at
    the lifter, moves that much further across the picture, and hides the hands. Where it does, the wrist keypoints
    are put somewhere on the plate or are not found at all."""
    bar = synth.squats(reps=2)
    pose = synth.pose_for_rack(bar)
    n, r = len(bar), near * synth.R_PX
    plate = bar.xy_px[0] + (bar.xy_px - bar.xy_px[0]) * near
    low = bar.xy_px[:, 1] > bar.xy_px[0, 1] + 0.3 * np.ptp(bar.xy_px[:, 1])
    rng = np.random.default_rng(1)
    for name in ("l_wrist", "r_wrist"):
        i = KP[name]
        pose.xy_px[:, i] += rng.normal(0, 12.0, (n, 2))
        pose.xy_px[low, i, 1] = bar.xy_px[low, 1].max() + rng.normal(0, 40.0, low.sum())  # stuck near the bottom
        pose.conf[np.flatnonzero(low)[::2], i] = 0.0
    return BarTrack(plate, np.full(n, r), np.full(n, 0.9), np.ones(n)), bar, pose


def in_radii(track: BarTrack) -> np.ndarray:
    """The path in plate radii from where it starts, which is what every distance and speed is computed from."""
    return (track.xy_px - np.nanmedian(track.xy_px[:30], axis=0)) / np.nanmedian(track.radius_px)


def test_fuse_single_plate_follows_the_plate_not_the_wrists_it_hides():
    plate, bar, pose = side_on_squats()
    assert B._hands_per_plate(plate.xy_px, B._grip(pose), 90.0) is None  # the wrists are no use for the scale
    fused = fuse_with_hands([plate], pose, fps=synth.FPS)
    assert (fused.conf > 0.5).all()  # also in the frames where no wrist was found
    assert np.allclose(in_radii(fused), in_radii(bar), atol=0.02)
    assert not fused.at_lifter  # the plate's own scale has to be used with it, not the lifter's


def test_fuse_single_plate_joins_long_gaps_without_a_step():
    """The hands stand in for the plate for three seconds. They are a plate or so off, and stay as far off as they were."""
    plate, bar, _ = side_on_squats()
    pose = synth.pose_for_rack(bar)
    wrists = [KP["l_wrist"], KP["r_wrist"]]
    pose.xy_px[:, wrists, 1] += np.random.default_rng(2).normal(0, 25.0, (len(bar), 1))  # too rough to read a scale from
    gap = slice(200, 380)
    plate.xy_px[gap], plate.conf[gap] = np.nan, 0.0
    fused = fuse_with_hands([plate], pose, fps=synth.FPS)
    still = np.abs(np.gradient(bar.xy_px[:, 1])) < 0.5
    steps = np.linalg.norm(np.diff(B._median_filter(fused.xy_px, half=5), axis=0), axis=1)
    assert np.isfinite(fused.xy_px[gap]).all() and np.allclose(fused.conf[250:330], 0.35)
    assert steps[198:203].max() < 25.0 and steps[377:382].max() < 25.0 and still.any()


def rack_line(n: int, y) -> np.ndarray:
    """A level line found at height `y` in every frame."""
    return np.column_stack([np.full(n, 400.0), np.broadcast_to(y, n), np.ones(n), np.zeros(n), np.full(n, 0.9)]).astype(float)


def test_fuse_ignores_shaft_lines_that_do_not_move_with_the_plate():
    """From the side there is no shaft to see, and what is marked as one is the safety bars of the rack."""
    plate, bar, pose = side_on_squats(near=1.4)
    gap = slice(150, 190)
    plate.xy_px[gap], plate.conf[gap] = np.nan, 0.0
    plain = fuse_with_hands([plate], pose, fps=synth.FPS)
    plate.shaft_px = rack_line(len(bar), np.where(np.arange(len(bar)) % 9 < 4, 330.0, 450.0))
    fused = fuse_with_hands([plate], pose, fps=synth.FPS)
    assert np.allclose(fused.xy_px, plain.xy_px, equal_nan=True) and np.array_equal(fused.conf, plain.conf)


def test_fuse_ignores_shaft_lines_that_no_plate_vouches_for():
    plate, bar, pose = side_on_squats(near=1.4)
    seen = np.zeros(len(bar), bool)
    seen[:60] = True
    plate.xy_px[~seen], plate.conf[~seen] = np.nan, 0.0
    plate.shaft_px = rack_line(len(bar), 330.0)
    plate.shaft_px[:55] = np.nan  # five frames with both
    assert not np.isclose(fuse_with_hands([plate], pose, fps=synth.FPS).conf, SHAFT_CONF).any()


# ------------------------------------------------------------------ track_bar


def test_bar_tracker_follows_plate_without_pose():
    frames, truth = synth.plate_frames()
    bar = track_bar(frames)
    seen = bar.conf > 0.5
    assert seen.mean() > 0.9
    err = np.linalg.norm(bar.xy_px[seen] - truth[seen], axis=1)
    assert np.median(err) < 3.0
    assert np.median(bar.radius_px[seen]) == pytest.approx(40, abs=3)


def test_bar_tracker_reports_the_view_aspect():
    frames, truth = synth.plate_frames(n=30, aspect=0.6)
    bar = track_bar(frames)
    assert bar.view_aspect() == pytest.approx(0.6, abs=0.05)
    assert np.median(bar.radius_px) == pytest.approx(40, abs=3)
    assert np.median(np.linalg.norm(bar.xy_px - truth, axis=1)) < 3.0


def test_bar_tracker_needs_the_background_to_ignore_a_parked_plate(cluttered):
    frames, truth, bg = cluttered
    bar = track_bar(frames, background=bg)
    assert (bar.conf > 0.5).all()
    assert np.max(np.linalg.norm(bar.xy_px - truth, axis=1)) < 3.0
    # Without the background model the parked plate, which never moves, is the smoother track.
    fooled = track_bar(frames)
    assert np.median(np.linalg.norm(fooled.xy_px - STATIC, axis=1)) < 3.0


def test_bar_tracker_reports_progress_and_accepts_a_generator():
    frames, _ = synth.plate_frames(n=8)
    ticks = []
    bar = track_bar((f for f in frames), frame_height=H, progress=ticks.append)
    assert ticks == list(range(8)) and len(bar) == 8


def test_bar_tracker_with_a_learned_detector():
    frames, truth = synth.plate_frames(n=30)
    calls = iter(range(len(frames)))

    def detector(frame):
        i = next(calls)
        return np.array([[*truth[i], 80.0, 80.0, 0.9], [*STATIC, 30.0, 30.0, 0.99]], dtype=np.float32)

    bar = track_bar(frames, detector=detector)
    assert np.allclose(bar.xy_px, truth) and np.allclose(bar.radius_px, 40.0)
    assert np.allclose(bar.conf, 0.95) and np.allclose(bar.aspect, 1.0)


def test_bar_tracker_with_pose_and_two_plates(snatch_bar, snatch_pose):
    """Off side-on: a plate each side of the hands. The fused track sits on the bar, between them."""
    near, far = plate_path(snatch_bar.xy_px, R_NEAR, NEAR), plate_path(snatch_bar.xy_px, R_FAR, FAR)
    calls = iter(range(len(snatch_bar)))

    def detector(frame):
        i = next(calls)
        rows = [[*near[i], 67.0, 112.0, 0.9]]
        if not 60 <= i < 100:  # the far plate washes out for a while
            rows.append([*far[i], 53.0, 88.0, 0.8])
        return np.array(rows, dtype=np.float32)

    blank = np.zeros((1000, 800, 3), np.uint8)
    bar = track_bar((blank for _ in range(len(snatch_bar))), snatch_pose, fps=synth.FPS, detector=detector)
    assert len(bar) == len(snatch_bar)
    assert np.allclose(bar.xy_px, snatch_bar.xy_px, atol=1.0)
    assert np.allclose(bar.radius_px, R_BAR)
    assert bar.view_aspect() == pytest.approx(0.6, abs=0.01)
    assert (bar.conf > 0.5).all()


def test_track_plates_accepts_a_near_plate_almost_twice_the_expected_size():
    plate, bar, pose = side_on_squats(near=1.8)
    calls = iter(range(len(bar)))
    blank = np.zeros((1000, 800, 3), np.uint8)
    tracks = B.track_plates((blank for _ in range(len(bar))), pose,
                            detector=lambda frame: np.array([[*plate.xy_px[next(calls)], 180.0, 180.0, 0.9]], dtype=np.float32))
    assert len(tracks) == 1 and (tracks[0].conf > 0.5).mean() > 0.95
    assert np.nanmedian(tracks[0].radius_px) == pytest.approx(90.0)


def test_track_plates_prefers_the_usual_size_to_small_plates_parked_along_the_way(snatch_bar, snatch_pose):
    """Small plates on a rack, right behind where the bar is held at the start and overhead, look better than the
    bar's own plate, which is missed in one frame out of six. A track of them covers less of the lift."""
    n = len(snatch_bar)
    plate = snatch_bar.xy_px + np.array([-75.0, 0.0])
    parked = [snatch_bar.xy_px[t] + np.array([-60.0, 10.0]) for t in (0, n - 1)]
    calls = iter(range(n))

    def detector(frame):
        i = next(calls)
        rows = [[*p, 56.0, 56.0, 0.95] for p in parked] + ([[*plate[i], 100.0, 100.0, 0.4]] if i % 6 else [])
        return np.array(rows, dtype=np.float32)

    blank = np.zeros((1000, 800, 3), np.uint8)
    (track,) = B.track_plates((blank for _ in range(n)), snatch_pose, detector=detector)
    assert np.nanmedian(track.radius_px) == pytest.approx(50.0) and (track.conf > 0.5).mean() > 0.8


def test_track_plates_keeps_the_near_plate_when_the_far_one_shows_now_and_then(snatch_bar, snatch_pose):
    """From the side the near plate is in front of the hands. In some frames it is a little to their left, and in
    others the far plate comes out from behind on their right: two sparse tracks, not a better account of the bar."""
    n = len(snatch_bar)
    near = snatch_bar.xy_px + np.where((np.arange(n) % 40 < 6)[:, None], [-28.0, 0.0], [0.0, 0.0])
    far = snatch_bar.xy_px + np.array([70.0, -10.0])
    calls = iter(range(n))

    def detector(frame):
        i = next(calls)
        rows = [[*near[i], 120.0, 120.0, 0.9]] + ([[*far[i], 60.0, 60.0, 0.8]] if i % 40 > 30 else [])
        return np.array(rows, dtype=np.float32)

    blank = np.zeros((1000, 800, 3), np.uint8)
    tracks = B.track_plates((blank for _ in range(n)), snatch_pose, detector=detector)
    assert len(tracks) == 1 and (tracks[0].conf > 0.5).mean() > 0.95
    assert np.allclose(tracks[0].xy_px, near, atol=1.0)


def test_bar_tracker_with_pose_and_no_plate_follows_the_wrists(snatch_bar, snatch_pose):
    blank = np.zeros((1000, 800, 3), np.uint8)
    bar = track_bar((blank for _ in range(len(snatch_bar))), snatch_pose, fps=synth.FPS,
                    detector=lambda frame: np.empty((0, 5), np.float32))
    assert np.allclose(bar.xy_px, snatch_bar.xy_px, atol=1.5)
    assert np.allclose(bar.conf, 0.35) and np.isnan(bar.radius_px).all()


def test_bar_tracker_with_pose_ignores_a_parked_plate(snatch_bar, snatch_pose):
    """One plate rides with the hands; a higher-scoring one is parked right beside the bar's path."""
    plate = snatch_bar.xy_px + np.array([-70.0, 5.0])
    calls = iter(range(len(snatch_bar)))

    def detector(frame):
        i = next(calls)
        return np.array([[*plate[i], 100.0, 100.0, 0.7], [470.0, 650.0, 100.0, 100.0, 0.99]], dtype=np.float32)

    blank = np.zeros((1000, 800, 3), np.uint8)
    small = np.zeros((2, 2), np.float32)
    bg = Background(small, small, small, plates=np.array([[470.0, 650.0, 100.0, 100.0, 0.99]]))
    bar = track_bar((blank for _ in range(len(snatch_bar))), snatch_pose, background=bg, fps=synth.FPS,
                    detector=detector)
    err = np.linalg.norm(bar.xy_px - snatch_bar.xy_px, axis=1)
    assert np.median(err) < 2.0 and np.percentile(err, 95) < 10.0


# ------------------------------------------------------------ background_model


def test_background_model_from_a_video(tmp_path, cluttered):
    from oly_coach.video import Writer

    frames, truth, _ = cluttered
    path = tmp_path / "clip.mp4"
    with Writer(path, 30.0, (W, H)) as w:
        for f in frames:
            w.write(f)
    bg = B.background_model(path)
    assert bg.blur.shape == (H, W) and bg.gx.shape == (H, W) and bg.gy.shape == (H, W)
    assert bg.bgr is None and bg.plates is None
    # the parked plate is part of the scene; the moving one is not
    assert ellipse_support(bg.gx, bg.gy, *STATIC, 40, 40) > 0.8
    assert ellipse_support(bg.gx, bg.gy, *truth[20], 40, 40) < 0.3
    c = propose(frames[20], PRIOR, bg)
    assert np.linalg.norm(nearest(c, truth[20])[:2] - truth[20]) < 2.0
    assert np.all(np.linalg.norm(c[:, :2] - STATIC, axis=1) > 60)


def test_background_model_runs_the_detector_on_the_empty_scene(tmp_path, cluttered):
    from oly_coach.video import Writer

    frames, _, _ = cluttered
    path = tmp_path / "clip.mp4"
    with Writer(path, 30.0, (W, H)) as w:
        for f in frames:
            w.write(f)
    seen = []

    def detector(frame):
        seen.append(frame.shape)
        return np.array([[*STATIC, 80.0, 80.0, 0.9]], dtype=np.float32)

    bg = B.background_model(path, detector=detector)
    assert seen == [(H, W, 3)]
    assert bg.bgr.shape == (H, W, 3) and bg.bgr.dtype == np.uint8
    assert np.allclose(bg.plates, [[*STATIC, 80.0, 80.0, 0.9]])
    # the colour median shows the parked plate and not the moving one
    assert bg.bgr[int(STATIC[1]) + 20, int(STATIC[0]) + 20].mean() < 60


def test_background_model_needs_a_few_frames(tmp_path):
    from oly_coach.video import Writer

    path = tmp_path / "short.mp4"
    with Writer(path, 30.0, (64, 48)) as w:
        for _ in range(3):
            w.write(np.zeros((48, 64, 3), np.uint8))
    assert B.background_model(path) is None
    assert B.background_model(tmp_path / "missing.mp4") is None


def test_single_frame_dropout_is_bridged_from_the_plate_not_the_wrists():
    """Regression: one missed detection in a front rack, where the wrist keypoints are noisy.

    Filling that frame from the wrists put it several centimetres off the path, which the
    velocity then read as the bar stalling mid-rep.
    """
    from oly_coach.trackers.barbell import fuse_with_hands
    from oly_coach.types import KEYPOINTS, KP, BarTrack, PoseTrack

    n, fps = 60, 30.0
    rng = np.random.default_rng(0)
    bar_y = 900.0 - 8.0 * np.arange(n)  # steady ascent, 8 px a frame
    plate = np.stack([np.full(n, 500.0), bar_y], axis=1)
    xy = np.full((n, len(KEYPOINTS), 2), np.nan)
    conf = np.zeros((n, len(KEYPOINTS)))
    for name, dx in (("l_wrist", -20.0), ("r_wrist", 20.0)):
        xy[:, KP[name]] = np.stack([np.full(n, 420.0 + dx), bar_y + rng.normal(0, 25.0, n)], axis=1)
        conf[:, KP[name]] = 0.9
    pose = PoseTrack(xy_px=xy, conf=conf)
    seen = np.ones(n, dtype=bool)
    seen[[20, 41]] = False
    track = BarTrack(np.where(seen[:, None], plate, np.nan), np.where(seen, 50.0, np.nan), np.where(seen, 0.9, 0.0),
                     np.where(seen, 1.0, np.nan))

    fused = fuse_with_hands([track], pose, fps)

    steps = np.diff(fused.xy_px[:, 1])
    assert np.all(np.abs(steps[5:-5] + 8.0) < 5.0), "the path must keep rising steadily through the dropouts"
    assert fused.conf[20] < 0.5 and fused.conf[41] < 0.5, "bridged frames are still not 'plate seen'"


def test_fuse_two_plates_does_not_follow_wrists_that_are_misplaced_overhead(snatch_bar, snatch_pose):
    """From behind, the wrist keypoints land on the shoulders once the arms are up. The plates know better."""
    a, b = two_plates(snatch_bar)
    pose = PoseTrack(snatch_pose.xy_px.copy(), snatch_pose.conf.copy())
    top = np.arange(len(pose)) > len(pose) - 100  # the last stretch, bar overhead
    for name in ("l_wrist", "r_wrist"):
        pose.xy_px[top, KP[name], 1] += 150.0
    fused = fuse_with_hands([a, b], pose, fps=synth.FPS)
    assert np.allclose(fused.xy_px, snatch_bar.xy_px, atol=1.0)


def test_fuse_two_plates_reads_their_depths_from_how_far_each_travels(snatch_bar, snatch_pose):
    """The far plate's radius came out a fifth too small. Its travel still says how far off it is."""
    a, b = two_plates(snatch_bar)
    b.radius_px[:] = 0.8 * R_FAR
    fused = fuse_with_hands([a, b], snatch_pose, fps=synth.FPS)
    assert np.allclose(fused.radius_px, R_BAR, rtol=0.01)  # the near plate's size, at the middle of the bar
    assert np.allclose(np.diff(fused.xy_px, axis=0), np.diff(snatch_bar.xy_px, axis=0), atol=0.5)
    still = BarTrack(np.tile(a.xy_px[0], (len(a), 1)), a.radius_px, a.conf, a.aspect)
    other = BarTrack(np.tile(b.xy_px[0], (len(b), 1)), b.radius_px, b.conf, b.aspect)
    held = fuse_with_hands([still, other], snatch_pose, fps=synth.FPS)  # nothing moved: the radii are all there is
    assert np.allclose(held.radius_px, 2 / (1 / R_NEAR + 1 / (0.8 * R_FAR)))


def test_fuse_two_tracks_that_are_not_one_bar_goes_by_the_hands(snatch_bar, snatch_pose):
    """The second "plate" jumps about (it is partly a plate in the rack): the two cannot place the bar between them."""
    a, b = two_plates(snatch_bar)
    rng = np.random.default_rng(3)
    b.xy_px[::3] += rng.normal(0, 120.0, b.xy_px[::3].shape)
    fused = fuse_with_hands([a, b], snatch_pose, fps=synth.FPS)
    err = np.linalg.norm(fused.xy_px - snatch_bar.xy_px, axis=1)
    assert np.median(err) < 15.0  # anchored to the wrists, which are on the bar in this pose
