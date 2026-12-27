"""Linking people into tracks and picking the lifter, with the pose model replaced by a script."""

import numpy as np
import pytest

from oly_coach.trackers import pose as pose_module
from oly_coach.trackers.pose import on_someone_else, only_the_lifter, track_lifter
from oly_coach.types import KEYPOINTS, KP, PoseTrack

K = len(KEYPOINTS)
FRAME = np.zeros((8, 8, 3), np.uint8)  # the fake estimator never looks at it


def person(x: float, height: float = 300.0, ground: float = 500.0, conf: float = 0.9):
    """One detected person: 26 keypoints spread over a box `height` tall standing at x."""
    rng = np.random.default_rng(0)
    pts = np.stack([x + (rng.random(K) - 0.5) * 0.35 * height, ground - rng.random(K) * height], axis=1)
    pts[KP["head"]] = (x, ground - height)
    pts[KP["l_ankle"]] = (x - 0.15 * height, ground)
    pts[KP["r_ankle"]] = (x + 0.15 * height, ground)
    return pts, np.full(K, conf)


class Script:
    """Stands in for PoseEstimator: frame i -> the people listed for it."""

    def __init__(self, per_frame):
        self.per_frame = per_frame
        self.i = 0

    def __call__(self, frame):
        people = self.per_frame[self.i]
        self.i += 1
        if not people:
            return np.empty((0, K, 2)), np.empty((0, K))
        return np.stack([p[0] for p in people]), np.stack([p[1] for p in people])


def run(per_frame, **kw):
    return track_lifter([FRAME] * len(per_frame), Script(per_frame), **kw)


def test_single_person_is_returned_as_is():
    script = [[person(300 + i)] for i in range(30)]
    track = run(script)
    assert track.xy_px.shape == (30, K, 2) and track.conf.shape == (30, K)
    for i in (0, 15, 29):
        assert np.array_equal(track.xy_px[i], script[i][0][0])
    assert np.allclose(track.conf, 0.9)


def test_no_frames_and_no_people():
    empty = run([])
    assert empty.xy_px.shape == (0, K, 2)
    nobody = run([[] for _ in range(10)])
    assert np.isnan(nobody.xy_px).all() and (nobody.conf == 0).all() and len(nobody) == 10


def test_the_lifter_is_the_biggest_person_whatever_the_detection_order():
    """A bystander further from the camera is listed first in every frame, and is on screen for longer."""
    script = []
    for i in range(60):
        people = [person(600, height=150)]
        if 10 <= i < 50:
            people.append(person(250 + i, height=320))
        script.append(people)
    track = run(script)
    assert np.isnan(track.xy_px[:10]).all() and np.isnan(track.xy_px[50:]).all()
    for i in (10, 30, 49):
        assert np.array_equal(track.xy_px[i], script[i][1][0])


def test_people_with_too_few_confident_keypoints_are_ignored():
    ghost = person(300, height=400)
    ghost[1][:] = 0.1
    ghost[1][:5] = 0.9  # only five keypoints above 0.3
    script = [[ghost, person(500, height=200)] for _ in range(20)]
    track = run(script)
    assert np.array_equal(track.xy_px[5], script[5][1][0])


def test_frames_where_the_lifter_is_not_found_stay_empty():
    script = [[person(300)] if not 10 <= i < 14 else [] for i in range(30)]
    track = run(script)
    assert np.isnan(track.xy_px[10:14]).all() and (track.conf[10:14] == 0).all()
    assert np.isfinite(track.xy_px[:10]).all() and np.isfinite(track.xy_px[14:]).all()


def test_lifter_walking_out_of_shot_and_back_is_stitched():
    """Gone for longer than the 20 frames a track is kept alive: a new track, joined to the first."""
    script = [[person(300)] if not 30 <= i < 60 else [] for i in range(100)]
    track = run(script)
    assert np.isfinite(track.xy_px[:30]).all() and np.isfinite(track.xy_px[60:]).all()
    assert np.isnan(track.xy_px[30:60]).all()


def test_a_second_big_person_at_the_same_time_is_not_merged_in():
    """A training partner of similar size on the next platform must not overwrite the lifter's frames."""
    script = [[person(200, height=320), person(600, height=300)] for _ in range(40)]
    track = run(script)
    for i in (0, 20, 39):
        assert np.array_equal(track.xy_px[i], script[i][0][0])


def test_a_brief_or_small_other_track_is_not_stitched_on():
    script = []
    for i in range(80):
        if i < 50:
            script.append([person(300, height=320)])
        elif i < 60:
            script.append([person(700, height=320)])  # someone else, same size, 10 frames only
        else:
            script.append([person(700, height=100)])  # someone else, long enough, far too small
    track = run(script)
    assert np.isfinite(track.xy_px[:50]).all() and np.isnan(track.xy_px[50:]).all()


def test_progress_is_reported_per_frame():
    ticks = []
    run([[person(300)] for _ in range(7)], progress=ticks.append)
    assert ticks == list(range(7))


def test_box_uses_confident_keypoints_when_there_are_enough():
    pts, conf = person(300, height=300)
    pts[KP["nose"]] = (5000.0, -5000.0)  # a wild keypoint the model is not confident about
    conf[KP["nose"]] = 0.05
    centre, area = pose_module._box(pts, conf)
    assert abs(centre[0] - 300) < 60 and 300 <= centre[1] <= 400
    assert area < 300 * 300
    # with fewer than four confident points every keypoint counts
    conf[:] = 0.05
    _, area_all = pose_module._box(pts, conf)
    assert area_all > 1e6


def test_pick_device_passes_explicit_choices_through():
    pytest.importorskip("rtmlib")
    assert pose_module.pick_device("cpu") == "cpu"
    assert pose_module.pick_device("auto") in ("cuda", "directml", "mps", "cpu")


def test_lifter_hidden_by_a_passer_by_is_picked_up_again():
    """The lifter's first track follows the passer-by for a few frames while the lifter, back in
    view, has already started a second one. Those few shared frames must not cost the rest."""
    script = []
    for i in range(140):
        if i < 60:
            script.append([person(300)])
        elif i < 66:  # hidden: only the passer-by, close to where the lifter stood
            script.append([person(330, height=340)])
        elif i < 72:  # both: the old track is still on the passer-by, who is walking off
            script.append([person(330 + 40 * (i - 65), height=340), person(300)])
        else:
            script.append([person(300)])
    track = run(script)
    assert np.isfinite(track.xy_px[:60]).all()
    assert np.isfinite(track.xy_px[72:]).all()
    assert np.array_equal(track.xy_px[100], script[100][0][0])


# ------------------------------------------------------------ the skeleton on somebody else


def standing_at(xs, height: float = 300.0) -> PoseTrack:
    """A person at x = xs[i] in frame i; NaN where nobody was found."""
    people = [person(0.0 if np.isnan(x) else x, height) for x in xs]
    xy = np.stack([p[0] for p in people])
    conf = np.stack([p[1] for p in people])
    xy[np.isnan(xs)], conf[np.isnan(xs)] = np.nan, 0.0
    xy[:, :, 0] += 0.5 * np.sin(np.arange(len(xs)))[:, None]  # nobody stands perfectly still
    return PoseTrack(xy, conf)


def test_frames_on_a_passer_by_are_marked_as_not_seen():
    """The skeleton hops to someone walking through the picture and back to the lifter, who never moved."""
    xs = np.full(200, 300.0)
    xs[90:120] = np.linspace(520, 150, 30)  # walks past, right across the lifter
    xs[120:122] = np.nan
    pose = standing_at(xs)
    other = on_someone_else(pose, fps=30.0)
    assert np.array_equal(np.flatnonzero(other), np.arange(90, 122))
    clean = only_the_lifter(pose, 30.0)
    assert np.isnan(clean.point("l_hip")[90:122]).all() and np.isfinite(clean.point("l_hip")[:90]).all()
    assert np.isfinite(clean.point("l_hip")[122:]).all() and np.isfinite(pose.point("l_hip")[90:120]).all()  # a copy
    assert not on_someone_else(clean, 30.0).any()  # doing it again changes nothing


def test_the_lifter_moving_or_leaving_is_not_someone_else():
    walk = np.concatenate([np.full(90, 300.0), np.linspace(300, 900, 45), np.linspace(900, 300, 45), np.full(90, 300.0)])
    assert not on_someone_else(standing_at(walk), 30.0).any()  # there and back on foot
    gone = np.concatenate([np.full(90, 300.0), np.full(60, 900.0)])
    assert not on_someone_else(standing_at(gone), 30.0).any()  # a jump, but not back again
    moved = np.concatenate([np.full(90, 300.0), np.full(20, 900.0), np.full(90, 600.0)])
    assert not on_someone_else(standing_at(moved), 30.0).any()  # comes back somewhere else
    long = np.concatenate([np.full(90, 300.0), np.full(120, 900.0), np.full(90, 300.0)])
    assert not on_someone_else(standing_at(long), 30.0).any()  # too long to be someone passing
    nobody = standing_at(np.full(20, np.nan))
    assert not on_someone_else(nobody, 30.0).any() and only_the_lifter(nobody, 30.0) is nobody
