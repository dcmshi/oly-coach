"""The bar's shaft as a line: fitting it in a shaft map, and what the tracker does with it."""

from __future__ import annotations

import numpy as np
import pytest

from oly_coach.trackers import barbell as B
from oly_coach.trackers.barbell import BAR_LENGTH_M, PLATE_SEPARATION_M, fuse_with_hands, track_plates
from oly_coach.trackers.plates import STRIDE, PlateDetector
from oly_coach.trackers.shaft import fit_line, height_at
from oly_coach.types import KP, SHAFT_CONF, BarTrack, PoseTrack

from . import synth
from .test_barbell_tracker import FAR, NEAR, R_BAR, two_plates


def shaft_map(a, b, shape=(120, 160), gap=None) -> np.ndarray:
    """A map with the segment a-b marked (x, y in cells), optionally with a stretch of it missing."""
    ys, xs = np.mgrid[: shape[0], : shape[1]].astype(float)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((xs - a[0]) * d[0] + (ys - a[1]) * d[1]) / (d @ d), 0, 1)
    heat = np.exp(-((xs - a[0] - t * d[0]) ** 2 + (ys - a[1] - t * d[1]) ** 2) / 2)
    if gap:
        heat[(t > gap[0]) & (t < gap[1])] = 0.0
    return heat


def off_line(line, point) -> float:
    return abs((np.asarray(point, float) - line[:2]) @ np.array([-line[3], line[2]]))


def test_fit_line_finds_a_sloping_bar():
    line = fit_line(shaft_map((20, 40), (120, 70)))
    assert line is not None
    assert off_line(line, (20, 40)) < 0.3 and off_line(line, (120, 70)) < 0.3
    assert line[2] > 0 and np.hypot(line[2], line[3]) == pytest.approx(1.0)
    assert np.degrees(np.arctan2(line[3], line[2])) == pytest.approx(np.degrees(np.arctan2(30, 100)), abs=0.5)
    assert 0.4 < line[4] <= 1.0


def test_fit_line_joins_the_pieces_either_side_of_the_lifter():
    whole = fit_line(shaft_map((20, 40), (120, 70)))
    broken = fit_line(shaft_map((20, 40), (120, 70), gap=(0.35, 0.6)))
    assert whole is not None and broken is not None
    assert off_line(broken, (20, 40)) < 0.5 and off_line(broken, (120, 70)) < 0.5  # both pieces were used


def test_fit_line_rejects_blobs_short_marks_and_empty_maps():
    assert fit_line(np.zeros((120, 160))) is None
    ys, xs = np.mgrid[:120, :160]
    assert fit_line(np.exp(-((xs - 80) ** 2 + (ys - 60) ** 2) / (2 * 8.0**2))) is None  # round, not a bar
    assert fit_line(shaft_map((20, 40), (25, 41))) is None  # a few cells long
    assert fit_line(shaft_map((20, 40), (25, 41)), min_length=3) is not None


def test_fit_line_takes_the_bar_near_the_hands_not_the_longer_one_across_the_room():
    heat = np.maximum(shaft_map((10, 20), (150, 20)), shaft_map((60, 90), (110, 95)))
    assert off_line(fit_line(heat), (80, 20)) < 0.5  # the longer one, with nothing to go on
    near = fit_line(heat, near=np.array([85.0, 100.0]), reach=15.0)
    assert near is not None and off_line(near, (60, 90)) < 0.5
    assert fit_line(heat, near=np.array([85.0, 55.0]), reach=10.0) is None  # no bar within reach


def test_height_at_keeps_x_for_a_bar_across_the_image_and_projects_for_one_up_it():
    across = np.array([100.0, 50.0, np.cos(0.2), np.sin(0.2), 1.0])
    assert height_at(across, np.array([150.0, 400.0])) == pytest.approx([150.0, 50 + 50 * np.tan(0.2)])
    up = np.array([100.0, 50.0, 0.0, 1.0, 1.0])
    assert height_at(up, np.array([130.0, 90.0])) == pytest.approx([100.0, 90.0])


def test_detector_reports_the_shaft_in_full_resolution_pixels():
    det = PlateDetector.__new__(PlateDetector)
    det._shaft = None
    assert det.shaft() is None  # a model with no shaft map
    det._shaft = (shaft_map((20, 40), (120, 70)), 8.0)  # 8 pixels of the frame per cell
    line = det.shaft()
    assert line is not None and off_line(line, (160, 320)) < 3 and off_line(line, (960, 560)) < 3
    assert det.shaft(near=np.array([560.0, 440.0]), reach=80.0) is not None
    assert det.shaft(near=np.array([560.0, 900.0]), reach=80.0) is None
    assert det.shaft(near=np.array([np.nan, np.nan]), reach=80.0) is not None  # no hands: look everywhere
    assert STRIDE == 4


# ------------------------------------------------------------------ in the tracker


def test_fuse_gives_the_tips_of_the_bar_through_both_plates(snatch_bar, snatch_pose):
    a, b = two_plates(snatch_bar)
    fused = fuse_with_hands([a, b], snatch_pose, fps=synth.FPS)
    assert fused.ends_px is not None and fused.ends_px.shape == (len(snatch_bar), 2, 2)
    t = 40
    tips, mid = fused.ends_px[t], fused.xy_px[t]
    along = (a.xy_px[t] - b.xy_px[t]) / np.linalg.norm(a.xy_px[t] - b.xy_px[t])
    normal = np.array([-along[1], along[0]])
    for p in (*tips, mid):  # tips, plates and middle are on one line
        assert abs((p - a.xy_px[t]) @ normal) < 0.5
    reach = [(tip - mid) @ along for tip in tips]
    near_tip, far_tip = max(reach), -min(reach)
    assert near_tip > (a.xy_px[t] - mid) @ along and far_tip > (mid - b.xy_px[t]) @ along  # past the plates
    assert near_tip > far_tip  # the half of the bar towards the camera looks longer
    assert BAR_LENGTH_M > PLATE_SEPARATION_M and NEAR[0] < 0 < FAR[0]


def test_fuse_gives_no_tips_from_one_plate(snatch_bar, snatch_pose):
    a, _ = two_plates(snatch_bar)
    assert fuse_with_hands([a], snatch_pose, fps=synth.FPS).ends_px is None


def lines_through(xy: np.ndarray, slope: float = 0.1) -> np.ndarray:
    """A shaft line through each bar position, quoted at a point 60 px along the bar from it."""
    u = np.array([1.0, slope]) / np.hypot(1.0, slope)
    return np.column_stack([xy + 60 * u, np.tile(u, (len(xy), 1)), np.full(len(xy), 0.9)])


def test_fuse_puts_the_bar_on_the_shaft_where_no_plate_is_seen_and_the_wrists_are_wrong(snatch_bar, snatch_pose):
    a, b = two_plates(snatch_bar)
    gap = slice(60, 90)
    for pl in (a, b):
        pl.xy_px[gap], pl.conf[gap] = np.nan, 0.0
    pose = PoseTrack(snatch_pose.xy_px.copy(), snatch_pose.conf.copy())
    for name in ("l_wrist", "r_wrist"):
        pose.xy_px[gap, KP[name], 1] += 2 * R_BAR  # the wrists are put two plate radii too low
    without = fuse_with_hands([a, b], pose, fps=synth.FPS)
    assert np.abs(without.xy_px[gap, 1] - snatch_bar.xy_px[gap, 1]).max() > R_BAR
    a.shaft_px = lines_through(snatch_bar.xy_px)
    fused = fuse_with_hands([a, b], pose, fps=synth.FPS)
    assert np.allclose(fused.xy_px[gap], snatch_bar.xy_px[gap], atol=2.0)
    assert np.allclose(fused.conf[gap], SHAFT_CONF)
    assert np.allclose(fused.conf[:55], 0.9)  # where a plate is seen, the plates still place the bar
    assert np.allclose(fused.xy_px[:55], snatch_bar.xy_px[:55], atol=0.5)
    assert fused.shaft_px is a.shaft_px


def test_fuse_puts_the_bar_on_the_shaft_where_neither_plates_nor_wrists_are_seen(snatch_bar, snatch_pose):
    """Someone walks in front: no plates, no lifter, but the shaft shows past them."""
    a, b = two_plates(snatch_bar)
    gap = slice(50, 95)  # the middle of the pull
    for pl in (a, b):
        pl.xy_px[gap], pl.conf[gap] = np.nan, 0.0
    pose = PoseTrack(snatch_pose.xy_px, snatch_pose.conf.copy())
    pose.conf[gap] = 0.0
    a.shaft_px = lines_through(snatch_bar.xy_px)
    a.shaft_px[70:75] = np.nan
    fused = fuse_with_hands([a, b], pose, fps=synth.FPS)
    shown = np.r_[50:70, 75:95]
    assert np.allclose(fused.conf[shown], SHAFT_CONF) and np.isfinite(fused.xy_px[shown]).all()
    assert np.abs(fused.xy_px[shown, 1] - snatch_bar.xy_px[shown, 1]).max() < 0.1 * R_BAR
    assert np.isnan(fused.xy_px[70:75]).all() and (fused.conf[70:75] == 0).all()  # nothing to go on: left empty
    for pl in (a, b):  # nothing after the gap to bridge it to: the line alone does not place the bar
        pl.xy_px[95:], pl.conf[95:] = np.nan, 0.0
    pose.conf[95:] = 0.0
    assert np.isnan(fuse_with_hands([a, b], pose, fps=synth.FPS).xy_px[52:]).all()  # the hands reach two frames in


def test_fuse_ignores_a_shaft_line_far_from_the_hands_and_frames_with_none(snatch_bar, snatch_pose):
    a, b = two_plates(snatch_bar)
    gap = slice(60, 90)
    for pl in (a, b):
        pl.xy_px[gap], pl.conf[gap] = np.nan, 0.0
    plain = fuse_with_hands([a, b], snatch_pose, fps=synth.FPS)
    a.shaft_px = lines_through(snatch_bar.xy_px + np.array([0.0, 8 * R_BAR]))  # some other bar, eight radii lower
    a.shaft_px[70:80] = np.nan
    fused = fuse_with_hands([a, b], snatch_pose, fps=synth.FPS)
    assert np.allclose(fused.xy_px, plain.xy_px) and np.allclose(fused.conf[gap], 0.35)


class ShaftDetector:
    """A detector with a shaft map: one plate box per frame and a level bar 30 px under it."""

    def __init__(self, centres):
        self.centres, self.i, self.asked = centres, -1, []

    def __call__(self, frame):
        self.i += 1
        x, y = self.centres[self.i]
        return np.array([[x, y, 90.0, 90.0, 0.9]], dtype=np.float32)

    def shaft(self, near, reach):
        self.asked.append((near, reach))
        x, y = self.centres[self.i]
        return None if self.i % 5 == 0 else np.array([x, y + 30.0, 1.0, 0.0, 0.8])


def test_track_plates_keeps_the_shaft_line_of_every_frame():
    centres = [(200.0, 300.0 - 4 * i) for i in range(30)]
    det = ShaftDetector(centres)
    frames = [np.zeros((480, 400, 3), np.uint8)] * 30
    (track,) = track_plates(frames, None, 480, detector=det)
    assert track.shaft_px is not None and track.shaft_px.shape == (30, 5)
    assert np.isnan(track.shaft_px[::5]).all() and np.isfinite(track.shaft_px[1:5]).all()
    assert np.allclose(track.shaft_px[3, :2], (200.0, 300.0 - 12 + 30))
    assert det.asked[0] == (None, None)  # no pose: nothing to look near

    (plain,) = track_plates(frames, None, 480, detector=lambda f: np.array([[200.0, 300.0, 90.0, 90.0, 0.9]], np.float32))
    assert plain.shaft_px is None  # a detector without a shaft map
    assert isinstance(plain, BarTrack) and B.SHAFT_CONF == SHAFT_CONF
