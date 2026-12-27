"""The scale from the lifter's height, moved from where they stand to where they lift."""

import numpy as np
import pytest

from oly_coach import report
from oly_coach import scale as scales
from oly_coach.analysis import analyse
from oly_coach.camera import Camera
from oly_coach.trackers.barbell import stature_px
from oly_coach.types import BarTrack, PoseTrack

from . import synth
from .synth import FPS, SCALE, STATURE

FLOOR_Y = 900.0 + 0.225 / SCALE  # synth's bar starts at y = 900 with its plates on the floor
WAIT = int(6 * FPS)


def level(up: float = 1.0, **tilt: float) -> Camera:
    """A camera `up` metres above the floor, for the distance synth's lifter is at."""
    return Camera(1080.0, 2 * (FLOOR_Y - up / SCALE), **tilt)


def waits_nearer(nearer: float, camera: Camera, bar: BarTrack | None = None) -> tuple[BarTrack, PoseTrack, np.ndarray]:
    """A snatch, after which the lifter stands waiting where they look `nearer` times as large; and which frames are the lift.

    Seen by a level camera, what is at one distance grows about the middle of the picture as it comes nearer.
    """
    bar = bar or synth.snatch()[0]
    pose = synth.pose_for_pull(bar)
    n, middle = len(bar), np.array([camera.width / 2, camera.height / 2])
    still = np.repeat(middle + nearer * (pose.xy_px[-1:] - middle), WAIT, axis=0)
    down = np.repeat(bar.xy_px[:1], WAIT, axis=0)
    long = BarTrack(np.concatenate([bar.xy_px, down]), np.full(n + WAIT, synth.R_PX), np.ones(n + WAIT), at_lifter=True)
    return long, PoseTrack(np.concatenate([pose.xy_px, still]), np.concatenate([pose.conf, pose.conf[-1:].repeat(WAIT, 0)])), np.arange(n + WAIT) < n


def height_of(pose: PoseTrack) -> float:
    """What the lifter's height has to be given as for the scale at the lift to come out as synth's."""
    return stature_px(pose) * SCALE


def test_the_standing_height_is_moved_to_where_the_lift_is():
    cam = level()
    _, here, _ = waits_nearer(1.0, cam)
    assert stature_px(waits_nearer(1.06, cam)[1]) == pytest.approx(1.06 * stature_px(here), rel=0.01)  # read where they wait
    for nearer in (1.06, 0.95):
        _, pose, lifting = waits_nearer(nearer, cam)
        px, why = scales.stature_at_the_lift(pose, lifting, cam, stature_px(pose))
        assert px == pytest.approx(stature_px(here), rel=0.01) and why == ""
    # nobody moved: nothing changes
    assert scales.stature_at_the_lift(here, np.arange(len(here)) < 200, cam, stature_px(here))[0] == pytest.approx(stature_px(here), rel=0.005)


def test_what_it_needs_and_what_is_said_when_that_is_missing():
    cam = level()
    _, pose, lifting = waits_nearer(1.06, cam)
    px = stature_px(pose)

    def why(pose=pose, lifting=lifting, camera=cam, px=px):
        got, reason = scales.stature_at_the_lift(pose, lifting, camera, px)
        assert got is None
        return reason

    assert "too few uprights" in why(camera=None)
    assert "tilted by 9°" in why(camera=level(pitch=-9.0)) and "tilted by 6°" in why(camera=level(roll=6.0))
    assert scales.stature_at_the_lift(pose, lifting, level(pitch=-3.0, roll=2.0), px)[0]  # near enough
    assert why(lifting=np.zeros(len(pose), bool)) == "no lift was found"
    assert why(camera=level(0.3)) == "the camera was too low"
    hidden = PoseTrack(pose.xy_px, pose.conf.copy())
    hidden.conf[lifting, synth.KP["l_ankle"]] = 0.0
    assert "not both seen" in why(pose=hidden)
    assert "farther than is likely" in why(px=0.8 * px)


def test_bar_and_body_are_measured_with_the_scale_at_the_lift():
    cam = level()
    bar, pose, _ = waits_nearer(1.06, cam)
    kw = {"lift": "snatch", "height_m": height_of(pose) / 1.06}
    plain = analyse(bar, FPS, pose, **kw)  # nothing known about the camera: as it was before
    moved = analyse(bar, FPS, pose, **kw, camera=cam)
    assert plain.bar.m_per_px == pytest.approx(SCALE / 1.06, rel=0.001) and plain.height_m_per_px is None
    assert moved.bar.m_per_px == moved.analysis.m_per_px == pytest.approx(SCALE, rel=0.01)
    assert moved.height_m_per_px == pytest.approx(plain.bar.m_per_px) and moved.plate_m_per_px == pytest.approx(SCALE)
    a, b = plain.analysis.reps[0], moved.analysis.reps[0]
    assert a.events == b.events  # the lifts are found first
    grew = moved.bar.m_per_px / plain.bar.m_per_px
    for name in ("peak_velocity_mps", "peak_height_m", "drop_to_catch_m"):
        assert b.metrics[name] / a.metrics[name] == pytest.approx(grew, rel=1e-6)
    assert b.metrics["peak_height_m"] == pytest.approx(1.25, rel=0.015)
    # the path that is drawn is on the same scale
    assert max(b.path["height_m"]) / max(a.path["height_m"]) == pytest.approx(grew, rel=0.002)


def test_a_bar_followed_at_the_plates_distance_or_no_height_keeps_the_plates_scale():
    cam = level()
    bar, pose, _ = waits_nearer(1.06, cam)
    for res in (analyse(bar, FPS, pose, lift="snatch", camera=cam),
                analyse(BarTrack(bar.xy_px, bar.radius_px, bar.conf), FPS, pose, lift="snatch", height_m=STATURE, camera=cam),
                analyse(bar, FPS, None, lift="snatch", height_m=STATURE, camera=cam)):
        d = report.to_dict(res)
        assert res.bar.m_per_px == pytest.approx(SCALE) and d["scale_source"] == "plate"
        assert d["plate_m_per_px"] is None and d["height_m_per_px"] is None and d["scale_why"] == ""
        assert "mm per pixel (from the 450 mm plate)" in report.to_markdown(res)


def test_the_report_says_which_scale_was_used_and_why_not_the_better_one():
    cam = level()
    bar, pose, _ = waits_nearer(1.06, cam)
    res = analyse(bar, FPS, pose, lift="snatch", height_m=1.75, camera=cam)
    d, text = report.to_dict(res), report.to_markdown(res)
    assert d["scale_source"] == "height_at_lift" and d["scale_why"] == ""
    assert d["plate_m_per_px"] == pytest.approx(SCALE) and d["height_m_per_px"] == pytest.approx(d["m_per_px"] / 1.06, rel=0.01)
    assert f"(from the lifter's height, where they lift; where they stand it is {1000 * d['height_m_per_px']:.2f}, and the 450 mm plate alone gives 4.50)" in text

    res = analyse(bar, FPS, pose, lift="snatch", height_m=1.75, camera=level(pitch=-12.0))
    d, text = report.to_dict(res), report.to_markdown(res)
    assert d["scale_source"] == "height" and d["height_m_per_px"] is None and "tilted by 12°" in d["scale_why"]
    assert "not moved to where they lift: the camera was tilted by 12°; the 450 mm plate alone gives 4.50)" in text
