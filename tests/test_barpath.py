"""Forward bar travel from an oblique camera, against lifts whose path in space is known."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from oly_coach import barpath
from oly_coach.analysis import HORIZONTAL, analyse
from oly_coach.camera import Camera
from oly_coach.trackers.barbell import fuse, without_sleeve
from oly_coach.types import BarTrack

from . import synth
from .synth import codes

FPS = synth.FPS
VIEWS = [(near, facing) for near in (1, -1) for facing in (1, -1)]  # from in front and behind, either way round
BAR = synth.pull(sweep=0.06, top_x=0.03, catch_x=-0.05)
T = synth.times(BAR)
IN_THE_AIR = np.clip((T - 1.25) / 0.2, 0, 1)  # from peak bar speed to the top of the pull


def analysed(angle=40.0, near=1, facing=1, *, step=0.0, bar=BAR, lift="snatch", camera: Camera | str | None = "true", **kw):
    """The analysis of `bar` filmed from `angle` off side-on. `camera`: "true", None, or what it is taken to be."""
    pose = synth.pose_for_pull(bar, feet_dx=step * IN_THE_AIR) if "snatch" in lift or "clean" in lift else synth.pose_for_rack(bar)
    plates, pose, cam = synth.filmed(bar, pose, angle, near, facing, **kw)
    if angle < 10:  # one plate hides the other
        plates = [max(plates, key=lambda p: float(np.median(p.radius_px)))]
    return analyse(fuse(plates, pose, FPS), FPS, pose, lift=lift, height_m=synth.STATURE, camera=cam if camera == "true" else camera)


def error(res, bar=BAR) -> np.ndarray:
    """(M,) metres the recovered path is off, from lift-off to the catch."""
    ev, path = res.analysis.reps[0].events, res.analysis.reps[0].path
    truth, _ = synth.metric(bar)
    at = np.concatenate([np.linspace(ev[a], ev[b], barpath.POINTS, endpoint=False) for a, b in pairwise(path["phases"])])
    inside = at <= ev["catch"]
    return np.array(path["forward_m"][: len(at)])[inside] - np.interp(at[inside], np.arange(len(truth)), truth - truth[ev["liftoff"]])


# --------------------------------------------------------------------- how accurate it is


@pytest.mark.parametrize("near, facing", VIEWS)
@pytest.mark.parametrize("angle", [0, 20, 40, 55])
def test_forward_path_without_noise(angle, near, facing):
    """Within a centimetre from any angle, also with the lifter off the middle of a tilted picture."""
    res = analysed(angle, near, facing, roll=3.0, pitch=-2.0, off_centre=0.15)
    assert np.abs(error(res)).max() < 0.01
    m = res.analysis.reps[0].metrics
    assert m["rearward_sweep_m"] == pytest.approx(0.06, abs=0.008)
    assert m["net_horizontal_m"] == pytest.approx(-0.05, abs=0.008)


# (angle, root mean square error over ten lifts that is allowed, metres)
WITH_NOISE = [(0, 0.008), (20, 0.010), (40, 0.014), (55, 0.022)]


@pytest.mark.parametrize("angle, allowed", WITH_NOISE)
def test_forward_path_with_the_noise_of_real_tracks(angle, allowed):
    """Plates 3 px and feet 2.4 px off, the sleeve in the near plate's box low down, the lifter landing 4 cm to one
    side, and the roll known to 0.3 degrees."""
    rng, errors, over = np.random.default_rng(0), [], 0
    for seed in range(10):
        near, facing = VIEWS[seed % 4]
        cam = Camera(1080, 1920, 2.5 + rng.normal(0, 0.3), -2.0 + rng.normal(0, 0.5))
        res = analysed(angle, near, facing, step=0.05, side=(-0.04 if angle else 0.0) * IN_THE_AIR, camera=cam, roll=2.5, pitch=-2.0,
                       noise_px=3.0, sleeve=angle > 10, seed=seed)
        e = error(res)
        errors.append(e)
        over += np.abs(e).max() > res.analysis.horizontal["margin_overhead_m"]
    assert np.sqrt(np.mean(np.concatenate(errors) ** 2)) < allowed
    assert over <= 2, "the margin that is stated covers the worst moment of most lifts"


@pytest.mark.parametrize("near, facing", VIEWS)
def test_a_rolled_camera_is_the_largest_error(near, facing):
    """Uncorrected, 3 degrees of roll is 8 cm at the catch; the stated margin says as much."""
    blind = analysed(40, near, facing, roll=3.0, camera=None)
    assert abs(blind.analysis.reps[0].metrics["net_horizontal_m"] + 0.05) > 0.06
    assert blind.analysis.horizontal["camera_roll_deg"] is None
    assert blind.analysis.horizontal["margin_overhead_m"] > 0.07


@pytest.mark.parametrize("near, facing", VIEWS)
def test_the_lifter_landing_to_one_side_is_not_forward_travel(near, facing):
    res = analysed(45, near, facing, step=0.05, side=0.06 * IN_THE_AIR)
    m = res.analysis.reps[0].metrics
    assert m["net_horizontal_m"] == pytest.approx(-0.05, abs=0.01)
    assert m["foot_displacement_m"] == pytest.approx(0.05, abs=0.01)
    assert m["foot_sideways_m"] == pytest.approx(0.06 * facing, abs=0.01)  # the nearer plate is on the right of one facing right


@pytest.mark.parametrize("near, facing", VIEWS)
def test_sleeve_in_the_near_plates_box(near, facing, monkeypatch):
    res = analysed(40, near, facing, sleeve=True)
    assert np.abs(error(res)).max() < 0.012
    monkeypatch.setattr("oly_coach.trackers.barbell.without_sleeve", lambda plates: plates)
    assert np.abs(error(analysed(40, near, facing, sleeve=True))).max() > 0.03


def test_without_sleeve_leaves_clean_boxes_alone():
    plates, _, _ = synth.filmed(BAR, synth.pose_for_pull(BAR), 40.0)
    for before, after in zip(plates, without_sleeve(plates)):
        assert np.allclose(before.xy_px, after.xy_px, atol=4.0)  # px; the plate's size changes a little with its distance
    assert without_sleeve(plates[:1]) == plates[:1]
    bare = [BarTrack(p.xy_px, p.radius_px, p.conf) for p in plates]  # nothing known about the boxes' shape
    assert without_sleeve(bare) is bare


def test_without_sleeve_uses_the_outer_edge_of_a_half_hidden_far_plate():
    plates, _, _ = synth.filmed(BAR, synth.pose_for_pull(BAR), 40.0, near=1)
    far = plates[0]  # the nearer one is on the right
    hidden = slice(40, 60)
    truth = far.xy_px.copy()
    assert far.aspect is not None
    cut = 0.3 * far.radius_px[hidden]
    far.aspect[hidden] -= 0.3
    far.xy_px[hidden, 0] -= cut  # the lifter covers its inner side
    assert np.allclose(without_sleeve(plates)[0].xy_px, truth, atol=4.0)


@pytest.mark.parametrize("near, facing", VIEWS)
@pytest.mark.parametrize("turn", [-8.0, 8.0])
def test_turn_of_the_bar(turn, near, facing):
    """Told apart from forward travel, and the right way round whichever side it is filmed from."""
    res = analysed(38, near, facing, turn=turn * IN_THE_AIR)
    rep = res.analysis.reps[0]
    assert rep.metrics["bar_turn_deg"] == pytest.approx(turn, abs=2.0)
    said = next(f for f in rep.findings if f.code == "bar_turn")
    assert said.severity == "info" and f"your {'right' if turn > 0 else 'left'} hand" in said.message
    assert np.abs(error(res)).max() < 0.025  # the angle is taken for the whole lift, most of it after the turn


def test_a_bar_that_does_not_turn_is_not_said_to():
    res = analysed(40, noise_px=3.0)
    assert "bar_turn" not in codes(res.analysis.reps[0]) and abs(res.analysis.reps[0].metrics["bar_turn_deg"]) < 5
    assert "bar_turn_deg" not in analysed(20).analysis.reps[0].metrics  # too near side-on to tell


# --------------------------------------------------------------------- what is said about it


def test_oblique_findings_say_they_are_approximate():
    res = analysed(40, bar=synth.pull(sweep=0.08, top_x=0.10, catch_x=0.09))
    rep = res.analysis.reps[0]
    found = codes(rep)
    assert found["bar_sweep"] == "good" and found["bar_loop_forward"] == "fault" and found["caught_forward"] == "fault"
    assert "trajectory_type" not in found  # a matter of 1.5 cm
    for f in rep.findings:
        assert ("Approximate: ±" in f.message) == (f.code in HORIZONTAL), f.code
    assert res.analysis.horizontal["quality"] == "approximate"
    assert any(n.startswith("Filmed about 4") and "too close to call" in n for n in res.analysis.notes)


def test_a_value_near_its_threshold_is_too_close_to_call():
    bar = synth.pull(sweep=0.03, top_x=0.0, catch_x=0.03)
    side_on = codes(analysed(0, bar=bar).analysis.reps[0])
    assert side_on["bar_sweep"] == "good" and side_on["caught_forward"] == "fault"
    rep = analysed(40, bar=bar).analysis.reps[0]
    for code in ("bar_sweep", "caught_forward"):
        f = next(f for f in rep.findings if f.code == code)
        assert f.severity == "info" and "too close to call" in f.message


def test_feet_from_an_angle():
    assert codes(analysed(40, step=0.12).analysis.reps[0])["jump_forward"] == "warn"
    close = next(f for f in analysed(40, step=0.08).analysis.reps[0].findings if f.code == "jump_forward")
    assert close.severity == "info" and "too close to call" in close.message
    assert "jump_forward" not in codes(analysed(40, step=0.12, camera=None).analysis.reps[0])


@pytest.mark.parametrize("what, kw", [("angle", {"angle": 60}), ("one plate", {}), ("plates unseen", {})])
def test_when_forward_travel_is_left_out(what, kw):
    plates, pose, cam = synth.filmed(BAR, synth.pose_for_pull(BAR), kw.get("angle", 40.0))
    if what == "one plate":
        plates = plates[1:]
    if what == "plates unseen":
        for p in plates:
            p.xy_px[45:120], p.conf[45:120] = np.nan, 0.0
    res = analyse(fuse(plates, pose, FPS), FPS, pose, lift="snatch", height_m=synth.STATURE, camera=cam)
    assert res.analysis.horizontal["quality"] == "left_out" and res.analysis.horizontal["why"]
    found = codes(res.analysis.reps[0])
    assert not found.keys() & HORIZONTAL and "path_deviation" not in {f.code for f in res.analysis.reps[0].findings}
    assert found, "vertical findings are kept"
    assert any("cannot be measured reliably" in n for n in res.analysis.notes) and not res.analysis.consistency


def test_the_margin_grows_with_the_angle_and_the_height():
    k = analysed(20).bar
    tight, wide = (barpath.Horizontal(replace(k, view_aspect=float(np.cos(np.radians(a)))), "approximate", "") for a in (20, 50))
    assert tight.margin(0.5) < wide.margin(0.5) < wide.margin(1.2) < wide.margin(1.2, landed=True)
    assert barpath.Horizontal(replace(k, camera=None), "approximate", "").margin(1.2) > 2 * tight.margin(1.2)


# --------------------------------------------------------------------- the path and the set


def test_exported_path():
    res = analysed(40)
    rep = res.analysis.reps[0]
    p = rep.path
    assert p["phases"] == ["liftoff", "peak_velocity", "peak_height", "catch", "recovery_end"] and p["quality"] == "approximate"
    n = p["points_per_phase"]
    assert len(p["forward_m"]) == len(p["height_m"]) == 4 * n + 1
    assert p["forward_m"][0] == p["height_m"][0] == 0
    assert p["height_m"][2 * n] == pytest.approx(rep.metrics["peak_height_m"], abs=1e-3)
    assert p["forward_m"][3 * n] == pytest.approx(rep.metrics["net_horizontal_m"], abs=1e-3)


def test_deviation_says_where():
    m = analysed(40).analysis.reps[0].metrics
    assert m["path_max_backward_m"] == pytest.approx(0.06, abs=0.01) and m["path_max_backward_height_m"] == pytest.approx(0.45, abs=0.15)
    assert m["path_max_forward_m"] == pytest.approx(0.03, abs=0.01) and m["path_max_forward_height_m"] > 0.8


def test_consistency_across_reps():
    one = synth.pull(sweep=0.06, top_x=0.03, catch_x=-0.05)
    same = analyse(synth.repeat_from_floor(one, 3), FPS, lift="snatch").analysis
    assert same.consistency["reps"] == 3
    assert same.consistency["path_spread_m"] < 0.003 and same.consistency["catch_spread_m"] < 0.003
    assert any(n.startswith("Bar path across the 3 reps") for n in same.notes)
    x, y = zip(*(synth.metric(synth.repeat_from_floor(synth.pull(sweep=0.06, top_x=top, catch_x=c), 1)) for top, c in ((0.0, -0.10), (0.04, -0.05), (0.08, 0.0))))
    mixed = analyse(synth.to_track(np.concatenate(x), np.concatenate(y)), FPS, lift="snatch").analysis
    assert mixed.consistency["catch_spread_m"] == pytest.approx(0.05, abs=0.01)
    assert mixed.consistency["path_spread_max_height_m"] > 0.6 and mixed.consistency["path_spread_max_m"] > 0.03
    assert analyse(synth.repeat_from_floor(one, 2), FPS, lift="snatch").analysis.consistency == {}


def test_consistency_says_what_was_compared():
    one = synth.clean_and_jerk()
    both = analyse(synth.repeat_from_floor(one, 3), FPS, lift="clean_and_jerk").analysis
    assert both.consistency["of"] == "cleans" and any(n.startswith("Bar path across the 3 cleans: ") for n in both.notes)
    cleans = analyse(synth.repeat_from_floor(synth.clean(), 3), FPS, lift="clean").analysis
    assert cleans.consistency["of"] == "reps" and any(n.startswith("Bar path across the 3 reps: ") for n in cleans.notes)
    first, *rest = both.reps  # one clean and three jerks
    jerks = [first, *(replace(r, events={n: f for n, f in r.events.items() if n.startswith("jerk")}) for r in rest)]
    k = analyse(synth.repeat_from_floor(one, 3), FPS, lift="clean_and_jerk").bar
    assert barpath.consistency(jerks, [k] * 3)["of"] == "jerks"


@pytest.mark.parametrize("near, facing", VIEWS)
def test_squat_drift_over_the_feet(near, facing):
    bar = synth.squats(reps=3, drift=0.10)
    res = analysed(40, near, facing, bar=bar, lift="back_squat", start_height=1.40, roll=2.0)
    rep = res.analysis.reps[0]
    m = rep.metrics
    assert m["bar_ahead_of_midfoot_bottom_m"] - m["bar_ahead_of_midfoot_top_m"] == pytest.approx(0.10, abs=0.015)
    assert codes(rep)["bar_over_foot"] == "info"
    assert "forward over the feet" in next(f.message for f in rep.findings if f.code == "bar_over_foot")
    assert res.analysis.consistency["reps"] == 3


@pytest.mark.parametrize("near, facing", VIEWS)
def test_jerk_dip_forward_from_an_angle(near, facing):
    bar = synth.jerks(reps=3, forward=0.12)
    truth = analyse(bar, FPS, lift="jerk").analysis.reps[0].metrics["jerk_dip_forward_m"]  # by the time of peak speed
    res = analysed(40, near, facing, bar=bar, lift="jerk", start_height=1.40, roll=-2.0)
    for rep in res.analysis.reps:
        assert rep.metrics["jerk_dip_forward_m"] == pytest.approx(truth, abs=0.01)
        assert codes(rep)["jerk_dip_forward"] == "warn"
        assert rep.path["phases"][0] == "jerk_dip_start"
