from itertools import pairwise

import numpy as np
import pytest

from oly_coach import segment
from oly_coach.analysis import analyse
from oly_coach.trackers.barbell import fuse
from oly_coach.types import KP, BarTrack, PoseTrack

from . import synth

FPS = synth.FPS

PULL_EVENTS = ["liftoff", "peak_velocity", "peak_height", "catch", "recovery_end"]
JERK_EVENTS = ["jerk_dip_start", "jerk_dip_bottom", "jerk_peak_velocity", "jerk_peak_height", "jerk_catch", "jerk_end"]


def in_order(events: dict, names: list[str], strict: bool = True) -> bool:
    frames = [events[n] for n in names]
    return all(a < b if strict else a <= b for a, b in pairwise(frames))


def wiggle(amplitude: float = 0.08, seconds: float = 6.0):
    """Someone adjusting their grip: the bar moves a few centimetres and goes nowhere."""
    t = np.arange(0, seconds, 1 / FPS)
    return synth.to_track(0.02 * np.sin(1.3 * t), amplitude * np.sin(2 * np.pi * 0.4 * t), origin=(400.0, 600.0))


# ------------------------------------------------------------------- squats


@pytest.mark.parametrize("reps", [1, 2, 3, 5])
def test_squat_reps_count_and_event_order(reps):
    k = synth.kin(synth.squats(reps=reps))
    found = segment.squat_reps(k)
    assert len(found) == reps
    for r in found:
        assert in_order(r.events, ["descent_start", "bottom", "peak_velocity", "ascent_end"])
        assert (r.start, r.end) == (r.events["descent_start"], r.events["ascent_end"])
        assert k.y[r.events["bottom"]] == pytest.approx(-0.55, abs=0.01)
        assert k.vy[r.events["peak_velocity"]] > 0.5
    assert all(a.end < b.start for a, b in pairwise(found))


def test_squat_events_match_the_generator_timing():
    r = segment.squat_reps(synth.kin(synth.squats(reps=1)))[0]
    assert r.events["descent_start"] / FPS == pytest.approx(1.0, abs=0.1)
    assert r.events["bottom"] / FPS == pytest.approx(2.2, abs=0.05)
    assert r.events["ascent_end"] / FPS == pytest.approx(3.2, abs=0.1)


@pytest.mark.parametrize("pause", [0.5, 1.5, 3.0])
def test_squat_with_a_pause_at_the_bottom(pause):
    k = synth.kin(synth.squats(reps=2, pause=pause))
    found = segment.squat_reps(k)
    assert len(found) == 2
    for i, r in enumerate(found):
        t0 = 1.0 + i * (3.0 + pause)
        assert in_order(r.events, ["descent_start", "bottom", "peak_velocity", "ascent_end"])
        assert r.events["descent_start"] / FPS == pytest.approx(t0, abs=0.1)
        # the bottom is somewhere in the pause, and the way up is after it
        assert t0 + 1.2 - 0.05 <= r.events["bottom"] / FPS <= t0 + 1.2 + pause + 0.05
        assert r.events["peak_velocity"] / FPS > t0 + 1.2 + pause
        assert r.events["ascent_end"] / FPS == pytest.approx(t0 + 2.2 + pause, abs=0.1)


@pytest.mark.parametrize("depth, expected", [(0.10, 0), (0.20, 0), (0.30, 2), (0.70, 2)])
def test_squat_reps_need_enough_depth(depth, expected):
    assert len(segment.squat_reps(synth.kin(synth.squats(reps=2, depth=depth)))) == expected


def test_squat_min_depth_is_adjustable():
    k = synth.kin(synth.squats(reps=2, depth=0.20))
    assert len(segment.squat_reps(k, min_depth_m=0.15)) == 2


def test_squat_cut_off_before_standing_up_is_not_a_rep():
    bar = synth.squats(reps=1)
    stop = int(2.3 * FPS)  # just past the bottom
    cut = synth.to_track(*(v[:stop] for v in synth.metric(bar)), origin=(400.0, 300.0))
    assert segment.squat_reps(synth.kin(cut)) == []


def test_pulls_and_wiggles_are_not_squats():
    assert segment.squat_reps(synth.kin(synth.snatch()[0])) == []
    assert segment.squat_reps(synth.kin(wiggle())) == []


# ------------------------------------------------------ lifts from the floor


def test_pull_events_without_pose(snatch_bar):
    k = synth.kin(snatch_bar)
    (r,) = segment.pull_reps(k)
    assert set(r.events) == set(PULL_EVENTS)
    assert in_order(r.events, PULL_EVENTS)
    assert r.start == r.events["liftoff"] and r.end == r.events["recovery_end"]
    assert r.events["liftoff"] / FPS == pytest.approx(0.5, abs=0.1)
    assert r.events["peak_height"] / FPS == pytest.approx(1.45, abs=0.05)
    assert r.events["catch"] / FPS == pytest.approx(1.80, abs=0.12)  # anywhere in the 0.2 s the bar sits at the bottom
    assert r.events["recovery_end"] / FPS == pytest.approx(2.8, abs=0.1)
    assert k.y[r.events["peak_height"]] == pytest.approx(1.25, abs=0.01)


def test_pull_events_with_pose_match_those_without(snatch_bar, snatch_pose):
    k = synth.kin(snatch_bar, snatch_pose)
    (with_pose,) = segment.pull_reps(k, pose=snatch_pose)
    (without,) = segment.pull_reps(k)
    assert in_order(with_pose.events, PULL_EVENTS)
    for name in PULL_EVENTS:
        assert abs(with_pose.events[name] - without.events[name]) <= 3, name


@pytest.mark.parametrize("use_pose", [False, True])
@pytest.mark.parametrize("reps", [1, 2, 4])
def test_pull_reps_count(reps, use_pose):
    bar = synth.repeat_from_floor(synth.snatch()[0], reps)
    pose = synth.pose_for_pull(bar) if use_pose else None
    found = segment.pull_reps(synth.kin(bar, pose), pose=pose)
    assert len(found) == reps
    assert all(in_order(r.events, PULL_EVENTS) for r in found)
    assert all(a.end < b.start for a, b in pairwise(found))


@pytest.mark.parametrize("facing", [1, -1])
def test_pull_reps_with_pose_facing_either_way(facing):
    bar = synth.pull(facing=facing)
    pose = synth.pose_for_pull(bar, facing=facing)
    k = synth.kin(bar, pose)
    assert k.facing == facing
    assert len(segment.pull_reps(k, pose=pose)) == 1


def test_pull_reps_with_pose_ignore_wrist_dropouts(snatch_bar):
    pose = synth.pose_for_pull(snatch_bar)
    pose.conf[60:68, [synth.KP["l_wrist"], synth.KP["r_wrist"]]] = 0.0  # a blurred frame or eight mid-pull
    assert len(segment.pull_reps(synth.kin(snatch_bar, pose), pose=pose)) == 1


@pytest.mark.parametrize("peak, expected", [(0.30, 0), (0.50, 0), (0.80, 1)])
def test_pull_reps_need_enough_rise(peak, expected):
    """A deadlift-height movement (bar to mid-thigh) is not a snatch or clean."""
    bar = synth.pull(peak=peak, drop=0.0, finish=peak)
    assert len(segment.pull_reps(synth.kin(bar))) == expected


def test_pull_reps_ignore_small_bar_movements():
    assert segment.pull_reps(synth.kin(wiggle())) == []
    assert segment.pull_reps(synth.kin(wiggle(amplitude=0.2))) == []


@pytest.mark.parametrize("rack", ["back", "front"])
def test_squats_are_not_pulls_with_pose(rack):
    bar = synth.squats(reps=3, depth=0.7)  # deep enough that the bar alone could pass for a pull
    pose = synth.pose_for_rack(bar, rack=rack)
    assert segment.pull_reps(synth.kin(bar, pose), pose=pose) == []


def test_shallow_squats_are_not_pulls_without_pose():
    assert segment.pull_reps(synth.kin(synth.squats(reps=3))) == []


def test_power_variant_caught_without_a_drop():
    """With no measurable drop the catch is the peak."""
    bar = synth.pull(peak=1.3, drop=0.0, finish=1.3)
    (r,) = segment.pull_reps(synth.kin(bar))
    assert r.events["catch"] == r.events["peak_height"]


@pytest.mark.parametrize("drop, caught_at_the_top", [(0.004, True), (0.03, False)])
def test_a_drop_of_less_than_a_centimetre_is_no_drop(drop, caught_at_the_top):
    """Under 1 cm the catch is the top of the pull. Over it, the low point that follows."""
    k = synth.kin(synth.pull(peak=1.3, drop=drop, finish=1.6))
    (r,) = segment.pull_reps(k)
    peak, catch = r.events["peak_height"], r.events["catch"]
    assert (catch == peak) == caught_at_the_top
    assert k.y[peak] - k.y[catch] == pytest.approx(0.0 if caught_at_the_top else drop, abs=0.003)


def test_floor_level_without_pose_is_the_lowest_sustained_height(snatch_bar):
    k = synth.kin(snatch_bar)
    assert segment.floor_level(k) == pytest.approx(0.0, abs=0.01)
    assert segment.floor_level(synth.kin(synth.squats())) == pytest.approx(-0.55, abs=0.02)


def test_floor_level_with_pose_uses_the_setup_position(snatch_bar, snatch_pose):
    k = synth.kin(snatch_bar, snatch_pose)
    assert segment.floor_level(k, snatch_pose) == pytest.approx(0.0, abs=0.01)


def drifting_set(shift_m: float, rest_s: float = 1.0):
    """Three snatches, each put down `shift_m` lower in the picture than the one before, with the lifter down there too."""
    bar = synth.repeat_from_floor(synth.snatch()[0], 3, rest_s=rest_s)
    pose = synth.pose_for_pull(bar)
    n = len(bar) // 3  # the lifter steps while the bar is overhead
    at = np.interp(np.arange(len(bar)), [0.45 * n, 0.6 * n, 1.45 * n, 1.6 * n], [0, 1, 1, 2]) * shift_m / synth.SCALE
    bar.xy_px[:, 1] += at
    pose.xy_px[:, :, 1] += at[:, None]
    return synth.kin(bar, pose), pose


@pytest.mark.parametrize("rest_s", [1.0, 0.05])
@pytest.mark.parametrize("shift_m", [-0.15, 0.0, 0.15])
def test_pull_reps_when_the_bar_is_put_down_nearer_or_farther_each_time(shift_m, rest_s):
    k, pose = drifting_set(shift_m, rest_s)
    found = segment.pull_reps(k, pose=pose)
    assert len(found) == 3
    level = segment.floor_levels(k, pose)
    for i, r in enumerate(found):
        assert level[r.events["liftoff"]] == pytest.approx(-i * shift_m, abs=0.03)


def test_floor_levels_leave_out_the_lifter_bending_down_away_from_the_bar():
    """At the end the lifter walks up to the camera: the hands go below the picture's floor, and the track with them."""
    k, pose = drifting_set(-0.1)
    end = slice(len(k.y) - 20, len(k.y))
    k.y[end] = -1.0
    level = segment.floor_levels(k, pose)
    assert isinstance(level, np.ndarray) and level.min() > -0.25
    assert len(segment.pull_reps(k, pose=pose)) == 3
    assert len(segment.pull_reps(k, pose=pose, floor=0.0)) < 3  # what one level for the clip makes of this set


def test_floor_levels_without_pose_or_low_hands_is_the_one_level(snatch_bar, snatch_pose):
    k = synth.kin(snatch_bar, snatch_pose)
    assert segment.floor_levels(k) == segment.floor_level(k)
    hidden = PoseTrack(snatch_pose.xy_px, snatch_pose.conf.copy())
    hidden.conf[:, [KP["l_wrist"], KP["r_wrist"]]] = 0.0
    assert segment.floor_levels(k, hidden) == segment.floor_level(k, hidden)


def test_hands_height_rel(snatch_bar, snatch_pose):
    h = segment.hands_height_rel(snatch_pose)
    assert h.shape == (len(snatch_bar),)
    # on the floor the bar centre is 22.5 cm up and the ankle 7 cm: (0.225 - 0.07) / 1.70
    assert h[0] == pytest.approx(0.155 / 1.70, abs=0.01)
    # overhead: 1.75 m above the start
    assert h[-1] == pytest.approx((1.75 + 0.155) / 1.70, abs=0.02)
    hidden = synth.pose_for_pull(snatch_bar)
    hidden.conf[100:160, [synth.KP["l_wrist"], synth.KP["r_wrist"]]] = 0.0
    assert np.isnan(segment.hands_height_rel(hidden)[110:150]).all()


# -------------------------------------------------------------------- jerks


def test_clean_and_jerk_has_jerk_events_in_order():
    k = synth.kin(synth.clean_and_jerk())
    (r,) = segment.pull_reps(k)
    assert in_order(r.events, PULL_EVENTS + JERK_EVENTS, strict=False)
    assert in_order(r.events, PULL_EVENTS) and in_order(r.events, JERK_EVENTS)
    assert r.end == r.events["jerk_end"]
    assert r.events["jerk_dip_start"] / FPS == pytest.approx(4.5, abs=0.1)
    assert r.events["jerk_dip_bottom"] / FPS == pytest.approx(4.85, abs=0.05)
    assert r.events["jerk_peak_height"] / FPS == pytest.approx(5.25, abs=0.05)
    assert r.events["jerk_end"] / FPS == pytest.approx(6.3, abs=0.1)
    assert k.y[r.events["jerk_dip_bottom"]] == pytest.approx(1.08, abs=0.01)


def test_clean_and_jerk_with_pose():
    bar = synth.clean_and_jerk()
    pose = synth.pose_for_pull(bar)
    (r,) = segment.pull_reps(synth.kin(bar, pose), pose=pose)
    assert in_order(r.events, PULL_EVENTS) and in_order(r.events, JERK_EVENTS)
    assert r.events["recovery_end"] <= r.events["jerk_dip_start"]


def test_with_jerk_false_stops_at_the_clean():
    (r,) = segment.pull_reps(synth.kin(synth.clean_and_jerk()), with_jerk=False)
    assert set(r.events) == set(PULL_EVENTS)
    assert r.end == r.events["recovery_end"]


@pytest.mark.parametrize("build", [lambda: synth.snatch()[0], synth.clean], ids=["snatch", "clean"])
def test_no_jerk_found_after_a_snatch_or_a_clean(build):
    (r,) = segment.pull_reps(synth.kin(build()))
    assert not any(name.startswith("jerk") for name in r.events)


def test_jerk_from_the_rack():
    k = synth.kin(synth.jerks())
    (r,) = segment.jerk_reps(k)
    assert set(r.events) == set(JERK_EVENTS)
    assert in_order(r.events, JERK_EVENTS)
    assert (r.start, r.end) == (r.events["jerk_dip_start"], r.events["jerk_end"])
    assert r.events["jerk_dip_start"] / FPS == pytest.approx(1.0, abs=0.1)
    assert r.events["jerk_dip_bottom"] / FPS == pytest.approx(1.35, abs=0.05)
    assert k.y[r.events["jerk_dip_bottom"]] == pytest.approx(-0.17, abs=0.01)
    assert k.y[r.events["jerk_end"]] == pytest.approx(0.60, abs=0.03)


@pytest.mark.parametrize("dip, found", [(0.02, 0), (0.08, 1), (0.17, 1), (0.30, 1), (0.50, 0)])
def test_jerk_dip_must_be_plausible(dip, found):
    """Under 4 cm is not a dip; over 40 cm is a squat."""
    assert len(segment.jerk_reps(synth.kin(synth.jerks(dip=dip)))) == found


def test_jerk_reps_ignore_small_bar_movements_and_squats():
    assert segment.jerk_reps(synth.kin(wiggle())) == []
    assert segment.jerk_reps(synth.kin(synth.squats(reps=2))) == []


@pytest.mark.parametrize("reps", [2, 3])
def test_several_jerks_from_the_rack(reps):
    found = segment.jerk_reps(synth.kin(synth.jerks(reps=reps)))
    assert len(found) == reps


# ----------------------------------------------------------- classification


CASES = {
    "snatch": (lambda: synth.snatch()[0], synth.pose_for_pull),
    "clean": (synth.clean, synth.pose_for_pull),
    "clean_and_jerk": (synth.clean_and_jerk, synth.pose_for_pull),
    "back_squat": (synth.squats, lambda b: synth.pose_for_rack(b, rack="back")),
    "front_squat": (synth.squats, lambda b: synth.pose_for_rack(b, rack="front")),
    "jerk": (synth.jerks, synth.pose_for_jerk),
    "push_press": (synth.push_presses, lambda b: synth.pose_for_rack(b, rack="front")),
}


@pytest.mark.parametrize("lift", list(CASES))
def test_classify_lift_with_pose(lift):
    build, build_pose = CASES[lift]
    bar = build()
    pose = build_pose(bar)
    got, reason = segment.classify_lift(synth.kin(bar, pose), pose)
    assert got == lift and reason


@pytest.mark.parametrize("lift", ["snatch", "clean", "clean_and_jerk", "back_squat", "jerk"])
def test_classify_lift_without_pose(lift):
    got, reason = segment.classify_lift(synth.kin(CASES[lift][0]()))
    assert got == lift and reason


def test_a_complex_that_opens_with_a_clean_alone_is_a_clean_and_jerk():
    (x1, y1), (x2, y2) = synth.metric(synth.repeat_from_floor(synth.clean(), 1)), synth.metric(synth.clean_and_jerk())
    bar = synth.to_track(np.concatenate([x1, x2]), np.concatenate([y1, y2]))
    pose = synth.pose_for_pull(bar)
    k = synth.kin(bar, pose)
    assert ["jerk_end" in r.events for r in segment.pull_reps(k, pose=pose)] == [False, True]
    assert segment.classify_lift(k, pose)[0] == "clean_and_jerk"


def test_push_press_without_pose_falls_back_to_jerk():
    got, reason = segment.classify_lift(synth.kin(synth.push_presses()))
    assert got == "jerk" and "a push press cannot be told from a jerk" in reason


def test_a_jerk_is_caught_on_bent_knees_and_a_push_press_is_not():
    for build, build_pose, pressed in ((synth.jerks, synth.pose_for_jerk, False),
                                       (synth.push_presses, lambda b: synth.pose_for_rack(b, rack="front"), True)):
        bar = build(reps=3)
        pose = build_pose(bar)
        reps = segment.jerk_reps(synth.kin(bar, pose), pose)
        assert len(reps) == 3 and segment.pressed_out(pose, reps) is pressed
        blind = PoseTrack(pose.xy_px, pose.conf.copy())
        blind.conf[:, [KP["l_knee"], KP["r_knee"]]] = 0.0
        assert segment.pressed_out(blind, reps) is None  # knees never seen
    assert segment.pressed_out(pose, []) is None


def test_front_squat_without_pose_falls_back_to_back_squat():
    got, reason = segment.classify_lift(synth.kin(synth.squats()))
    assert got == "back_squat" and "no pose" in reason


@pytest.mark.parametrize("facing", [1, -1])
@pytest.mark.parametrize("rack", ["back", "front"])
def test_classify_squat_facing_either_way(rack, facing):
    x, y = synth.metric(synth.squats())
    bar = synth.to_track(x, y, facing=facing, origin=(400.0, 300.0))
    pose = synth.pose_for_rack(bar, facing=facing, rack=rack)
    assert segment.classify_lift(synth.kin(bar, pose), pose)[0] == f"{rack}_squat"


@pytest.mark.parametrize("facing", [1, -1])
@pytest.mark.parametrize("lift", ["snatch", "clean"])
def test_classify_pull_facing_either_way(lift, facing):
    bar = synth.pull(facing=facing) if lift == "snatch" else synth.clean(facing=facing)
    pose = synth.pose_for_pull(bar, facing=facing)
    assert segment.classify_lift(synth.kin(bar, pose), pose)[0] == lift


@pytest.mark.parametrize("use_pose", [False, True])
def test_deep_squat_is_not_classified_as_a_pull(use_pose):
    """The bar travels more than 60 cm, but the lift starts standing, not at the floor."""
    bar = synth.squats(reps=2, depth=0.7)
    pose = synth.pose_for_rack(bar) if use_pose else None
    assert segment.classify_lift(synth.kin(bar, pose), pose)[0] == "back_squat"


@pytest.mark.parametrize("use_pose", [False, True])
def test_multi_rep_snatch_is_still_a_snatch(use_pose):
    bar = synth.repeat_from_floor(synth.snatch()[0], 3)
    pose = synth.pose_for_pull(bar) if use_pose else None
    assert segment.classify_lift(synth.kin(bar, pose), pose)[0] == "snatch"


def test_small_bar_movements_are_not_identified():
    got, reason = segment.classify_lift(synth.kin(wiggle()))
    assert got == "back_squat" and "could not identify" in reason


def test_snatch_vs_clean_uses_the_wrists_when_pose_is_available():
    """Same bar path; what differs is whether the hands end above the head."""
    bar = synth.pull(peak=1.0, drop=0.15, finish=1.30)
    tall = synth.pose_for_pull(bar)  # 1.70 m lifter: 1.30 m above the start is only chin height
    short = synth.pose_for_pull(bar, body_scale=0.8)
    assert segment.classify_lift(synth.kin(bar, tall), tall)[0] == "clean"
    assert segment.classify_lift(synth.kin(bar, short), short)[0] == "snatch"


# ------------------------------------------------- edge cases and fallbacks


def test_no_jerk_is_looked_for_when_the_clip_ends_right_after_the_clean():
    x, y = synth.metric(synth.clean_and_jerk())
    stop = int(3.0 * FPS)  # 0.2 s after the lifter stands up with the clean
    (r,) = segment.pull_reps(synth.kin(synth.to_track(x[:stop], y[:stop])))
    assert set(r.events) == set(PULL_EVENTS)


def test_push_press_has_no_drop_so_the_catch_is_the_peak():
    """Driven straight to lockout: the bar never comes back down after the drive."""
    t = np.arange(0, 4.0, 1 / FPS)
    y = synth._curve([(0, 0), (1.0, 0), (1.35, -0.17), (1.6, 0.20), (1.9, 0.50), (4.0, 0.50)], t)
    (r,) = segment.jerk_reps(synth.kin(synth.to_track(0 * t, y, origin=(400.0, 600.0))))
    assert r.events["jerk_catch"] == r.events["jerk_peak_height"]
    assert in_order(r.events, JERK_EVENTS, strict=False)


def test_snatch_vs_clean_falls_back_to_bar_height_when_the_head_is_hidden(snatch_bar):
    snatch_pose = synth.pose_for_pull(snatch_bar)
    snatch_pose.conf[:, synth.KP["nose"]] = 0.0
    assert segment.classify_lift(synth.kin(snatch_bar, snatch_pose), snatch_pose)[0] == "snatch"
    clean = synth.clean()
    clean_pose = synth.pose_for_pull(clean)
    clean_pose.conf[:, synth.KP["nose"]] = 0.0
    assert segment.classify_lift(synth.kin(clean, clean_pose), clean_pose)[0] == "clean"


def test_front_vs_back_squat_is_not_guessed_when_the_arms_are_hidden():
    bar = synth.squats()
    pose = synth.pose_for_rack(bar, rack="front")
    pose.conf[:, [synth.KP[f"{s}_{n}"] for s in "lr" for n in ("shoulder", "elbow")]] = 0.0
    got, reason = segment.classify_lift(synth.kin(bar, pose), pose)
    assert got == "back_squat" and "no pose to tell front from back" in reason


def rehearsed_jerk() -> np.ndarray:
    """A deep dip with no drive, a pause, then the jerk proper; the bar is then held and lowered to the rack."""
    t = np.arange(0, 12, 1 / FPS)
    return synth._curve([(0, 0), (1.0, 0), (1.4, -0.25), (1.9, 0), (4.0, 0), (4.35, -0.15), (4.6, 0.20), (4.75, 0.37),
                         (5.0, 0.40), (5.6, 0.60), (8.0, 0.60), (9.0, 0.0), (12, 0.0)], t)


def test_jerk_dip_is_the_one_the_drive_comes_out_of():
    """Lifters rehearse the dip. Its timing must not be credited to the jerk that follows."""
    y = rehearsed_jerk()
    k = synth.kin(synth.to_track(np.zeros_like(y), y, origin=(400.0, 600.0)))
    (r,) = segment.jerk_reps(k)
    assert r.events["jerk_dip_start"] / FPS == pytest.approx(4.0, abs=0.15)
    assert r.events["jerk_dip_bottom"] / FPS == pytest.approx(4.35, abs=0.05)
    assert k.y[r.events["jerk_dip_bottom"]] == pytest.approx(-0.15, abs=0.01)


def test_jerk_ends_overhead_not_when_the_bar_is_back_on_the_shoulders():
    y = rehearsed_jerk()
    k = synth.kin(synth.to_track(np.zeros_like(y), y, origin=(400.0, 600.0)))
    (r,) = segment.jerk_reps(k)
    assert r.events["jerk_catch"] / FPS < 6.0 and r.events["jerk_end"] / FPS < 7.0
    assert k.y[r.events["jerk_catch"]] > 0.3 and k.y[r.events["jerk_end"]] > 0.5


def test_recovery_ends_standing_not_at_a_pause_in_the_squat():
    """The bar stops for a moment at the bottom of the catch and again part-way up; neither is the end."""
    t = np.arange(0, 6.0, 1 / synth.FPS)
    y = synth._curve([(0, 0), (0.5, 0), (1.0, 0.45), (1.25, 1.0), (1.45, 1.25), (1.7, 1.10), (2.0, 1.10), (2.3, 1.16),
                      (2.6, 1.16), (3.6, 1.75), (7, 1.75)], t)
    bar = synth.to_track(np.zeros_like(t), y)
    (rep,) = segment.pull_reps(synth.kin(bar))
    e = rep.events
    assert t[e["catch"]] == pytest.approx(1.75, abs=0.15)
    assert t[e["recovery_end"]] == pytest.approx(3.6, abs=0.2) and rep.end == e["recovery_end"]


def test_recovery_of_a_clean_ends_before_the_jerk_that_follows_at_once():
    """The dip of a jerk right after standing is not the lifter still standing up."""
    t = np.arange(0, 7.0, 1 / synth.FPS)
    y = synth._curve([(0, 0), (0.5, 0), (1.0, 0.40), (1.3, 0.85), (1.45, 0.95), (1.70, 0.80), (1.9, 0.80), (2.8, 1.25),
                      (3.2, 1.25), (3.5, 1.08), (3.75, 1.45), (3.9, 1.62), (4.1, 1.55), (4.25, 1.55), (4.95, 1.85),
                      (7.0, 1.85)], t)
    k = synth.kin(synth.to_track(np.zeros_like(t), y))
    (rep,) = segment.pull_reps(k, with_jerk=True)
    e = rep.events
    assert k.y[e["recovery_end"]] == pytest.approx(1.25, abs=0.03)  # racked on the shoulders, not overhead
    assert t[e["jerk_dip_bottom"]] == pytest.approx(3.5, abs=0.1) and k.y[e["jerk_end"]] == pytest.approx(1.85, abs=0.03)


def test_a_bounce_at_the_bottom_of_a_squat_does_not_lose_the_rep():
    """The bar dips, comes up a centimetre and settles again before the ascent: still one squat."""
    t = np.arange(0, 6.0, 1 / synth.FPS)
    y = synth._curve([(0, 1.2), (1.0, 1.2), (2.0, 0.50), (2.1, 0.515), (2.2, 0.495), (2.3, 0.51), (3.4, 1.2), (6, 1.2)], t)
    (rep,) = segment.squat_reps(synth.kin(synth.to_track(np.zeros_like(t), y)))
    assert t[rep.start] == pytest.approx(1.0, abs=0.15) and t[rep.end] == pytest.approx(3.4, abs=0.2)
    assert t[rep.events["bottom"]] == pytest.approx(2.1, abs=0.2)


def test_a_squat_that_comes_up_short_does_not_run_into_the_next_one():
    """Rep 1 starts from 1.2 m and only gets back to 1.05 before rep 2: it ends there, not after rep 2."""
    t = np.arange(0, 9.0, 1 / synth.FPS)
    y = synth._curve([(0, 1.2), (1.0, 1.2), (2.0, 0.5), (3.0, 1.05), (3.3, 1.05), (4.3, 0.5), (5.4, 1.2), (9, 1.2)], t)
    first, second = segment.squat_reps(synth.kin(synth.to_track(np.zeros_like(t), y)))
    assert t[first.end] == pytest.approx(3.0, abs=0.2) and first.end <= second.start
    assert t[second.end] == pytest.approx(5.4, abs=0.2)


def test_flicker_part_way_down_a_squat_does_not_cut_it_short():
    t = np.arange(0, 6.0, 1 / synth.FPS)
    y = synth._curve([(0, 1.2), (1.0, 1.2), (2.0, 0.5), (3.1, 1.2), (6, 1.2)], t)
    kin = synth.kin(synth.to_track(np.zeros_like(t), y))
    mid = int(np.argmin(np.abs(t - 1.7)))
    kin.vy[mid: mid + 2] = 0.1  # two frames in which the tracker has the bar going up
    (rep,) = segment.squat_reps(kin)
    assert t[rep.start] == pytest.approx(1.0, abs=0.15)


def test_presses_brought_straight_back_to_the_shoulders_are_each_a_rep():
    """A set of push presses: up, and down again at once. The bar coming down is not a catch."""
    one = [(0.35, 1.10), (0.6, 1.5), (0.85, 1.80), (1.05, 1.80), (1.55, 1.25), (2.2, 1.25)]
    knots = [(0.0, 1.25), (1.0, 1.25)] + [(1.0 + 2.2 * n + dt, h) for n in range(4) for dt, h in one] + [(12.0, 1.25)]
    t = np.arange(0, 11.0, 1 / synth.FPS)
    k = synth.kin(synth.to_track(np.zeros_like(t), synth._curve(knots, t)))
    reps = segment.jerk_reps(k)
    assert len(reps) == 4
    for n, r in enumerate(reps):
        assert t[r.events["jerk_dip_bottom"]] == pytest.approx(1.35 + 2.2 * n, abs=0.1)
        assert k.y[r.end] - k.y[r.start] == pytest.approx(0.55, abs=0.05)  # ends at the top, not back on the shoulders


def test_a_wrist_misplaced_for_one_frame_does_not_cost_a_jerk():
    """The hands are above the head at the end of the jerk, whatever one frame of the keypoints says."""
    bar = synth.jerks(reps=2)
    pose = synth.pose_for_jerk(bar)
    k = synth.kin(bar, pose)
    first, second = segment.jerk_reps(k, pose)
    wrist = KP[f"{pose.side()}_wrist"]
    for frame, where in ((second.events["jerk_end"], "hip"), (first.events["jerk_dip_start"], "knee")):
        glitch = PoseTrack(pose.xy_px.copy(), pose.conf)
        glitch.xy_px[frame, wrist] = pose.xy_px[frame, KP[f"l_{where}"]]
        assert [r.events for r in segment.jerk_reps(k, glitch)] == [first.events, second.events]
    low = PoseTrack(pose.xy_px.copy(), pose.conf)  # hands that stay down are still no jerk
    end = second.events["jerk_end"]
    low.xy_px[end - 10: end + 11, wrist] = pose.xy_px[end - 10: end + 11, KP["l_hip"]]
    assert len(segment.jerk_reps(k, low)) == 1


def test_a_jump_in_the_track_is_not_a_pull():
    """Plates hidden, the track hops from the bar on the floor to the hands of a lifter standing beside it."""
    bar, _ = synth.snatch()
    x, y = synth.metric(bar)
    hop = np.concatenate([np.zeros(60), np.full(120, 0.85), np.zeros(60)])  # up in one frame, down in one
    k = synth.kin(synth.to_track(np.concatenate([np.zeros_like(hop), x]), np.concatenate([hop, y])))
    reps = segment.pull_reps(k)
    assert len(reps) == 1 and reps[0].start > len(hop)
    assert k.vy[: len(hop)].max() > segment.MAX_PULL_SPEED


# ---------------------------------- a squat, or something else that goes down and up


def with_a_walk(bar, pose, first: bool = False):
    """The same clip with the lifter also walking to the rack (`first`) or away to the camera, hands empty.

    No plate is in sight then, so the bar track follows the hands: from hanging by the hips it swings
    down as a stride bends the knees, and comes up again.
    """
    t = np.arange(0, 3.5, 1 / FPS)
    hands = synth._curve([(0, -0.45), (0.5, -0.45), (1.5, -1.0), (2.5, -0.45), (3.5, -0.45)], t)
    walk = synth.to_track(np.zeros_like(t), hands, origin=tuple(bar.xy_px[0]))
    ankle = tuple(pose.point("l_ankle")[0])
    stride = synth.make_pose(walk.xy_px, ankle, crouch=synth._curve([(0, 0), (0.5, 0), (1.5, 0.45), (2.5, 0), (3.5, 0)], t))
    parts = [(walk, stride), (bar, pose)] if first else [(bar, pose), (walk, stride)]
    xy = np.concatenate([b.xy_px for b, _ in parts])
    return (BarTrack(xy, np.full(len(xy), synth.R_PX), np.ones(len(xy))),
            PoseTrack(np.concatenate([p.xy_px for _, p in parts]), np.concatenate([p.conf for _, p in parts])))


@pytest.mark.parametrize("first", [True, False], ids=["to the rack", "to the camera"])
@pytest.mark.parametrize("lift", ["jerk", "push_press", "front_squat", "back_squat"])
def test_walking_with_empty_hands_is_not_a_squat(lift, first):
    build, build_pose = CASES[lift]
    plain = build(reps=2)
    bar, pose = with_a_walk(plain, build_pose(plain), first=first)
    k = synth.kin(bar, pose)
    lifts = 2 if "squat" in lift else 0
    assert len(segment.squat_reps(k, pose=pose)) == lifts + 1  # by the bar and the knees alone the walk passes for one
    assert segment.classify_lift(k, pose)[0] == lift


def test_a_walk_and_nothing_else_is_not_identified():
    still = synth.to_track(np.zeros(60), np.zeros(60), origin=(400.0, 300.0))
    bar, pose = with_a_walk(still, synth.pose_for_rack(still))
    got, reason = segment.classify_lift(synth.kin(bar, pose), pose)
    assert got == "back_squat" and "could not identify" in reason


@pytest.mark.parametrize("dip", [0.30, 0.36])
def test_a_dip_as_deep_as_a_shallow_squat_is_still_a_jerk(dip):
    """What a real dip of some 20 cm comes to when the scale is too large."""
    bar = synth.jerks(reps=2, dip=dip, dip_s=0.5)
    pose = synth.pose_for_jerk(bar)
    assert segment.classify_lift(synth.kin(bar, pose), pose)[0] == "jerk"


def test_a_deep_rehearsed_dip_does_not_make_a_jerk_a_squat():
    """Down and up with the bar on the shoulders throughout, which is a squat but for the jerk that follows it."""
    x, y = synth.metric(synth.jerks())
    t = np.arange(0, 3.0, 1 / FPS)
    rehearsal = synth._curve([(0, 0), (1.0, 0), (1.6, -0.36), (2.2, 0), (3.0, 0)], t)
    bar = synth.to_track(np.concatenate([0 * t, x]), np.concatenate([rehearsal, y]), origin=(400.0, 600.0))
    pose = synth.pose_for_jerk(bar)
    k = synth.kin(bar, pose)
    assert not all(segment._hands_hang(pose, r) for r in segment.squat_reps(k, pose=pose))
    assert segment.classify_lift(k, pose)[0] == "jerk"


@pytest.mark.parametrize("rack", ["back", "front"])
def test_a_squat_with_the_hands_hidden_at_the_bottom_is_still_a_squat(rack):
    """The plate often covers the near hand in the hole."""
    bar = synth.squats(reps=2)
    pose = synth.pose_for_rack(bar, rack=rack)
    low = synth.metric(bar)[1] < -0.3
    pose.conf[np.ix_(low, [KP["l_wrist"], KP["r_wrist"]])] = 0.0
    assert segment.classify_lift(synth.kin(bar, pose), pose)[0] == f"{rack}_squat"


# ------------------------------------------------------------ events in the hard cases


def heights(knots: list[tuple[float, float]], seconds: float) -> BarTrack:
    t = np.arange(0, seconds, 1 / FPS)
    return synth.to_track(np.zeros_like(t), synth._curve([*knots, (seconds + 1, knots[-1][1])], t), origin=(400.0, 600.0))


# from the shoulders: dip, hold it low, sink a little more, drive, catch, stand up
PAUSE_JERK = [(0, 0), (2.0, 0), (2.35, -0.15), (2.45, -0.16), (3.0, -0.16), (3.2, -0.20), (3.45, 0.20), (3.6, 0.37), (3.8, 0.30),
              (3.95, 0.30), (4.65, 0.60)]


def test_the_dip_of_a_pause_jerk_starts_at_the_shoulders_not_at_the_pause():
    k = synth.kin(heights(PAUSE_JERK, 7.0))
    (r,) = segment.jerk_reps(k)
    assert r.start / FPS == pytest.approx(2.0, abs=0.1) and r.start == r.events["jerk_dip_start"]
    assert r.events["jerk_dip_bottom"] / FPS == pytest.approx(3.2, abs=0.05)


def test_how_fast_a_paused_dip_is_reversed_is_read_after_the_pause():
    m = analyse(heights(PAUSE_JERK, 7.0), FPS, lift="jerk").analysis.reps[0].metrics
    assert m["jerk_dip_depth_m"] == pytest.approx(0.20, abs=0.01) and m["jerk_dip_time_s"] == pytest.approx(1.2, abs=0.1)
    assert m["jerk_braking_time_s"] < 0.2  # not the 0.8 s since the fast part of the dip


@pytest.mark.parametrize("before", [[(0, 0.10), (1.2, 0.10), (1.5, 0)], [(0, 0.6), (0.8, 0.6), (1.6, 0)]], ids=["settles", "lowered"])
def test_a_bar_that_comes_down_to_the_shoulders_is_not_dipping_yet(before):
    k = synth.kin(heights([*before, (2.0, 0), (2.35, -0.15), (2.6, 0.20), (2.75, 0.37), (2.95, 0.30), (3.1, 0.30), (3.8, 0.60)], 6.0))
    (r,) = segment.jerk_reps(k, lo=round(1.3 * FPS))
    assert r.start / FPS == pytest.approx(2.0, abs=0.1)


def test_a_jerk_caught_without_any_drop_still_has_a_top_and_a_catch():
    """The bar slows to a crawl in the split and goes on up with the lifter: it never quite stops."""
    k = synth.kin(heights([(0, 0), (1.0, 0), (1.35, -0.17), (1.6, 0.20), (1.8, 0.35), (2.05, 0.365), (2.7, 0.60)], 5.0))
    (r,) = segment.jerk_reps(k)
    e = r.events
    assert k.vy[e["jerk_peak_velocity"] + 1: e["jerk_end"] - 5].min() > 0  # what made all three land on the last frame
    assert 1.75 < e["jerk_peak_height"] / FPS < 2.1 and e["jerk_catch"] == e["jerk_peak_height"]
    assert e["jerk_end"] / FPS == pytest.approx(2.7, abs=0.15)


def test_a_push_press_that_stalls_ends_at_lockout():
    bar = heights([(0, 0), (1.0, 0), (1.35, -0.17), (1.6, 0.20), (1.9, 0.44), (2.05, 0.435), (2.6, 0.55), (3.4, 0.55), (4.2, 0)], 6.0)
    k = synth.kin(bar)
    (stalled,) = segment.jerk_reps(k)
    assert k.y[stalled.events["jerk_peak_height"]] == pytest.approx(0.44, abs=0.01)  # a jerk may be caught there
    (r,) = segment.jerk_reps(k, press=True)
    e = r.events
    assert e["jerk_peak_height"] == e["jerk_catch"] == e["jerk_end"] == r.end
    assert k.y[r.end] == pytest.approx(0.55, abs=0.02) and r.end / FPS < 3.4
    assert analyse(bar, FPS, lift="push_press").analysis.reps[0].metrics["jerk_drive_height_m"] == pytest.approx(0.55, abs=0.02)


@pytest.mark.parametrize("size", [0.45, 0.6, 1.3])
def test_reps_and_events_do_not_depend_on_the_size_of_the_plates(size):
    """Small iron plates, read as 450 mm ones, make every distance too large. The lifter is as tall as ever."""
    bar = synth.repeat_from_floor(synth.clean_and_jerk(), 2)
    pose = synth.pose_for_pull(bar)
    want = segment.pull_reps(synth.kin(bar, pose), pose=pose)
    assert len(want) == 2 and all("jerk_end" in r.events for r in want)
    odd = BarTrack(bar.xy_px, bar.radius_px * size, bar.conf)
    assert [r.events for r in segment.pull_reps(synth.kin(odd, pose), pose=pose)] == [r.events for r in want]
    got = analyse(odd, FPS, pose).analysis
    assert got.lift == "clean_and_jerk" and got.reps[0].metrics["peak_height_m"] == pytest.approx(0.95 / size, rel=0.02)  # measured as before


def test_a_clean_that_goes_straight_into_the_jerk_has_both():
    """No rest on the shoulders: the bar turns round at the top of the recovery and is in the dip."""
    t = np.arange(0, 6.0, 1 / FPS)
    y = synth._curve([(0, 0), (0.5, 0), (1.0, 0.40), (1.3, 0.85), (1.45, 1.10), (1.7, 1.10), (2.2, 1.25), (2.55, 1.02), (2.8, 1.45), (2.95, 1.62),
                      (3.15, 1.55), (3.3, 1.55), (4.0, 1.85), (7, 1.85)], t)
    bar = synth.to_track(np.zeros_like(t), y)
    k, pose = synth.kin(bar), synth.pose_for_pull(bar)
    i = round(2.1 * FPS) + int(np.argmax(k.vy[round(2.1 * FPS):] < 0))
    k.vy[i - 3: i + 3] = [0.3, 0.2, 0.1, -0.1, -0.2, -0.3]  # a turn between two frames, as most are at 30 a second
    for (r,) in (segment.pull_reps(k), segment.pull_reps(k, pose=pose)):
        assert t[r.events["recovery_end"]] == pytest.approx(2.2, abs=0.1)
        assert t[r.events["jerk_dip_bottom"]] == pytest.approx(2.55, abs=0.05) and t[r.end] == pytest.approx(4.0, abs=0.2)


def test_a_bounce_in_the_squat_is_not_standing_up():
    """The bar comes up, sinks back and then goes on up, all with the knees bent: the clean is not over, and nothing is a jerk."""
    t = np.arange(0, 6.0, 1 / FPS)
    y = synth._curve([(0, 0), (0.5, 0), (1.0, 0.40), (1.3, 0.85), (1.45, 0.95), (1.70, 0.60), (1.9, 0.60), (2.1, 0.69), (2.3, 0.62), (3.3, 1.25),
                      (7, 1.25)], t)
    bar = synth.to_track(np.zeros_like(t), y)
    crouch = np.where(t < 1.45, 0.6 * np.clip(1 - y / 0.55, 0, 1), np.clip((1.25 - y) / 0.65, 0, 1))
    pose = synth.pose_for_pull(bar, crouch=crouch)
    (r,) = segment.pull_reps(synth.kin(bar, pose), pose=pose)
    assert t[r.events["recovery_end"]] == pytest.approx(3.3, abs=0.2) and "jerk_end" not in r.events


def test_standing_up_from_a_snatch_is_not_a_jerk():
    """The bar stops at the top, settles in two goes and is stood up with: a dip and a rise, but overhead from the start."""
    t = np.arange(0, 6.0, 1 / FPS)
    y = synth._curve([(0, 0), (0.5, 0), (1.0, 0.45), (1.25, 1.0), (1.4, 1.30), (1.47, 1.29), (1.6, 1.42), (1.85, 1.20), (2.0, 1.20), (2.4, 1.08),
                      (2.5, 1.08), (3.6, 1.75), (7, 1.75)], t)
    bar = synth.to_track(np.zeros_like(t), y)
    crouch = np.where(t < 1.45, 0.6 * np.clip(1 - y / 0.55, 0, 1), np.clip((1.75 - y) / 0.67, 0, 1))
    pose = synth.pose_for_pull(bar, crouch=crouch)
    (alone,) = segment.pull_reps(synth.kin(bar))
    assert "jerk_end" in alone.events  # the bar by itself does look like one
    (r,) = segment.pull_reps(synth.kin(bar, pose), pose=pose)
    assert "jerk_end" not in r.events and segment.classify_lift(synth.kin(bar, pose), pose)[0] == "snatch"


@pytest.mark.parametrize("dip, found", [(0.30, True), (0.50, True), (0.70, False)])
def test_hands_that_go_overhead_allow_a_deeper_dip(dip, found):
    """A plate near the lens moves further in the picture than the bar does. With the hands to go by, a deep dip is one."""
    t = np.arange(0, 6.5, 1 / FPS)
    y = synth._curve([(0, 0), (0.5, 0), (1.0, 0.40), (1.3, 0.85), (1.45, 0.95), (1.70, 0.80), (1.9, 0.80), (2.8, 1.25), (3.2, 1.25),
                      (3.6, 1.25 - dip), (3.95, 1.45), (4.1, 1.62), (4.3, 1.55), (4.45, 1.55), (5.15, 1.85), (8, 1.85)], t)
    bar = synth.to_track(np.zeros_like(t), y)
    pose = synth.pose_for_pull(bar)
    (r,) = segment.pull_reps(synth.kin(bar, pose), pose=pose)
    assert ("jerk_end" in r.events) == found


def two_step_recovery() -> BarTrack:
    """A jerk stood up with in two goes: up on the split legs, a short rest, and 4 cm more with the feet together."""
    return heights([(0, 0), (1.0, 0), (1.35, -0.17), (1.6, 0.20), (1.75, 0.37), (1.95, 0.30), (2.1, 0.30), (2.7, 0.56), (3.0, 0.56), (3.3, 0.60)], 7.0)


def test_a_jerk_ends_at_full_height():
    k = synth.kin(two_step_recovery())
    (r,) = segment.jerk_reps(k)
    assert r.end / FPS == pytest.approx(3.3, abs=0.15) and k.y[r.end] == pytest.approx(0.60, abs=0.01)


@pytest.mark.parametrize("wait, stands_up", [(1.3, True), (3.2, False)])
def test_a_jerk_held_in_the_split_before_standing_up_ends_at_full_height(wait, stands_up):
    """Up a little out of the catch, a wait on split legs, then the rest of the way. The top is looked for for three seconds."""
    up = 2.5 + wait
    k = synth.kin(heights([(0, 0), (1.0, 0), (1.35, -0.17), (1.6, 0.20), (1.75, 0.37), (1.95, 0.30), (2.1, 0.30), (2.5, 0.36), (up, 0.36),
                           (up + 0.7, 0.60)], 10.0))
    (r,) = segment.jerk_reps(k)
    if stands_up:
        assert r.end / FPS == pytest.approx(up + 0.7, abs=0.15) and k.y[r.end] == pytest.approx(0.60, abs=0.01)
    else:  # that long after it first stopped, what the bar does is no longer taken for the end of the jerk
        assert r.end / FPS == pytest.approx(2.5, abs=0.15) and k.y[r.end] == pytest.approx(0.36, abs=0.01)


@pytest.mark.parametrize("lift", ["jerk", "snatch"])
def test_coming_nearer_the_camera_with_the_bar_overhead_is_not_standing_taller(lift):
    """Half a metre nearer from 3 m raises the bar in the picture by a fifth of its height above the lens."""
    if lift == "jerk":
        bar = two_step_recovery()
        pose, start, ends = synth.pose_for_jerk(bar), 1.40, 3.3
    else:
        bar, _ = synth.snatch()
        t = np.arange(len(bar)) / FPS
        up = synth.metric(bar)[1]
        pose = synth.pose_for_pull(bar, crouch=np.where(t < 1.45, 0.6 * np.clip(1 - up / 0.55, 0, 1), np.clip((1.75 - up) / 0.67, 0, 1)))
        start, ends = 0.225, 2.8
    t = np.arange(len(bar)) / FPS
    walk = 0.5 * np.clip((t - ends - 0.5) / 0.8, 0, 1)
    plates, seen, camera = synth.filmed(bar, pose, 0.0, side=walk, start_height=start)
    k = analyse(fuse(plates, seen, FPS), FPS, seen, lift=lift, height_m=synth.STATURE, camera=camera)
    (r,) = k.analysis.reps
    assert k.bar.y[round((ends + 1.5) * FPS)] > k.bar.y[r.end] + 0.10  # so it looks in the picture
    assert r.end / FPS == pytest.approx(ends, abs=0.25)
