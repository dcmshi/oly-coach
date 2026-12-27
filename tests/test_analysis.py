"""Every finding code in analysis.py: triggered by a lift built to trigger it, absent on a clean one."""

import numpy as np
import pytest

from oly_coach import analysis
from oly_coach.analysis import HORIZONTAL, analyse, trajectory_type
from oly_coach.types import KP, LIFTS, BarTrack, PoseTrack

from . import synth
from .synth import codes

FPS = synth.FPS

# What a good lift reports, and nothing else.
CLEAN_SNATCH = {"trajectory_type": "info", "bar_sweep": "good", "pull_speed": "good", "drop": "good"}
# A clean is described, not judged: the published bar-path values are snatch values.
CLEAN_CLEAN = {"trajectory_type": "info", "bar_sweep": "info", "pull_speed": "info"}
CLEAN_JERK = {"jerk_drive": "good"}
CLEAN_SQUAT = {"bar_path": "good"}
CLEAN_SQUAT_POSE = {"bar_path": "good", "depth": "good"}

# Squat ascents as (seconds after the bottom, metres above the bottom).
STICK_INFO = [(0.3, 0.10), (0.9, 0.22), (1.3, 0.55)]  # slows to ~0.15 m/s
STICK_WARN = [(0.3, 0.12), (0.5, 0.14), (0.7, 0.16), (0.9, 0.18), (1.3, 0.55)]  # ~0.09 m/s
GRIND = [(0.3, 0.12), (0.5, 0.13), (0.7, 0.14), (0.9, 0.15), (1.3, 0.55)]  # 0.05 m/s


def one(res) -> dict[str, str]:
    assert len(res.analysis.reps) == 1
    return codes(res.analysis.reps[0])


def has_note(res, text: str) -> bool:
    return any(text in n for n in res.analysis.notes)


# ------------------------------------------------------- snatch, bar only


def test_snatch_metrics_match_ground_truth():
    bar, truth = synth.snatch()
    res = analyse(bar, FPS)
    assert res.analysis.lift == "snatch"
    assert len(res.analysis.reps) == 1
    m = res.analysis.reps[0].metrics
    assert m["peak_height_m"] == pytest.approx(truth["peak"], abs=0.02)
    assert m["drop_to_catch_m"] == pytest.approx(truth["drop"], abs=0.02)
    assert m["rearward_sweep_m"] == pytest.approx(0.06, abs=0.015)
    assert m["net_horizontal_m"] == pytest.approx(truth["catch_x"], abs=0.015)
    assert m["forward_excursion_m"] == pytest.approx(0.06, abs=0.015)
    assert m["loop_to_catch_m"] == pytest.approx(0.10, abs=0.015)
    assert m["catch_over_peak_pct"] == pytest.approx(100 * (1.10 + 0.225) / (1.25 + 0.225), abs=1.0)
    assert 1.5 < m["peak_velocity_mps"] < 3.5
    assert m["pull_time_s"] == pytest.approx(0.7, abs=0.15)
    c = codes(res.analysis.reps[0])
    assert "caught_forward" not in c and c["bar_sweep"] == "good"


def test_clean_snatch_reports_only_good_findings(snatch_bar):
    assert one(analyse(snatch_bar, FPS)) == CLEAN_SNATCH


def test_snatch_caught_forward_is_flagged():
    bar, _ = synth.snatch(caught_forward=True)
    res = analyse(bar, FPS, lift="snatch")
    assert codes(res.analysis.reps[0])["caught_forward"] == "fault"


def test_snatch_large_drop_is_flagged():
    bar, _ = synth.snatch(drop=0.30)
    res = analyse(bar, FPS, lift="snatch")
    c = codes(res.analysis.reps[0])
    assert c["large_drop"] == "warn" and "drop" not in c


@pytest.mark.parametrize(
    "kw, code, severity, replaces",
    [
        ({"sweep": -0.02}, "bar_away_off_floor", "fault", "bar_sweep"),
        ({"sweep": 0.01}, "bar_away_off_floor", "fault", "bar_sweep"),
        ({"top_x": 0.045}, "bar_loop_forward", "warn", None),
        ({"top_x": 0.10}, "bar_loop_forward", "fault", None),
        ({"top_x": 0.06, "catch_x": 0.05}, "caught_forward", "fault", None),
        ({"catch_x": -0.01}, "small_loop", "warn", None),
        ({"tempo": 2.0}, "slow_pull", "warn", "pull_speed"),
        ({"drop": 0.30}, "large_drop", "warn", "drop"),
    ],
)
def test_snatch_bar_findings(kw, code, severity, replaces, snatch_bar):
    c = one(analyse(synth.pull(**kw), FPS, lift="snatch"))
    assert c[code] == severity
    if replaces:
        assert replaces not in c
    assert code not in one(analyse(snatch_bar, FPS, lift="snatch"))


def test_finding_values_carry_the_measurement():
    res = analyse(synth.pull(top_x=0.10, drop=0.30), FPS, lift="snatch")
    rep = res.analysis.reps[0]
    by_code = {f.code: f for f in rep.findings}
    assert by_code["bar_loop_forward"].value == pytest.approx(rep.metrics["forward_excursion_m"])
    assert by_code["large_drop"].value == pytest.approx(0.30, abs=0.02)
    assert by_code["large_drop"].unit == "m"
    for f in rep.findings:
        assert f.rep == 1 and f.message and f.source and f.severity in ("good", "info", "warn", "fault")




@pytest.mark.parametrize(
    "x, expected",
    [
        # toward, away across the line, toward; the sweep is the most rearward point
        ([0, -0.03, -0.06, -0.02, 0.03, 0.0, -0.02], 1),
        # the same, caught behind the sweep as lifts usually are
        pytest.param([0, -0.03, -0.06, -0.02, 0.03, -0.05, -0.10], 1),
        ([0, -0.03, -0.06, -0.04, -0.02, -0.06, -0.10], 2),  # toward, away, toward: never crosses
        ([0, 0.03, 0.02, -0.03, -0.01, -0.05, -0.10], 3),  # away first
    ],
)
def test_trajectory_type(x, expected):
    y = np.array([0, 0.1, 0.25, 0.6, 0.9, 1.2, 1.1])
    assert trajectory_type(np.array(x, float), y) == expected


def test_trajectory_type_forward_drift_high_up_is_not_type_3():
    x = np.array([0, 0.0, 0.0, 0.03, -0.05, -0.10])
    y = np.array([0, 0.1, 0.25, 0.6, 1.2, 1.1])
    assert trajectory_type(x, y) != 3


def test_trajectory_type_1_metric_for_a_lift_caught_behind_the_start():
    res = analyse(synth.pull(top_x=0.04), FPS, lift="snatch")  # crosses the start line by 4 cm on the way up
    assert res.analysis.reps[0].metrics["trajectory_type"] == 1.0


@pytest.mark.parametrize("kw, expected", [({}, 2.0), ({"catch_x": -0.01}, 1.0), ({"sweep": -0.03}, 3.0)])
def test_trajectory_type_metric(kw, expected):
    res = analyse(synth.pull(**kw), FPS, lift="snatch")
    assert res.analysis.reps[0].metrics["trajectory_type"] == expected
    assert codes(res.analysis.reps[0])["trajectory_type"] == "info"


# ---------------------------------------------------------------- clean


def test_clean_reports_only_neutral_findings():
    res = analyse(synth.clean(), FPS)
    assert res.analysis.lift == "clean"
    assert one(res) == CLEAN_CLEAN
    m = res.analysis.reps[0].metrics
    assert m["peak_height_m"] == pytest.approx(0.95, abs=0.02)
    assert m["drop_to_catch_m"] == pytest.approx(0.15, abs=0.02)


@pytest.mark.parametrize("kw", [{"drop": 0.30}, {"tempo": 2.0}])
def test_snatch_only_checks_do_not_apply_to_cleans(kw):
    c = one(analyse(synth.clean(**kw), FPS, lift="clean"))
    assert not {"large_drop", "drop", "slow_pull"} & set(c)
    assert c["pull_speed"] == "info"


@pytest.mark.parametrize(
    "kw, code, advice",
    [({"sweep": -0.02}, "bar_away_off_floor", "Keep it close"),
     ({"top_x": 0.06, "catch_x": 0.05}, "caught_forward", "Missed snatches")],
)
def test_horizontal_observations_on_cleans_are_neutral(kw, code, advice):
    """Where the bar went is still reported for a clean, but as an observation with no snatch norm behind it."""
    res = analyse(synth.clean(**kw), FPS, lift="clean")
    assert one(res)[code] == "info"
    finding = next(f for f in res.analysis.reps[0].findings if f.code == code)
    assert (finding.threshold, finding.source) == (analysis.UNJUDGED, analysis.NO_CLEAN_NORM)
    assert advice not in finding.message
    assert code not in one(analyse(synth.clean(), FPS, lift="clean"))
    snatch = analyse(synth.pull(**kw), FPS, lift="snatch")
    judged = next(f for f in snatch.analysis.reps[0].findings if f.code == code)
    assert judged.severity == "fault" and advice in judged.message


@pytest.mark.parametrize("kw", [{"top_x": 0.10}, {"top_x": 0.06, "catch_x": 0.05}, {"catch_x": -0.01}])
def test_snatch_loop_limits_do_not_apply_to_cleans(kw):
    """Forward swing and loop size are flagged against elite snatch mean and SD only."""
    assert not {"bar_loop_forward", "small_loop"} & set(one(analyse(synth.clean(**kw), FPS, lift="clean")))


CLEAN_VARIANTS = [{}, {"sweep": -0.02}, {"top_x": 0.10}, {"top_x": 0.06, "catch_x": 0.05}, {"catch_x": -0.01},
                  {"drop": 0.30}, {"tempo": 2.0}]


@pytest.mark.parametrize("kw", CLEAN_VARIANTS)
def test_no_clean_bar_finding_is_judged_or_cites_a_snatch_norm(kw):
    rep = analyse(synth.clean(**kw), FPS, lift="clean").analysis.reps[0]
    assert rep.findings
    for f in rep.findings:
        assert f.severity == "info", f.code
        assert f.source not in (analysis.CUNANAN, analysis.NAGAO), f.code
        assert "elite" not in f.threshold and "Garhammer" not in f.source and "unverified" not in f.source


def test_clean_and_jerk_pull_is_not_judged_against_snatch_norms():
    rep = analyse(synth.clean_and_jerk(), FPS, lift="clean_and_jerk").analysis.reps[0]
    pull = [f for f in rep.findings if not f.code.startswith("jerk")]
    assert pull and all(f.severity == "info" and f.source not in (analysis.CUNANAN, analysis.NAGAO) for f in pull)
    assert all(f.source == analysis.GRABE for f in rep.findings if f.code.startswith("jerk"))


def test_bar_that_never_sweeps_back_reads_as_zero_not_minus_zero():
    res = analyse(synth.pull(sweep=-0.02), FPS, lift="snatch")
    finding = next(f for f in res.analysis.reps[0].findings if f.code == "bar_away_off_floor")
    assert "(+0 cm)" in finding.message


# ------------------------------------------------- snatch / clean with pose


def test_clean_snatch_with_pose_adds_no_findings(snatch_bar, snatch_pose):
    res = analyse(snatch_bar, FPS, snatch_pose)
    assert one(res) == CLEAN_SNATCH
    m = res.analysis.reps[0].metrics
    assert m["arm_bend_before_peak_deg"] == pytest.approx(0, abs=1)
    assert m["torso_tip_first_pull_deg"] == pytest.approx(0, abs=1)
    assert m["foot_displacement_m"] == pytest.approx(0, abs=0.005)
    assert m["elbow_extension_after_catch_deg"] == pytest.approx(0, abs=1)
    assert res.angles is not None and res.angles.side == "l"
    assert not has_note(res, "No pose available")


def body_fault(name: str, bar) -> dict:
    """Keyword arguments for synth.pose_for_pull that give the lifter one specific fault."""
    t = synth.times(bar)
    _, y = synth.metric(bar)
    late_bend = 178 - 45 * ((t > 1.5) & (t < 1.9)) - 45 * np.clip((2.5 - t) / 0.6, 0, 1) * (t >= 1.9)
    return {
        # elbows start bending as the bar passes the knees, long before peak bar speed
        "early_arm_bend": {"elbow_deg": 178 - 50 * np.clip((y - 0.15) / 0.35, 0, 1)},
        # chest tips 20 degrees further over in the first 12 cm of the pull
        "hips_rise_early": {"torso_lean": 10 + 35 * np.clip(1 - y / 0.9, 0, 1) + 20 * np.clip(y / 0.12, 0, 1) * (y < 0.5)},
        "jump_forward": {"feet_dx": 0.10 * (t > 1.5)},
        "jump_back": {"feet_dx": -0.15 * (t > 1.5)},
        # elbows 45 degrees short of locked at the catch, straightening during the recovery
        "press_out": {"elbow_deg": late_bend},
    }[name]


@pytest.mark.parametrize(
    "code, severity, metric",
    [
        ("early_arm_bend", "warn", "arm_bend_before_peak_deg"),
        ("hips_rise_early", "warn", "torso_tip_first_pull_deg"),
        ("jump_forward", "warn", "foot_displacement_m"),
        ("jump_back", "info", "foot_displacement_m"),
        ("press_out", "fault", "elbow_extension_after_catch_deg"),
    ],
)
def test_snatch_body_findings(code, severity, metric, snatch_bar, snatch_pose):
    pose = synth.pose_for_pull(snatch_bar, **body_fault(code, snatch_bar))
    res = analyse(snatch_bar, FPS, pose, lift="snatch")
    c = one(res)
    assert c[code] == severity
    assert set(c) - {code} == set(CLEAN_SNATCH)  # and nothing else went off
    finding = next(f for f in res.analysis.reps[0].findings if f.code == code)
    assert finding.value == pytest.approx(res.analysis.reps[0].metrics[metric])
    assert code not in one(analyse(snatch_bar, FPS, snatch_pose, lift="snatch"))


@pytest.mark.parametrize("facing", [1, -1])
def test_foot_displacement_is_signed_by_facing(facing):
    bar = synth.pull(facing=facing)
    pose = synth.pose_for_pull(bar, facing=facing, feet_dx=0.10 * (synth.times(bar) > 1.5))
    res = analyse(bar, FPS, pose, lift="snatch")
    assert res.analysis.facing == facing
    assert res.analysis.reps[0].metrics["foot_displacement_m"] == pytest.approx(0.10, abs=0.01)
    assert one(res)["jump_forward"] == "warn"


def test_press_out_is_a_snatch_check_only():
    bar = synth.clean()
    pose = synth.pose_for_pull(bar, **body_fault("press_out", bar))
    res = analyse(bar, FPS, pose, lift="clean")
    assert "press_out" not in one(res)
    assert "elbow_extension_after_catch_deg" not in res.analysis.reps[0].metrics


@pytest.mark.parametrize("code", ["early_arm_bend", "hips_rise_early", "jump_forward"])
def test_body_findings_apply_to_cleans(code):
    bar = synth.clean()
    pose = synth.pose_for_pull(bar, **body_fault(code, bar))
    assert code in one(analyse(bar, FPS, pose, lift="clean"))


def hide(pose, names, frames=slice(None)):
    """The same pose with some keypoints (both sides) not detected in `frames`."""
    out = synth.PoseTrack(pose.xy_px.copy(), pose.conf.copy())
    for name in names:
        for s in ("l", "r"):
            out.conf[frames, synth.KP[f"{s}_{name}"]] = 0.0
    return out


def finite_metrics(res) -> bool:
    return all(np.isfinite(v) for r in res.analysis.reps for v in r.metrics.values())


def test_elbow_hidden_at_the_start_of_the_pull_gives_no_arm_bend_metric(snatch_bar, snatch_pose):
    ev = analyse(snatch_bar, FPS, snatch_pose, lift="snatch").analysis.reps[0].events
    quarter = (ev["peak_velocity"] - ev["liftoff"]) // 4
    res = analyse(snatch_bar, FPS, hide(snatch_pose, ["elbow"], slice(0, ev["liftoff"] + quarter + 3)), lift="snatch")
    assert "arm_bend_before_peak_deg" not in res.analysis.reps[0].metrics
    assert finite_metrics(res) and one(res) == CLEAN_SNATCH


def test_elbow_hidden_at_the_catch_gives_no_press_out_metric(snatch_bar, snatch_pose):
    ev = analyse(snatch_bar, FPS, snatch_pose, lift="snatch").analysis.reps[0].events
    res = analyse(snatch_bar, FPS, hide(snatch_pose, ["elbow"], slice(ev["catch"] - 20, ev["catch"] + 20)), lift="snatch")
    assert "elbow_extension_after_catch_deg" not in res.analysis.reps[0].metrics
    assert finite_metrics(res) and one(res) == CLEAN_SNATCH


def test_pull_body_checks_survive_hidden_knees(snatch_bar, snatch_pose):
    res = analyse(snatch_bar, FPS, hide(snatch_pose, ["knee"]), lift="snatch")
    assert finite_metrics(res) and one(res) == CLEAN_SNATCH
    assert res.analysis.reps[0].metrics["torso_tip_first_pull_deg"] == pytest.approx(0, abs=1)


def test_body_checks_survive_hidden_feet(snatch_bar):
    pose = synth.pose_for_pull(snatch_bar)
    for name in ("l_heel", "r_heel"):
        pose.conf[:, synth.KP[name]] = 0.0
    res = analyse(snatch_bar, FPS, pose, lift="snatch")
    assert "foot_displacement_m" not in res.analysis.reps[0].metrics
    assert one(res) == CLEAN_SNATCH


# ----------------------------------------------------------------- jerk


def test_clean_and_jerk_detected_with_jerk_events():
    res = analyse(synth.clean_and_jerk(), FPS)
    assert res.analysis.lift == "clean_and_jerk"
    rep = res.analysis.reps[0]
    assert rep.metrics["jerk_dip_depth_m"] == pytest.approx(0.17, abs=0.03)
    assert rep.events["catch"] < rep.events["jerk_dip_start"] < rep.events["jerk_catch"]
    assert codes(rep) == CLEAN_CLEAN | CLEAN_JERK


def test_clean_and_jerk_analysed_as_a_clean_has_no_jerk_metrics():
    res = analyse(synth.clean_and_jerk(), FPS, lift="clean")
    rep = res.analysis.reps[0]
    assert not any(name.startswith("jerk") for name in rep.metrics)
    assert codes(rep) == CLEAN_CLEAN


def test_jerk_metrics_match_ground_truth():
    res = analyse(synth.jerks(), FPS)
    assert res.analysis.lift == "jerk"
    assert one(res) == CLEAN_JERK
    m = res.analysis.reps[0].metrics
    assert m["jerk_dip_depth_m"] == pytest.approx(0.17, abs=0.01)
    assert m["jerk_dip_time_s"] == pytest.approx(0.35, abs=0.05)
    assert m["jerk_drive_height_m"] == pytest.approx(0.37, abs=0.02)
    assert m["jerk_drop_to_catch_m"] == pytest.approx(0.07, abs=0.02)
    assert m["jerk_dip_forward_m"] == pytest.approx(0.0, abs=0.005)
    assert "jerk_dip_depth_pct_stature" not in m  # no pose, no stature


@pytest.mark.parametrize(
    "kw, code, replaces",
    [
        ({"forward": 0.08}, "jerk_dip_forward", None),
        ({"dip_s": 1.0}, "jerk_slow_reversal", None),
        ({"drive": 2.0}, "jerk_weak_drive", "jerk_drive"),
    ],
)
def test_jerk_bar_findings(kw, code, replaces):
    c = one(analyse(synth.jerks(**kw), FPS, lift="jerk"))
    assert c[code] == "warn"
    if replaces:
        assert replaces not in c
    assert code not in one(analyse(synth.jerks(), FPS, lift="jerk"))


@pytest.mark.parametrize("dip, code, severity", [(0.26, "jerk_dip_deep", "warn"), (0.08, "jerk_dip_shallow", "info")])
def test_jerk_dip_depth_relative_to_stature(dip, code, severity):
    bar = synth.jerks(dip=dip)
    res = analyse(bar, FPS, synth.pose_for_rack(bar, rack="front"), lift="jerk")
    assert one(res)[code] == severity
    assert res.analysis.reps[0].metrics["jerk_dip_depth_pct_stature"] == pytest.approx(100 * dip / 1.69, abs=0.5)
    normal = synth.jerks()
    c = one(analyse(normal, FPS, synth.pose_for_rack(normal, rack="front"), lift="jerk"))
    assert c == CLEAN_JERK


def test_jerk_dip_depth_needs_stature():
    assert not {"jerk_dip_deep", "jerk_dip_shallow"} & set(one(analyse(synth.jerks(dip=0.26), FPS, lift="jerk")))


def test_push_press_is_measured_like_a_jerk_but_not_judged_by_jerk_norms():
    """A dip a jerk would be told off for: here it is stated, beside the jerk's value, and nothing more."""
    bar = synth.push_presses(reps=2, dip=0.26)
    pose = synth.pose_for_rack(bar, rack="front")
    res = analyse(bar, FPS, pose, lift="push_press")
    assert res.analysis.lift == "push_press" and len(res.analysis.reps) == 2
    as_jerk = analyse(bar, FPS, pose, lift="jerk").analysis.reps
    for r, j in zip(res.analysis.reps, as_jerk):
        assert codes(r) == dict.fromkeys(("press_dip", "press_dip_forward", "press_reversal", "press_drive"), "info")
        assert all(f.source == analysis.NO_PRESS_NORM and f.threshold.startswith("jerk: ") for f in r.findings if f.code != "path_deviation")
        assert codes(j)["jerk_dip_deep"] == "warn"
        assert r.metrics == {k: v for k, v in j.metrics.items() if k != "jerk_drop_to_catch_m"}  # nothing is dropped under
        assert r.events == j.events
    blind = analyse(bar, FPS, lift="push_press").analysis.reps[0]
    assert "press_dip" not in codes(blind) and "press_drive" in codes(blind)  # the lifter's height is not known
    oblique = analyse(synth.with_aspect(bar, 0.7), FPS, pose, lift="push_press").analysis.reps[0]
    assert "press_dip_forward" not in codes(oblique) and "press_dip" in codes(oblique)


def test_a_clean_behind_a_passer_by_is_still_a_rep():
    """The skeleton hops to someone in front for half the pull; the lifter never left the platform."""
    from oly_coach.trackers.pose import only_the_lifter

    bar = synth.repeat_from_floor(synth.clean(), 2)
    pose = synth.pose_for_pull(bar)
    second = analyse(bar, FPS, pose, lift="clean").analysis.reps[1]
    passing = PoseTrack(pose.xy_px.copy(), pose.conf)
    span = slice(second.start + 20, second.start + 80)
    passing.xy_px[span] = pose.xy_px[0] * 1.5 + np.stack([np.linspace(500, -200, 60), np.zeros(60)], axis=1)[:, None]
    assert len(analyse(bar, FPS, passing, lift="clean").analysis.reps) == 1  # taken for the lifter walking about
    res = analyse(bar, FPS, only_the_lifter(passing, FPS), lift="clean")
    assert [(r.start, r.end) for r in res.analysis.reps] == [
        (r.start, r.end) for r in analyse(bar, FPS, pose, lift="clean").analysis.reps]


def test_jerk_findings_in_a_clean_and_jerk_share_the_rep():
    bar = synth.clean_and_jerk()
    res = analyse(bar, FPS, synth.pose_for_pull(bar))
    rep = res.analysis.reps[0]
    assert rep.metrics["jerk_dip_depth_pct_stature"] == pytest.approx(10.0, abs=0.7)
    assert all(f.rep == 1 for f in rep.findings)
    assert rep.end == rep.events["jerk_end"]


# ---------------------------------------------------------------- squat


def test_squat_reps_counted():
    res = analyse(synth.squats(reps=3), FPS)
    assert res.analysis.lift == "back_squat"
    assert len(res.analysis.reps) == 3
    for i, r in enumerate(res.analysis.reps):
        assert r.index == i + 1 and all(f.rep == i + 1 for f in r.findings)
        assert r.metrics["depth_bar_travel_m"] == pytest.approx(0.55, abs=0.02)
        assert r.metrics["eccentric_time_s"] == pytest.approx(1.2, abs=0.15)
        assert r.metrics["concentric_time_s"] == pytest.approx(1.0, abs=0.15)
        assert r.metrics["mean_concentric_velocity_mps"] == pytest.approx(0.55, abs=0.08)
        assert codes(r) == CLEAN_SQUAT


@pytest.mark.parametrize("ascent, severity", [(STICK_INFO, "info"), (STICK_WARN, "warn")])
def test_squat_sticking_point(ascent, severity):
    res = analyse(synth.squats(reps=1, ascent=ascent), FPS)
    assert one(res)["sticking_point"] == severity
    m = res.analysis.reps[0].metrics
    assert m["sticking_velocity_mps"] < 0.2
    assert 0.10 < m["sticking_height_m"] < 0.25
    assert m["concentric_time_s"] == pytest.approx(1.3, abs=0.15)
    assert "sticking_point" not in one(analyse(synth.squats(reps=1), FPS))


def test_squat_that_grinds_below_the_stillness_threshold_is_still_a_rep():
    res = analyse(synth.squats(reps=1, ascent=GRIND), FPS, lift="back_squat")
    assert len(res.analysis.reps) == 1
    assert res.analysis.reps[0].metrics["concentric_time_s"] == pytest.approx(1.3, abs=0.15)
    assert one(res)["sticking_point"] == "warn"


def test_squat_bar_path_drift():
    res = analyse(synth.squats(reps=1, drift=0.12), FPS)
    c = one(res)
    assert c["bar_path_drift"] == "warn" and "bar_path" not in c
    m = res.analysis.reps[0].metrics
    assert m["bar_forward_at_bottom_m"] == pytest.approx(0.12, abs=0.01)
    assert m["bar_horizontal_range_m"] == pytest.approx(0.12, abs=0.02)
    finding = res.analysis.reps[0].findings[0]
    assert "forward at the bottom" in finding.message
    back = one(analyse(synth.squats(reps=1, drift=-0.12), FPS))
    assert back["bar_path_drift"] == "warn"


@pytest.mark.parametrize(
    "crouch, code, severity", [(1.0, "depth", "good"), (0.9, "depth_borderline", "info"), (0.8, "depth_high", "fault")]
)
def test_squat_depth(crouch, code, severity):
    bar = synth.squats(reps=1)
    res = analyse(bar, FPS, synth.pose_for_rack(bar, crouch_max=crouch))
    c = one(res)
    assert c[code] == severity
    assert len({"depth", "depth_borderline", "depth_high"} & set(c)) == 1
    below = res.analysis.reps[0].metrics["hip_below_knee_m"]
    assert (below > 0.02) if code == "depth" else (below < -0.03) if code == "depth_high" else (-0.03 <= below <= 0.02)


@pytest.mark.parametrize("joint", ["hip", "knee", "shoulder", "ankle"])
def test_squat_with_a_joint_never_seen_reports_no_depth_from_nan(joint):
    """The hip is often behind the plates. A NaN depth must not come out as 'good'."""
    bar = synth.squats(reps=1)
    pose = hide(synth.pose_for_rack(bar), [joint])
    if joint == "ankle":  # stature needs the ankles in a few frames
        pose.conf[:5] = 1.0
    res = analyse(bar, FPS, pose, lift="back_squat")
    c = one(res)
    assert finite_metrics(res)
    m = res.analysis.reps[0].metrics
    if joint in ("hip", "knee"):
        assert not {"depth", "depth_borderline", "depth_high"} & set(c)
        assert "hip_below_knee_m" not in m and "knee_angle_bottom_deg" not in m
    else:
        assert c["depth"] == "good"
    assert all(np.isfinite(f.value) for f in res.analysis.reps[0].findings)


def test_clean_squat_with_pose():
    bar = synth.squats(reps=2)
    res = analyse(bar, FPS, synth.pose_for_rack(bar))
    assert res.analysis.lift == "back_squat"
    for r in res.analysis.reps:
        assert codes(r) == CLEAN_SQUAT_POSE
        assert r.metrics["knee_angle_bottom_deg"] < 60
        assert r.metrics["torso_lean_bottom_deg"] == pytest.approx(35, abs=1)
        assert r.metrics["torso_tip_out_of_hole_deg"] == pytest.approx(0, abs=1)


def test_squat_hips_shoot_up():
    bar = synth.squats(reps=1)
    t = synth.times(bar)
    down = -synth.metric(bar)[1] / 0.55
    # 18 degrees more forward lean in the first 0.2 s out of the bottom (t = 2.2 s)
    lean = 10 + 25 * down + 18 * np.clip((t - 2.2) / 0.2, 0, 1) * np.clip((3.0 - t) / 0.4, 0, 1)
    res = analyse(bar, FPS, synth.pose_for_rack(bar, torso_lean=lean))
    c = one(res)
    assert c["hips_shoot_up"] == "warn"
    assert res.analysis.reps[0].metrics["torso_tip_out_of_hole_deg"] > 10
    assert set(c) - {"hips_shoot_up"} == set(CLEAN_SQUAT_POSE)


@pytest.mark.parametrize(
    "rack, lean_bottom, flagged",
    [("back", 80, True), ("back", 68, False), ("front", 68, True), ("front", 45, False)],
)
def test_squat_torso_forward_limit_depends_on_the_lift(rack, lean_bottom, flagged):
    """Torso minus shin lean: flagged above 25 degrees in a back squat, above 15 in a front squat."""
    bar = synth.squats(reps=1)
    down = -synth.metric(bar)[1] / 0.55
    res = analyse(bar, FPS, synth.pose_for_rack(bar, rack=rack, torso_lean=10 + (lean_bottom - 10) * down))
    assert res.analysis.lift == f"{rack}_squat"
    c = one(res)
    assert (c.get("torso_forward") == "info") == flagged
    finding = [f for f in res.analysis.reps[0].findings if f.code == "torso_forward"]
    if flagged:
        assert ("front rack" in finding[0].message) == (rack == "front")


@pytest.mark.parametrize("reps, noted", [(1, False), (2, False), (3, True), (5, True)])
def test_squat_velocity_loss_note_needs_three_reps(reps, noted):
    assert has_note(analyse(synth.squats(reps=reps), FPS), "Velocity loss across the set") == noted


def test_squat_velocity_loss_value():
    """Third rep takes twice as long to stand up: mean concentric velocity halves."""
    fast, slow = synth.squats(reps=2), synth.squats(reps=1, ascent=[(2.0, 0.55)])
    xf, yf = synth.metric(fast)
    xs, ys = synth.metric(slow)
    bar = synth.to_track(np.concatenate([xf, xs]), np.concatenate([yf, ys]), origin=(400.0, 300.0))
    res = analyse(bar, FPS, lift="back_squat")
    assert len(res.analysis.reps) == 3
    note = next(n for n in res.analysis.notes if n.startswith("Velocity loss"))
    assert 40 <= int(note.split(":")[1].split("%")[0]) <= 60


# -------------------------------------------------------- oblique camera


def _snatch_jumping_forward():
    bar = synth.snatch()[0]
    return bar, synth.pose_for_pull(bar, **body_fault("jump_forward", bar)), "snatch"


def _squat_drifting():
    bar = synth.squats(reps=1, drift=0.12)
    return bar, synth.pose_for_rack(bar), "back_squat"


OBLIQUE_CASES = {
    "snatch": lambda: (synth.pull(top_x=0.10, catch_x=0.05), None, "snatch"),
    "snatch_feet": _snatch_jumping_forward,
    "squat": _squat_drifting,
    "jerk": lambda: (synth.jerks(forward=0.08), None, "jerk"),
}


@pytest.mark.parametrize("case", list(OBLIQUE_CASES))
@pytest.mark.parametrize("aspect, oblique", [(1.0, False), (0.9, False), (0.8, True), (0.5, True)])
def test_oblique_view_drops_horizontal_findings(case, aspect, oblique):
    bar, pose, lift = OBLIQUE_CASES[case]()
    res = analyse(synth.with_aspect(bar, aspect), FPS, pose, lift=lift)
    found = set(one(res))
    assert has_note(res, "off side-on") == oblique
    if oblique:
        assert not found & HORIZONTAL
        assert found, "vertical findings are kept"
    else:
        assert found & HORIZONTAL
        assert found & (HORIZONTAL - {"trajectory_type", "bar_sweep", "bar_path"}), "the fault itself is reported"


def test_oblique_view_keeps_vertical_findings_and_metrics():
    bar = synth.pull(drop=0.30, tempo=2.0)
    side_on = analyse(bar, FPS, lift="snatch")
    oblique = analyse(synth.with_aspect(bar, 0.7), FPS, lift="snatch")
    assert one(oblique) == {"slow_pull": "warn", "large_drop": "warn"}
    a, b = side_on.analysis.reps[0].metrics, oblique.analysis.reps[0].metrics
    for name in ("peak_velocity_mps", "peak_height_m", "drop_to_catch_m", "pull_time_s"):
        assert b[name] == pytest.approx(a[name])
    # horizontal travel is still reported, corrected for foreshortening
    assert b["rearward_sweep_m"] == pytest.approx(a["rearward_sweep_m"] / 0.7, rel=0.02)
    assert oblique.bar.view_aspect == pytest.approx(0.7)


def test_oblique_note_states_the_angle():
    res = analyse(synth.with_aspect(synth.snatch()[0], 0.5), FPS)
    assert has_note(res, "about 60° off side-on")


def test_horizontal_set_only_names_real_codes():
    """Every code in HORIZONTAL is one analysis.py can actually emit (guards against typos), and so is every one
    with a rule for oblique cameras."""
    import inspect
    import re

    emitted = set(re.findall(r'Finding\(\s*"(\w+)"', inspect.getsource(analysis)))
    assert emitted >= HORIZONTAL
    assert analysis.OBLIQUE.keys() <= HORIZONTAL


# ---------------------------------------------------- the UNRELIABLE gate


def test_unreliable_when_the_plate_is_hardly_ever_seen(snatch_bar):
    """Confidence 0.35 is what the tracker gives frames carried by the wrists alone."""
    res = analyse(synth.with_conf(snatch_bar, 0.35), FPS)
    assert has_note(res, "UNRELIABLE")
    rep = res.analysis.reps[0]
    assert codes(rep) == {"trajectory_type": "info"}
    assert rep.metrics["peak_height_m"] == pytest.approx(1.25, abs=0.02)  # numbers are still reported


def test_unreliable_drops_faults_too():
    res = analyse(synth.with_conf(synth.pull(top_x=0.06, catch_x=0.05, drop=0.3), 0.35), FPS, lift="snatch")
    assert all(f.severity == "info" for f in res.analysis.reps[0].findings)


@pytest.mark.parametrize(
    "seen_fraction, unreliable, partial",
    [(0.0, True, False), (0.2, True, False), (0.4, False, True), (0.6, False, True), (0.8, False, False), (1.0, False, False)],
)
def test_plate_visibility_notes(seen_fraction, unreliable, partial, snatch_bar):
    conf = np.full(len(snatch_bar), 0.35)
    conf[np.arange(len(conf)) % 10 < round(seen_fraction * 10)] = 1.0
    res = analyse(synth.with_conf(snatch_bar, conf), FPS)
    assert has_note(res, "UNRELIABLE") == unreliable
    assert has_note(res, "A plate was visible in") == partial
    if not unreliable:
        assert one(res) == CLEAN_SNATCH


def test_visibility_is_judged_inside_reps_only(snatch_bar):
    """The plate is lost only while the lifter stands with the bar overhead after the lift: still reliable."""
    res0 = analyse(snatch_bar, FPS)
    end = res0.analysis.reps[0].end
    conf = np.ones(len(snatch_bar))
    conf[end + 1:] = 0.35
    res = analyse(synth.with_conf(snatch_bar, conf), FPS)
    assert not has_note(res, "UNRELIABLE") and not has_note(res, "A plate was visible in")

    start = res0.analysis.reps[0].start
    conf = np.full(len(snatch_bar), 0.35)
    conf[end + 1:] = 1.0  # and the other way round: seen while standing, then in only a fifth of the lift
    conf[start: start + (end - start) // 5] = 1.0
    assert has_note(analyse(synth.with_conf(snatch_bar, conf), FPS), "UNRELIABLE")


def test_a_lift_with_no_plate_in_view_is_not_a_rep(snatch_bar):
    """Hands rising with no plate anywhere near them is the lifter walking about, not a lift."""
    rep = analyse(snatch_bar, FPS).analysis.reps[0]
    conf = np.ones(len(snatch_bar))
    conf[rep.start: rep.end + 1] = 0.35
    res = analyse(synth.with_conf(snatch_bar, conf), FPS)
    assert res.analysis.reps == [] and has_note(res, "Ignored 1 movement that looked like a lift")
    # with hardly a plate in the whole clip there is nothing to tell them apart by: keep it, flagged
    res = analyse(synth.with_conf(snatch_bar, np.full(len(snatch_bar), 0.35)), FPS)
    assert len(res.analysis.reps) == 1 and has_note(res, "UNRELIABLE") and not has_note(res, "Ignored")


def test_unreliable_applies_to_squats():
    res = analyse(synth.with_conf(synth.squats(reps=3, drift=0.12), 0.35), FPS)
    assert has_note(res, "UNRELIABLE")
    assert all(codes(r) == {} for r in res.analysis.reps)


# ---------------------------------------------------- height and stature


def test_stature_comes_from_the_plate_scale(snatch_bar, snatch_pose):
    res = analyse(snatch_bar, FPS, snatch_pose)
    assert res.stature_m == pytest.approx(synth.STATURE, abs=0.03)
    assert not has_note(res, "Scale check")


def test_no_pose_means_no_stature_and_a_note(snatch_bar):
    res = analyse(snatch_bar, FPS, height_m=1.80)
    assert res.stature_m is None and res.angles is None
    assert has_note(res, "No pose available")
    assert res.analysis.facing == 1


def test_height_overrides_the_implied_stature(snatch_bar, snatch_pose):
    res = analyse(snatch_bar, FPS, snatch_pose, height_m=1.80)
    assert res.stature_m == 1.80
    assert res.stature_given
    assert not analyse(snatch_bar, FPS, snatch_pose).stature_given
    assert not analyse(snatch_bar, FPS, height_m=1.80).stature_given  # no pose: nothing to apply it to
    assert res.analysis.m_per_px == pytest.approx(synth.SCALE)  # bar scale is untouched


def test_height_rescales_body_measurements():
    """A lifter drawn at 70 % size (as if further from the lens than the plate), who is really 1.70 m."""
    bar = synth.snatch()[0]
    jump = 0.07 * (synth.times(bar) > 1.5)  # 7 cm at the plate's scale, 10 cm at the lifter's
    pose = synth.pose_for_pull(bar, body_scale=0.7, feet_dx=jump)
    plain = analyse(bar, FPS, pose, lift="snatch")
    fixed = analyse(bar, FPS, pose, lift="snatch", height_m=1.70)
    assert plain.stature_m == pytest.approx(0.7 * synth.STATURE, abs=0.03)
    assert plain.analysis.reps[0].metrics["foot_displacement_m"] == pytest.approx(0.07, abs=0.005)
    assert fixed.analysis.reps[0].metrics["foot_displacement_m"] == pytest.approx(0.10, abs=0.005)
    # bar metrics are the same either way
    for name in ("peak_height_m", "peak_velocity_mps", "rearward_sweep_m"):
        assert fixed.analysis.reps[0].metrics[name] == pytest.approx(plain.analysis.reps[0].metrics[name])


def test_height_sets_the_stature_used_for_the_jerk_dip():
    bar = synth.jerks()
    pose = synth.pose_for_rack(bar, rack="front")
    plain = analyse(bar, FPS, pose, lift="jerk")
    short = analyse(bar, FPS, pose, lift="jerk", height_m=1.20)
    assert plain.analysis.reps[0].metrics["jerk_dip_depth_pct_stature"] == pytest.approx(10.0, abs=0.7)
    assert short.analysis.reps[0].metrics["jerk_dip_depth_pct_stature"] == pytest.approx(100 * 0.17 / 1.20, abs=0.7)
    assert "jerk_dip_deep" in one(short) and "jerk_dip_deep" not in one(plain)


def test_height_does_not_leak_into_the_next_call(snatch_bar):
    bar = snatch_bar
    jump = 0.07 * (synth.times(bar) > 1.5)
    pose = synth.pose_for_pull(bar, body_scale=0.7, feet_dx=jump)
    analyse(bar, FPS, pose, lift="snatch", height_m=1.70)
    again = analyse(bar, FPS, pose, lift="snatch")
    assert again.analysis.reps[0].metrics["foot_displacement_m"] == pytest.approx(0.07, abs=0.005)


def test_consecutive_calls_with_different_heights_are_independent(snatch_bar):
    bar = snatch_bar
    pose = synth.pose_for_pull(bar, body_scale=0.7, feet_dx=0.07 * (synth.times(bar) > 1.5))

    def jump(height_m):
        return analyse(bar, FPS, pose, lift="snatch", height_m=height_m).analysis.reps[0].metrics["foot_displacement_m"]

    tall, short, plain = jump(2.00), jump(1.50), jump(None)
    assert tall == pytest.approx(0.07 * 2.00 / (0.7 * synth.STATURE), abs=0.005)
    assert short == pytest.approx(tall * 1.50 / 2.00)
    assert plain == pytest.approx(0.07, abs=0.005)
    assert (jump(None), jump(1.50), jump(2.00)) == (plain, short, tall)  # any order, same answers
    assert not hasattr(analysis, "_BODY_SCALE")  # the scale is passed down, not kept on the module


def test_consecutive_squat_calls_with_different_heights_are_independent():
    bar = synth.squats(reps=1)
    pose = synth.pose_for_rack(bar, body_scale=0.7)

    def below(height_m):
        return analyse(bar, FPS, pose, lift="back_squat", height_m=height_m).analysis.reps[0].metrics["hip_below_knee_m"]

    tall, plain, short = below(2.00), below(None), below(1.50)
    assert plain > 0
    assert short == pytest.approx(tall * 1.50 / 2.00)
    assert plain == pytest.approx(tall * 0.7 * synth.STATURE / 2.00, rel=0.03)
    assert (below(1.50), below(None), below(2.00)) == (short, plain, tall)


def test_rep_helpers_default_to_the_plate_scale(snatch_bar, snatch_pose):
    """_pull and _squat take the body scale as an argument; left out, it is the plate scale."""
    res = analyse(snatch_bar, FPS, snatch_pose, lift="snatch")
    rep = res.analysis.reps[0]
    m, _ = analysis._pull(rep.events, res.bar, res.angles, snatch_pose, "snatch")
    assert m == pytest.approx({k: v for k, v in rep.metrics.items() if not k.startswith("path_max")})
    m2, _ = analysis._pull(rep.events, res.bar, res.angles, snatch_pose, "snatch", body_scale=2 * res.bar.m_per_px)
    assert m2["foot_displacement_m"] == pytest.approx(2 * m["foot_displacement_m"], abs=1e-9)


@pytest.mark.parametrize("body_scale, noted", [(0.7, True), (1.0, False), (1.3, True)])
def test_scale_check_note_for_implausible_stature(body_scale, noted):
    bar = synth.jerks()
    pose = synth.pose_for_rack(bar, rack="front", body_scale=body_scale)
    res = analyse(bar, FPS, pose, lift="jerk")
    assert has_note(res, "Scale check") == noted
    if noted:
        assert has_note(res, "not the 450 mm plate rim")
        assert not has_note(analyse(bar, FPS, pose, lift="jerk", height_m=1.70), "Scale check")


def test_scale_check_note_blames_the_camera_angle_when_oblique():
    bar = synth.jerks()
    pose = synth.pose_for_rack(bar, rack="front", body_scale=0.7)
    res = analyse(synth.with_aspect(bar, 0.7), FPS, pose, lift="jerk")
    assert has_note(res, "Scale check") and has_note(res, "--height-cm")


# ----------------------------------------------------------- bookkeeping


def test_detected_lift_note_only_when_auto_detected(snatch_bar):
    assert has_note(analyse(snatch_bar, FPS), "Detected lift: snatch")
    assert not has_note(analyse(snatch_bar, FPS, lift="snatch"), "Detected lift")


@pytest.mark.parametrize("lift", LIFTS)
def test_no_rep_found_is_reported_not_raised(lift):
    t = np.arange(0, 4, 1 / FPS)
    bar = synth.to_track(0 * t, 0.05 * np.sin(2 * np.pi * 0.5 * t))
    res = analyse(bar, FPS, lift=lift)
    assert res.analysis.reps == [] and res.analysis.lift == lift
    assert has_note(res, "No complete rep was found")
    assert not has_note(res, "UNRELIABLE")


def test_wrong_lift_forced_gives_no_reps():
    res = analyse(synth.squats(reps=3), FPS, lift="snatch")
    assert res.analysis.reps == [] and has_note(res, "No complete rep")


@pytest.mark.parametrize("build", [lambda: synth.snatch()[0], synth.clean_and_jerk, synth.squats, synth.jerks],
                         ids=["snatch", "clean_and_jerk", "squat", "jerk"])
def test_result_is_self_consistent(build):
    bar = build()
    res = analyse(bar, FPS)
    an = res.analysis
    assert an.fps == FPS and an.m_per_px == pytest.approx(synth.SCALE) and an.facing == 1
    assert len(res.bar.t) == len(bar)
    for i, r in enumerate(an.reps):
        assert r.index == i + 1
        assert 0 <= r.start < r.end < len(bar)
        assert all(r.start <= frame <= r.end for frame in r.events.values())
        assert all(isinstance(v, float) and np.isfinite(v) for v in r.metrics.values())


@pytest.mark.parametrize("reps", [2, 3])
def test_multi_rep_snatch_set(reps):
    res = analyse(synth.repeat_from_floor(synth.snatch()[0], reps), FPS)
    assert res.analysis.lift == "snatch" and len(res.analysis.reps) == reps
    for r in res.analysis.reps:
        assert codes(r) == CLEAN_SNATCH
        assert r.metrics["peak_height_m"] == pytest.approx(1.25, abs=0.02)


def test_analysis_tolerates_tracker_noise_and_dropouts():
    bar, truth = synth.snatch()
    rng = np.random.default_rng(3)
    noisy = synth.with_conf(bar, 1.0)
    noisy.xy_px += rng.normal(0, 0.7, noisy.xy_px.shape)  # ~3 mm of jitter
    noisy.xy_px[70:76] = np.nan  # lost for 0.1 s mid-pull
    noisy.conf[70:76] = 0.0
    noisy.xy_px[150] += (80.0, 80.0)  # one wild frame
    res = analyse(noisy, FPS)
    assert res.analysis.lift == "snatch" and len(res.analysis.reps) == 1
    m = res.analysis.reps[0].metrics
    assert m["peak_height_m"] == pytest.approx(truth["peak"], abs=0.03)
    assert m["net_horizontal_m"] == pytest.approx(truth["catch_x"], abs=0.02)


def test_a_lift_with_the_lifter_off_the_platform_is_not_a_rep():
    """The lifter walking up to the phone lifts their hands past the lens; their feet give it away."""
    x, y = synth.metric(synth.snatch()[0])
    bar = synth.to_track(x, y)
    pose = synth.pose_for_pull(bar)
    assert len(analyse(bar, FPS, pose).analysis.reps) == 1
    rep = analyse(bar, FPS, pose).analysis.reps[0]
    walking = PoseTrack(pose.xy_px.copy(), pose.conf)
    stature = np.nanmedian(pose.point("l_ankle")[:, 1] - pose.point("head")[:, 1])
    for name in ("l_ankle", "r_ankle"):
        walking.xy_px[rep.start + 5: rep.start + 25, KP[name], 1] += 0.5 * stature
    res = analyse(bar, FPS, walking, lift="snatch")
    assert res.analysis.reps == [] and has_note(res, "away from the platform")
    assert analyse(bar, FPS, walking).analysis.lift != "snatch"  # nor do the rules take it for a pull


def clean_and_two_jerks():
    """A clean and jerk, the bar lowered to the shoulders, and a second jerk from there."""
    t = np.arange(0, 12.0, 1 / synth.FPS)
    y = synth._curve([(0, 0), (0.5, 0), (1.0, 0.40), (1.3, 0.85), (1.45, 0.95), (1.70, 0.80), (1.9, 0.80), (2.8, 1.25),
                      (4.5, 1.25), (4.85, 1.08), (5.1, 1.45), (5.25, 1.62), (5.45, 1.55), (5.6, 1.55), (6.3, 1.85),
                      (7.0, 1.85), (7.6, 1.25), (8.6, 1.25), (8.95, 1.08), (9.2, 1.45), (9.35, 1.62), (9.55, 1.55),
                      (9.7, 1.55), (10.4, 1.85), (12.0, 1.85)], t)
    return synth.to_track(np.zeros_like(t), y), t


def test_a_second_jerk_after_a_clean_and_jerk_is_a_rep_of_its_own(tmp_path):
    from oly_coach import report

    bar, t = clean_and_two_jerks()
    res = analyse(bar, synth.FPS, None, lift="clean_and_jerk")
    first, second = res.analysis.reps
    assert "liftoff" in first.events and "jerk_end" in first.events
    assert set(second.events) == {"jerk_dip_start", "jerk_dip_bottom", "jerk_peak_velocity", "jerk_peak_height",
                                  "jerk_catch", "jerk_end"}
    assert t[second.events["jerk_dip_bottom"]] == pytest.approx(8.95, abs=0.1) and first.end < second.start
    assert (second.index, first.index) == (2, 1) and second.metrics  # judged as a jerk
    md, _ = report.write(res, tmp_path, title="clip")
    assert "## Rep 2" in md.read_text(encoding="utf-8")

    # one jerk only: nothing is invented from the bar being held overhead and lowered
    assert len(analyse(synth.clean_and_jerk(), synth.FPS, None, lift="clean_and_jerk").analysis.reps) == 1
    assert len(analyse(bar, synth.FPS, None, lift="clean").analysis.reps) == 1  # and only where a jerk is expected


# ------------------------------------------------------------------ the bar's scale from the lifter's height


def test_height_sets_the_bars_scale_when_the_track_is_at_the_lifters_depth(snatch_bar, snatch_pose):
    """A plate that reads 10% small makes every distance 10% short; the lifter's height puts it right."""
    from oly_coach.trackers.barbell import stature_px

    true_scale = analyse(snatch_bar, FPS, snatch_pose).bar.m_per_px
    height = stature_px(snatch_pose) * true_scale
    small = BarTrack(snatch_bar.xy_px, snatch_bar.radius_px / 0.9, snatch_bar.conf, snatch_bar.aspect)  # scale reads 0.9 of true
    plain = analyse(small, FPS, snatch_pose, lift="snatch")
    assert plain.bar.m_per_px == pytest.approx(0.9 * true_scale) and plain.plate_m_per_px is None

    kept = analyse(small, FPS, snatch_pose, lift="snatch", height_m=height)  # a track at a plate's own depth keeps its scale
    assert kept.bar.m_per_px == pytest.approx(0.9 * true_scale) and kept.plate_m_per_px is None and kept.stature_given

    small.at_lifter = True
    fixed = analyse(small, FPS, snatch_pose, lift="snatch", height_m=height)
    assert fixed.bar.m_per_px == pytest.approx(true_scale) and fixed.plate_m_per_px == pytest.approx(0.9 * true_scale)
    a, b = plain.analysis.reps[0].metrics["peak_velocity_mps"], fixed.analysis.reps[0].metrics["peak_velocity_mps"]
    assert b / a == pytest.approx(1 / 0.9, rel=0.01)
    assert not any(n.startswith("Scale check") for n in fixed.analysis.notes)  # 10% apart is not alarming
    assert analyse(small, FPS, snatch_pose, lift="snatch").bar.m_per_px == pytest.approx(0.9 * true_scale)  # no height given

    way_off = BarTrack(snatch_bar.xy_px, snatch_bar.radius_px / 0.6, snatch_bar.conf, snatch_bar.aspect, at_lifter=True)
    notes = analyse(way_off, FPS, snatch_pose, lift="snatch", height_m=height).analysis.notes
    assert any(n.startswith("Scale check: distances and speeds are scaled to the height given") for n in notes)


# ------------------------------------------------------------------ failed attempts


def _arms(pose: PoseTrack, frames: slice, bend: float, sides: str = "lr") -> PoseTrack:
    """Put the elbows `bend` arm-lengths off the shoulder-wrist line in those frames (0 = straight arms)."""
    xy = pose.xy_px.copy()
    for s in sides:
        sh, wr = xy[frames, KP[f"{s}_shoulder"]], xy[frames, KP[f"{s}_wrist"]]
        xy[frames, KP[f"{s}_elbow"]] = (sh + wr) / 2 + (bend * np.linalg.norm(wr - sh, axis=1))[:, None] * np.array([1.0, 0.0])
    return PoseTrack(xy, pose.conf.copy())


def test_an_attempt_that_never_locks_out_is_a_failed_attempt_not_a_rep():
    from oly_coach import report

    bar = synth.push_presses(reps=4)
    pose = _arms(synth.pose_for_rack(bar, rack="front"), slice(None), 0.0)  # arms straight throughout
    good = analyse(bar, FPS, pose, lift="push_press")
    assert len(good.analysis.reps) == 4 and not any(r.failed for r in good.analysis.reps)

    last = good.analysis.reps[-1]
    end = last.events["jerk_end"]
    low = BarTrack(bar.xy_px.copy(), bar.radius_px, bar.conf, bar.aspect)
    k = good.bar
    low.xy_px[last.events["jerk_peak_velocity"]:, 1] += 0.14 / k.m_per_px  # the last one stops 14 cm short
    bent = _arms(pose, slice(end - 20, end + 20), 0.45)
    res = analyse(low, FPS, bent, lift="push_press")
    failed = [r for r in res.analysis.reps if r.failed]
    assert [r.index for r in failed] == [res.analysis.reps[-1].index]
    f = failed[0].findings[0]
    assert (f.code, f.severity) == ("missed_lockout", "fault") and "not counted as a rep" in f.message and "cm below" in f.message
    assert failed[0].metrics["lockout_elbow_deg"] < 160
    text = report.to_markdown(res)
    assert f"**Reps found:** {len(res.analysis.reps) - 1} (and 1 failed attempt)" in text and "(failed attempt)" in text
    assert report.to_dict(res)["reps"][-1]["failed"] is True

    # one arm reading bent (it points at the camera) is not a miss, and neither are bent arms with the bar at full height
    assert not any(r.failed for r in analyse(low, FPS, _arms(pose, slice(end - 20, end + 20), 0.45, "l"), lift="push_press").analysis.reps)
    assert not any(r.failed for r in analyse(bar, FPS, bent, lift="push_press").analysis.reps)
    # with fewer than three reps there is nothing to compare the bar's height with, so nothing is failed
    two = synth.push_presses(reps=2)
    assert not any(r.failed for r in analyse(two, FPS, _arms(synth.pose_for_rack(two, rack="front"), slice(None), 0.45),
                                             lift="push_press").analysis.reps)
