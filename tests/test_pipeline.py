import numpy as np
import pytest

from oly_coach.analysis import analyse
from oly_coach.signal import fill_gaps
from oly_coach.trackers.barbell import track_bar

from . import synth


def codes(rep):
    return {f.code: f.severity for f in rep.findings}


def test_fill_gaps_respects_max_gap():
    x = np.array([0.0, np.nan, 2.0, np.nan, np.nan, np.nan, 6.0])
    assert np.allclose(fill_gaps(x), [0, 1, 2, 3, 4, 5, 6])
    out = fill_gaps(x, max_gap=2)
    assert out[1] == 1 and np.isnan(out[3:6]).all()


def test_scale_from_plate():
    bar, _ = synth.snatch()
    res = analyse(bar, synth.FPS)
    assert res.analysis.m_per_px == pytest.approx(synth.SCALE)


def test_snatch_metrics_match_ground_truth():
    bar, truth = synth.snatch()
    res = analyse(bar, synth.FPS)
    assert res.analysis.lift == "snatch"
    assert len(res.analysis.reps) == 1
    m = res.analysis.reps[0].metrics
    assert m["peak_height_m"] == pytest.approx(truth["peak"], abs=0.02)
    assert m["drop_to_catch_m"] == pytest.approx(truth["drop"], abs=0.02)
    assert m["rearward_sweep_m"] == pytest.approx(0.06, abs=0.015)
    assert m["net_horizontal_m"] == pytest.approx(truth["catch_x"], abs=0.015)
    assert 1.5 < m["peak_velocity_mps"] < 3.5
    c = codes(res.analysis.reps[0])
    assert "caught_forward" not in c and c["bar_sweep"] == "good"


def test_snatch_caught_forward_is_flagged():
    bar, _ = synth.snatch(caught_forward=True)
    res = analyse(bar, synth.FPS, lift="snatch")
    assert codes(res.analysis.reps[0])["caught_forward"] == "fault"


def test_snatch_large_drop_is_flagged():
    bar, _ = synth.snatch(drop=0.30)
    res = analyse(bar, synth.FPS, lift="snatch")
    assert codes(res.analysis.reps[0])["large_drop"] == "warn"


def test_facing_left_gives_same_metrics():
    bar, truth = synth.snatch()
    mirrored = synth.to_track(*_metric(bar), facing=-1)
    from oly_coach.kinematics import bar_kinematics

    k = bar_kinematics(mirrored, synth.FPS, facing=-1)
    assert k.x.min() == pytest.approx(truth["catch_x"], abs=0.015)


def _metric(bar):
    x = (bar.xy_px[:, 0] - bar.xy_px[0, 0]) * synth.SCALE
    y = -(bar.xy_px[:, 1] - bar.xy_px[0, 1]) * synth.SCALE
    return x, y


def test_clean_and_jerk_detected_with_jerk_events():
    res = analyse(synth.clean_and_jerk(), synth.FPS)
    assert res.analysis.lift == "clean_and_jerk"
    rep = res.analysis.reps[0]
    assert rep.metrics["jerk_dip_depth_m"] == pytest.approx(0.17, abs=0.03)
    assert rep.events["catch"] < rep.events["jerk_dip_start"] < rep.events["jerk_catch"]


def test_squat_reps_counted():
    res = analyse(synth.squats(reps=3), synth.FPS)
    assert res.analysis.lift == "back_squat"
    assert len(res.analysis.reps) == 3
    for r in res.analysis.reps:
        assert r.metrics["depth_bar_travel_m"] == pytest.approx(0.55, abs=0.02)
        assert r.metrics["eccentric_time_s"] == pytest.approx(1.2, abs=0.15)


def test_bar_tracker_follows_plate_without_pose():
    frames, truth = synth.plate_frames()
    bar = track_bar(frames)
    seen = bar.conf > 0.5
    assert seen.mean() > 0.9
    err = np.linalg.norm(bar.xy_px[seen] - truth[seen], axis=1)
    assert np.median(err) < 3.0
    assert np.median(bar.radius_px[seen]) == pytest.approx(40, abs=3)
