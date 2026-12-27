from pathlib import Path

import numpy as np
import pytest

from oly_coach import liftclass
from oly_coach.liftclass import FEATURE_NAMES, LiftClassifier, features, find_model
from oly_coach.types import KP, LIFTS, PoseTrack

from . import synth

FPS = synth.FPS
# as sklearn stores them (sorted) for the labels in training/train_lift_classifier.py
CLASSES = ["back_squat", "clean", "clean_and_jerk", "front_squat", "jerk", "press", "pull", "snatch"]


def write_model(path: Path, favour: str | None = None, prob: float = 0.9, **arrays) -> Path:
    """A lift_classifier.npz laid out as the training script saves it.

    The weights are zero, so every pose gets the same answer: `favour` with probability `prob`
    (all classes equal without it). Pass arrays by name to replace or add any of them.
    """
    n, k = len(FEATURE_NAMES), len(CLASSES)
    intercept = np.zeros(k)
    if favour is not None:
        intercept[CLASSES.index(favour)] = np.log((k - 1) * prob / (1 - prob))
    saved = {"classes": np.array(CLASSES), "mean": np.zeros(n), "scale": np.ones(n), "coef": np.zeros((k, n)),
             "intercept": intercept, "features": np.array(FEATURE_NAMES)} | arrays
    np.savez(path, **{name: a for name, a in saved.items() if a is not None})
    return path


def feature(x: np.ndarray, name: str) -> float:
    return float(x[FEATURE_NAMES.index(name)])


def without(pose: PoseTrack, *parts: str) -> PoseTrack:
    """The same pose with every keypoint whose name ends in one of `parts` at low confidence."""
    conf = pose.conf.copy()
    for name, i in KP.items():
        if name.endswith(parts):
            conf[:, i] = 0.1
    return PoseTrack(pose.xy_px.copy(), conf)


@pytest.fixture(scope="module")
def poses(snatch_pose) -> dict[str, PoseTrack]:
    return {
        "snatch": snatch_pose,
        "clean": synth.pose_for_pull(synth.clean()),
        "clean_and_jerk": synth.pose_for_pull(synth.clean_and_jerk()),
        "back_squat": synth.pose_for_rack(synth.squats(), rack="back"),
        "front_squat": synth.pose_for_rack(synth.squats(), rack="front"),
        "jerk": synth.pose_for_rack(synth.jerks(), rack="front"),
    }


# ----------------------------------------------------------------- features


def test_classes_cover_every_analysable_lift():
    """A push press is learnt as a jerk (`segment.pressed_out` tells them apart), so it has no class of its own."""
    assert set(LIFTS) - set(CLASSES) == {"push_press"} and set(CLASSES) - set(LIFTS) == {"press", "pull"}


def test_feature_names_are_unique():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


@pytest.mark.parametrize("lift", ["snatch", "clean", "clean_and_jerk", "back_squat", "front_squat", "jerk"])
def test_features_are_complete_and_finite(poses, lift):
    x = features(poses[lift], FPS)
    assert x is not None and x.shape == (len(FEATURE_NAMES),) and x.dtype == np.float64
    assert np.isfinite(x).all()
    zones = [feature(x, n) for n in ("t_floor", "t_mid", "t_rack", "t_overhead")]
    assert sum(zones) == pytest.approx(1.0) and all(0 <= z <= 1 for z in zones)


def test_features_describe_the_movement(poses):
    x = {name: features(p, FPS) for name, p in poses.items()}
    # hands start at the floor in the pulls and never get there in the squats and the jerk
    assert all(feature(x[n], "t_floor") > 0.1 and feature(x[n], "rises_from_floor") == 1
               for n in ("snatch", "clean", "clean_and_jerk"))
    assert all(feature(x[n], "t_floor") == 0 and feature(x[n], "rises_from_floor") == 0
               for n in ("back_squat", "front_squat", "jerk"))
    # overhead in the snatch and the jerks, not in the clean or the squats
    assert all(feature(x[n], "t_overhead") > 0.2 and feature(x[n], "time_held_overhead") > 1.0
               for n in ("snatch", "clean_and_jerk", "jerk"))
    assert all(feature(x[n], "t_overhead") == 0 for n in ("clean", "back_squat", "front_squat"))
    assert feature(x["jerk"], "rack_to_overhead") == 1 and feature(x["back_squat"], "rack_to_overhead") == 0
    # three squats: three dips of the hands below the rack band, and hips that go low
    assert feature(x["back_squat"], "rack_dips") == 3
    assert feature(x["back_squat"], "hip_p25") < feature(x["jerk"], "hip_p25") - 0.2
    assert feature(x["back_squat"], "knee_p5") < 60 < feature(x["jerk"], "knee_p5")
    # the rack position is what tells the two squats apart: elbows up in front, or down behind
    assert feature(x["front_squat"], "elbow_rise_rack") > feature(x["back_squat"], "elbow_rise_rack") + 0.2


@pytest.mark.parametrize("scale, shift", [(0.5, (0.0, 0.0)), (3.0, (0.0, 0.0)), (1.0, (300.0, -120.0)),
                                           (1.7, (-250.0, 75.0))])
@pytest.mark.parametrize("lift", ["snatch", "back_squat"])
def test_features_ignore_pixel_scale_and_position(poses, lift, scale, shift):
    pose = poses[lift]
    moved = PoseTrack(pose.xy_px * scale + np.array(shift), pose.conf.copy())
    assert features(moved, FPS) == pytest.approx(features(pose, FPS), rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("parts", [("hip", "pelvis"), ("knee",), ("elbow",), ("shoulder", "neck"), ("toe", "heel"),
                                   ("r_wrist", "r_ankle", "r_hip", "r_knee", "r_elbow", "r_shoulder")])
def test_features_stay_finite_without_some_keypoints(snatch_pose, parts):
    x = features(without(snatch_pose, *parts), FPS)
    assert x is not None and x.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(x).all()


def test_hip_features_fall_back_when_the_hips_are_never_seen(snatch_pose):
    x = features(without(snatch_pose, "hip"), FPS)
    assert [feature(x, n) for n in ("hip_p50", "hip_range", "hand_hip_corr")] == [0.0, 0.0, 0.0]
    assert feature(x, "hip_low_at_rack") == 0.5 and feature(x, "hip_low_overhead") == 0.5
    full = features(snatch_pose, FPS)
    assert feature(x, "hand_range") == pytest.approx(feature(full, "hand_range"))


@pytest.mark.parametrize("parts", [("wrist",), ("ankle",), ("head",)])
def test_no_features_without_the_keypoints_everything_hangs_on(snatch_pose, parts):
    assert features(without(snatch_pose, *parts), FPS) is None


def test_features_survive_flickering_keypoints(snatch_pose):
    rng = np.random.default_rng(0)
    conf = np.where(rng.random(snatch_pose.conf.shape) < 0.3, 0.05, snatch_pose.conf)
    x = features(PoseTrack(snatch_pose.xy_px.copy(), conf), FPS)
    assert x is not None and np.isfinite(x).all()
    # short dropouts are interpolated, so the picture of the lift barely changes
    full = features(snatch_pose, FPS)
    for name in ("hand_p50", "hand_range", "t_overhead", "hip_p50"):
        assert feature(x, name) == pytest.approx(feature(full, name), abs=0.05)


def test_long_dropouts_are_left_out_not_bridged(snatch_pose):
    conf = snatch_pose.conf.copy()
    conf[60:150] = 0.0  # 1.5 s with nobody found: longer than the half second that is interpolated
    x = features(PoseTrack(snatch_pose.xy_px.copy(), conf), FPS)
    assert x is not None and np.isfinite(x).all()


@pytest.mark.parametrize("n", [0, 1, 30, int(2 * FPS) - 1])
def test_clips_under_two_seconds_give_no_features(snatch_pose, n):
    assert features(PoseTrack(snatch_pose.xy_px[:n], snatch_pose.conf[:n]), FPS) is None


def test_two_seconds_is_enough(snatch_pose):
    n = int(2 * FPS)
    x = features(PoseTrack(snatch_pose.xy_px[:n], snatch_pose.conf[:n]), FPS)
    assert x is not None and x.shape == (len(FEATURE_NAMES),) and np.isfinite(x).all()


def test_frames_away_from_the_platform_do_not_count(snatch_pose):
    """Walking in from nearer the camera first: those frames are ignored, so the features do not move."""
    walk = snatch_pose.xy_px[:40] + np.array([0.0, 150.0])
    pose = PoseTrack(np.concatenate([walk, snatch_pose.xy_px]), np.concatenate([snatch_pose.conf[:40], snatch_pose.conf]))
    assert features(pose, FPS) == pytest.approx(features(snatch_pose, FPS), abs=1e-6)


# --------------------------------------------------------------- classifier


def test_classifier_round_trip(tmp_path, poses):
    """Weights on one feature: time overhead says snatch, none of it says back squat."""
    k, n = len(CLASSES), len(FEATURE_NAMES)
    coef = np.zeros((k, n))
    col = FEATURE_NAMES.index("t_overhead")
    coef[CLASSES.index("snatch"), col], coef[CLASSES.index("back_squat"), col] = 4.0, -4.0
    mean, scale = np.zeros(n), np.ones(n)
    mean[col], scale[col] = 0.2, 0.1
    clf = LiftClassifier(write_model(tmp_path / "m.npz", coef=coef, mean=mean, scale=scale))
    assert clf.classes == CLASSES

    for lift in ("snatch", "back_squat"):
        name, p = clf.predict(poses[lift], FPS)
        assert name == lift and 0.0 <= p <= 1.0
        z = 4.0 * (feature(features(poses[lift], FPS), "t_overhead") - 0.2) / 0.1  # the two non-zero logits are +-z
        assert p == pytest.approx(np.exp(abs(z)) / (np.exp(z) + np.exp(-z) + k - 2))
        assert p > 0.9


@pytest.mark.parametrize("favour, prob", [("pull", 0.93), ("clean_and_jerk", 0.6), ("press", 0.2)])
def test_classifier_intercepts_set_the_probability(tmp_path, snatch_pose, favour, prob):
    name, p = LiftClassifier(write_model(tmp_path / "m.npz", favour, prob)).predict(snatch_pose, FPS)
    assert name == favour and p == pytest.approx(prob)


def test_classifier_survives_extreme_weights(tmp_path, snatch_pose):
    coef = np.zeros((len(CLASSES), len(FEATURE_NAMES)))
    coef[CLASSES.index("jerk")] = 1e6
    coef[CLASSES.index("clean")] = -1e6
    name, p = LiftClassifier(write_model(tmp_path / "m.npz", coef=coef)).predict(snatch_pose, FPS)
    assert name in ("jerk", "clean") and p == pytest.approx(1.0)


def test_predict_is_none_when_there_are_no_features(tmp_path, snatch_pose):
    clf = LiftClassifier(write_model(tmp_path / "m.npz", "snatch"))
    assert clf.predict(PoseTrack(snatch_pose.xy_px[:30], snatch_pose.conf[:30]), FPS) is None
    assert clf.predict(without(snatch_pose, "wrist"), FPS) is None
    assert clf.predict(PoseTrack(np.zeros((0, len(KP), 2)), np.zeros((0, len(KP)))), FPS) is None


def test_model_without_a_feature_list_still_loads(tmp_path, snatch_pose):
    clf = LiftClassifier(write_model(tmp_path / "m.npz", "clean", 0.8, features=None))
    assert clf.predict(snatch_pose, FPS) == ("clean", pytest.approx(0.8))


@pytest.mark.parametrize("arrays", [
    {"features": np.array(FEATURE_NAMES[::-1])},  # same features, another order
    {"features": np.array(FEATURE_NAMES[:-1])},
    {"features": None, "coef": np.zeros((len(CLASSES), len(FEATURE_NAMES) + 1))},
    {"coef": np.zeros((len(CLASSES) - 1, len(FEATURE_NAMES)))},
])
def test_model_from_other_features_is_refused(tmp_path, arrays):
    with pytest.raises(ValueError, match="different features"):
        LiftClassifier(write_model(tmp_path / "m.npz", **arrays))


def test_model_file_is_not_left_open(tmp_path):
    path = write_model(tmp_path / "m.npz")
    LiftClassifier(path)
    path.unlink()  # fails on Windows while a handle is open
    assert not path.exists()


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(OSError):
        LiftClassifier(tmp_path / "nope.npz")


# --------------------------------------------------------------- find_model


@pytest.fixture
def nowhere(tmp_path, monkeypatch):
    """An empty working directory and home, and no environment variable: no model can be found."""
    cwd, home = tmp_path / "cwd", tmp_path / "home"
    cwd.mkdir()
    home.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(liftclass.Path, "home", lambda: home)
    monkeypatch.delenv("OLY_COACH_LIFT_MODEL", raising=False)
    return cwd, home


def test_find_model_is_none_when_nothing_exists(nowhere):
    assert find_model() is None


def test_find_model_ignores_an_env_var_that_points_nowhere(nowhere, tmp_path, monkeypatch):
    monkeypatch.setenv("OLY_COACH_LIFT_MODEL", str(tmp_path / "missing.npz"))
    assert find_model() is None
    monkeypatch.setenv("OLY_COACH_LIFT_MODEL", "")
    assert find_model() is None


def test_find_model_order(nowhere, tmp_path, monkeypatch):
    cwd, home = nowhere
    cached = home / ".cache" / "oly-coach" / "lift_classifier.npz"
    cached.parent.mkdir(parents=True)
    write_model(cached)
    assert find_model() == cached

    (cwd / "models").mkdir()
    write_model(cwd / "models" / "lift_classifier.npz")
    found = find_model()
    assert found == Path("models/lift_classifier.npz") and found.resolve() == (cwd / "models" / "lift_classifier.npz").resolve()

    chosen = write_model(tmp_path / "chosen.npz")
    monkeypatch.setenv("OLY_COACH_LIFT_MODEL", str(chosen))
    assert find_model() == chosen
    assert LiftClassifier(find_model()).classes == CLASSES
