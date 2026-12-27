import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from oly_coach import cli, liftclass, video
from oly_coach.types import LIFTS

from . import synth
from .test_liftclass import write_model

FPS = synth.FPS


@pytest.fixture(autouse=True)
def no_lift_model(monkeypatch):
    """A lift classifier trained on this machine must not decide what these tests see."""
    monkeypatch.setattr(liftclass, "find_model", lambda: None)


# ------------------------------------------------------------ argument parsing


@pytest.fixture
def parsed(monkeypatch):
    """Run cli.main with the two commands stubbed out; returns what they were called with."""
    calls = []

    def stub(name):
        def fn(args):
            calls.append((name, args))
            return 0

        return fn

    monkeypatch.setattr(cli, "analyze", stub("analyze"))
    monkeypatch.setattr(cli, "batch", stub("batch"))

    def run(*argv) -> argparse.Namespace:
        assert cli.main(list(argv)) == 0
        name, args = calls[-1]
        assert name == argv[0]
        return args

    return run


def test_analyze_defaults(parsed):
    a = parsed("analyze", "clip.mp4")
    assert a.video == "clip.mp4" and a.cmd == "analyze"
    assert a.lift is None and a.height_cm is None and a.out is None
    assert a.device == "auto" and a.pose_model == "balanced"
    assert not (a.no_pose or a.no_video or a.retrack or a.classical or a.cloud or a.show or a.quiet or a.no_classifier)
    assert a.cloud_every == 2


def test_analyze_all_options(parsed):
    a = parsed("analyze", "my clip.mp4", "--lift", "front_squat", "--height-cm", "172.5", "--out", "o", "--device", "cpu",
               "--pose-model", "lightweight", "--no-pose", "--no-video", "--retrack", "--classical", "--cloud",
               "--cloud-every", "5", "--show", "--no-classifier")
    assert (a.video, a.lift, a.height_cm, a.out, a.device, a.pose_model) == (
        "my clip.mp4", "front_squat", 172.5, "o", "cpu", "lightweight")
    assert a.no_pose and a.no_video and a.retrack and a.classical and a.cloud and a.show and a.no_classifier
    assert a.cloud_every == 5


@pytest.mark.parametrize("lift", LIFTS)
def test_analyze_accepts_every_lift(parsed, lift):
    assert parsed("analyze", "x.mp4", "--lift", lift).lift == lift


def test_batch_defaults(parsed):
    b = parsed("batch", "some/folder")
    assert b.folder == "some/folder" and b.cmd == "batch"
    assert b.out is None and b.match is None and b.limit is None and b.height_cm is None
    assert b.device == "auto" and b.pose_model == "balanced"
    assert not (b.no_video or b.retrack or b.no_classifier)


def test_batch_all_options(parsed):
    b = parsed("batch", "f", "--out", "o", "--match", "snatch", "--limit", "3", "--height-cm", "180", "--device", "cuda",
               "--pose-model", "performance", "--no-video", "--retrack", "--no-classifier")
    assert (b.out, b.match, b.limit, b.height_cm, b.device, b.pose_model) == ("o", "snatch", 3, 180.0, "cuda", "performance")
    assert b.no_video and b.retrack and b.no_classifier


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["analyze"],
        ["batch"],
        ["frobnicate", "x.mp4"],
        ["analyze", "x.mp4", "--lift", "deadlift"],
        ["analyze", "x.mp4", "--pose-model", "huge"],
        ["analyze", "x.mp4", "--height-cm", "tall"],
        ["analyze", "x.mp4", "--cloud-every", "2.5"],
        ["batch", "f", "--limit", "many"],
        ["batch", "f", "--no-pose"],
    ],
)
def test_bad_arguments_exit_with_usage(parsed, argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2
    assert "usage:" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["--help"], ["analyze", "--help"], ["batch", "--help"]])
def test_help(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 0
    assert "usage: oly-coach" in capsys.readouterr().out


def test_main_returns_the_commands_exit_code(monkeypatch):
    monkeypatch.setattr(cli, "analyze", lambda args: 7)
    assert cli.main(["analyze", "x.mp4"]) == 7


def test_progress_reporter(capsys):
    tick = cli._progress("bar ", 25)
    for i in range(25):
        tick(i)
    err = capsys.readouterr().err
    assert "bar : 1/25 frames" in err and "bar : 25/25 frames" in err and err.endswith("\n")
    assert err.count("\r") == 4  # frames 0, 10, 20 and the last


# ------------------------------------------------------- analyze, end to end

BAR_ONLY = ("--no-pose", "--classical")  # how the shared run below was tracked; anything else retracks


@pytest.fixture(scope="module")
def run(squat_clip, tmp_path_factory):
    """One bar-only run of `analyze` on the synthetic squat clip, shared by the tests below."""
    path, centres = squat_clip
    out = tmp_path_factory.mktemp("run") / "out"
    code = cli.main(["analyze", str(path), "--no-pose", "--classical", "--out", str(out)])
    assert code == 0
    return path, centres, out


def test_analyze_writes_every_output(run):
    _, _, out = run
    assert sorted(p.name for p in out.iterdir()) == [
        "analysis.json", "bar_path.png", "camera.json", "keyframes.jpg", "overlay.mp4", "report.md", "source.json", "tracks.npz"]
    assert all(p.stat().st_size > 0 for p in out.iterdir())


def test_analysis_json_has_the_rep(run):
    _, _, out = run
    d = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert d["lift"] == "back_squat" and d["fps"] == pytest.approx(30.0, abs=0.01)
    assert d["m_per_px"] == pytest.approx(0.45 / 80, rel=0.05)  # the plate is drawn 40 px in radius
    assert d["stature_m"] is None
    assert len(d["reps"]) == 1
    rep = d["reps"][0]
    assert rep["metrics"]["depth_bar_travel_m"] == pytest.approx(0.55, abs=0.03)
    assert rep["metrics"]["eccentric_time_s"] == pytest.approx(1.0, abs=0.2)
    assert rep["events"]["descent_start"] < rep["events"]["bottom"] < rep["events"]["ascent_end"]
    assert {f["code"] for f in rep["findings"]} == {"bar_path", "path_deviation"}
    assert len(rep["path"]["forward_m"]) == len(rep["path"]["height_m"]) == 2 * rep["path"]["points_per_phase"] + 1
    assert d["horizontal"]["quality"] == "measured"
    assert any(n.startswith("Detected lift: back squat") for n in d["notes"])
    assert any(n.startswith("No pose available") for n in d["notes"])
    assert not any(n.startswith("From the file name") for n in d["notes"])  # 'clip.mp4' says nothing


def test_report_md_matches_the_json(run):
    path, _, out = run
    md = (out / "report.md").read_text(encoding="utf-8")
    assert md.startswith(f"# {path.name}\n")
    assert "**Lift:** back squat" in md and "**Reps found:** 1" in md and "## Rep 1" in md


def test_cached_tracks_follow_the_plate(run):
    _, centres, out = run
    z = np.load(out / "tracks.npz")
    # the bar, and the one plate track it was made from; no pose arrays
    assert set(z.files) == {"bar_xy", "bar_r", "bar_conf", "bar_aspect", "settings",
                            "plate0_xy", "plate0_r", "plate0_conf", "plate0_aspect"}
    assert np.array_equal(z["plate0_xy"], z["bar_xy"], equal_nan=True)  # without a pose there is nothing to fuse
    assert json.loads(str(z["settings"])) == {"pose": "none", "bar": "classical"}
    assert z["bar_xy"].shape == (len(centres), 2)
    seen = z["bar_conf"] > 0.5
    assert seen.mean() > 0.9
    assert np.median(np.linalg.norm(z["bar_xy"][seen] - centres[seen], axis=1)) < 2.0
    assert np.median(z["bar_r"][seen]) == pytest.approx(40, abs=2)


def test_overlay_and_figure_outputs(run):
    path, centres, out = run
    src, ov = video.probe(path), video.probe(out / "overlay.mp4")
    assert (ov.width, ov.height, ov.n_frames) == (src.width, src.height, len(centres))
    assert (out / "bar_path.png").read_bytes()[:4] == b"\x89PNG"


def test_second_run_uses_the_cache_and_retrack_ignores_it(run, capsys, monkeypatch):
    path, _, out = run
    from oly_coach.trackers import barbell

    calls = []
    real = barbell.track_plates
    monkeypatch.setattr(barbell, "track_plates", lambda *a, **k: calls.append(1) or real(*a, **k))

    before = (out / "tracks.npz").read_bytes()
    assert cli.main(["analyze", str(path), "--no-pose", "--classical", "--no-video", "--out", str(out)]) == 0
    assert "using cached tracks" in capsys.readouterr().out
    assert calls == [] and (out / "tracks.npz").read_bytes() == before

    assert cli.main(["analyze", str(path), "--no-pose", "--classical", "--no-video", "--retrack", "--out", str(out)]) == 0
    assert "using cached tracks" not in capsys.readouterr().out
    assert calls == [1]
    assert len(json.loads((out / "analysis.json").read_text(encoding="utf-8"))["reps"]) == 1


def test_analyze_prints_the_report_and_the_files(run, capsys):
    path, _, out = run
    cli.main(["analyze", str(path), "--no-pose", "--classical", "--no-video", "--out", str(out)])
    text = capsys.readouterr().out
    assert f"{path.name}: 360x400, 30.0 fps" in text
    assert "lift: back squat (auto-detected)\n" in text
    assert "## Rep 1" in text and "wrote:" in text
    for name in ("report.md", "analysis.json", "bar_path.png"):
        assert str(out / name) in text
    assert "overlay.mp4" not in text


def test_no_video_skips_the_overlay(squat_clip, tmp_path):
    out = tmp_path / "out"
    assert cli.main(["analyze", str(squat_clip[0]), "--no-pose", "--classical", "--no-video", "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "analysis.json", "bar_path.png", "camera.json", "keyframes.jpg", "report.md", "source.json", "tracks.npz"]


def test_review_flag_sends_the_sheet_and_never_fails_the_analysis(squat_clip, tmp_path, monkeypatch, capsys):
    from oly_coach import review

    from .test_review import AGREES, Fake, answer

    fake = Fake(answer(AGREES | {"reps": AGREES["reps"][:1]}))
    monkeypatch.setattr(review, "_http", fake)
    monkeypatch.setenv(review.KEY_ENV, "sk-test")
    out = tmp_path / "out"
    args = ["analyze", str(squat_clip[0]), "--no-pose", "--classical", "--no-video", "--out", str(out)]
    assert cli.main([*args, "--review", "--review-model", "pick/me"]) == 0
    assert fake.calls[0][2]["model"] == "pick/me" and (out / "review.md").exists()
    text = capsys.readouterr().out
    assert "review: agrees with the analysis" in text and "review.md" in text

    monkeypatch.delenv(review.KEY_ENV)  # no key: the analysis still finishes
    assert cli.main([*args, "--review"]) == 0 and len(fake.calls) == 1
    assert "review skipped: set OPENROUTER_API_KEY" in capsys.readouterr().out
    assert cli.main(args) == 0 and len(fake.calls) == 1  # and nothing is sent unless asked


def test_no_keyframes_skips_the_contact_sheet(squat_clip, tmp_path):
    out = tmp_path / "out"
    args = ["analyze", str(squat_clip[0]), "--no-pose", "--classical", "--no-video", "--no-keyframes", "--out", str(out)]
    assert cli.main(args) == 0
    assert not (out / "keyframes.jpg").exists()


def test_default_output_folder_is_runs_slash_clip_name(run, tmp_path, monkeypatch):
    path, _, out = run
    monkeypatch.chdir(tmp_path)
    default = tmp_path / "runs" / path.stem
    default.mkdir(parents=True)
    shutil.copy(out / "tracks.npz", default / "tracks.npz")  # reuse the tracks: this test is about the path
    assert cli.main(["analyze", str(path), "--no-pose", "--classical", "--no-video"]) == 0
    assert (default / "analysis.json").exists() and (default / "report.md").exists()


def test_lift_option_overrides_detection(run, tmp_path):
    path, _, out = run
    target = tmp_path / "out"
    target.mkdir()
    shutil.copy(out / "tracks.npz", target / "tracks.npz")
    assert cli.main(["analyze", str(path), *BAR_ONLY, "--no-video", "--lift", "front_squat", "--out", str(target)]) == 0
    d = json.loads((target / "analysis.json").read_text(encoding="utf-8"))
    assert d["lift"] == "front_squat" and len(d["reps"]) == 1
    assert not any(n.startswith("Detected lift") for n in d["notes"])


@pytest.mark.parametrize(
    "name, lift, note",
    [
        ("back squat set 2 @ 100kg.mp4", "back_squat", "From the file name: back squat, set 2, 100 kg (100.0 kg)."),
        ("front squat @ 225lbs.mp4", "front_squat", "From the file name: front squat, 225 lb (102.1 kg)."),
        ("squat.mp4", "back_squat", "From the file name: squat."),
    ],
)
def test_file_name_sets_the_lift_and_is_noted(run, tmp_path, name, lift, note):
    path, _, out = run
    clip = tmp_path / name
    shutil.copy(path, clip)
    target = tmp_path / "out"
    target.mkdir()
    shutil.copy(out / "tracks.npz", target / "tracks.npz")
    assert cli.main(["analyze", str(clip), *BAR_ONLY, "--no-video", "--out", str(target)]) == 0
    d = json.loads((target / "analysis.json").read_text(encoding="utf-8"))
    assert d["lift"] == lift and d["notes"][0] == note
    assert not any(n.startswith("Detected lift") for n in d["notes"])
    assert (target / "report.md").read_text(encoding="utf-8").startswith(f"# {name}\n")


def test_unsupported_exercise_in_the_file_name_is_guessed_and_says_so(run, tmp_path):
    path, _, out = run
    clip = tmp_path / "snatch pull set 1 @ 80kg.mp4"
    shutil.copy(path, clip)
    target = tmp_path / "out"
    target.mkdir()
    shutil.copy(out / "tracks.npz", target / "tracks.npz")
    assert cli.main(["analyze", str(clip), *BAR_ONLY, "--no-video", "--out", str(target)]) == 0
    d = json.loads((target / "analysis.json").read_text(encoding="utf-8"))
    assert "no dedicated analysis for this exercise yet" in d["notes"][0]
    assert any(n.startswith("Detected lift: back squat") for n in d["notes"])


def test_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        cli.main(["analyze", str(tmp_path / "nope.mp4"), "--no-pose", "--out", str(tmp_path / "out")])


# --------------------------------------- analyze on cached tracks that include pose


@pytest.fixture
def cached_snatch(tmp_path):
    """A 60 fps clip of blank frames plus a tracks.npz holding a synthetic snatch and its lifter.

    With the tracks cached, `analyze` never builds the pose model, so the pose-based
    part of the pipeline runs here without a GPU or a download.
    """
    x, y = synth.metric(synth.snatch()[0])
    bar = synth.to_track(x, y, origin=(140.0, 430.0))
    pose = synth.pose_for_pull(bar)
    clip = tmp_path / "snatch set 1 @ 60kg.mp4"
    grey = np.full((480, 240, 3), 90, np.uint8)
    with video.Writer(clip, FPS, (240, 480)) as w:
        for _ in range(len(bar)):
            w.write(grey)
    out = tmp_path / "out"
    out.mkdir()
    np.savez_compressed(out / "tracks.npz", bar_xy=bar.xy_px, bar_r=bar.radius_px, bar_conf=bar.conf,
                        pose_xy=pose.xy_px, pose_conf=pose.conf)
    return clip, out


def test_analyze_with_cached_pose_tracks(cached_snatch, monkeypatch):
    clip, out = cached_snatch
    from oly_coach.trackers import pose as pose_module

    def no_model(*a, **k):
        raise AssertionError("the pose model must not be loaded when tracks are cached")

    monkeypatch.setattr(pose_module, "PoseEstimator", no_model)
    assert cli.main(["analyze", str(clip), "--out", str(out)]) == 0
    d = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert d["lift"] == "snatch" and len(d["reps"]) == 1
    assert d["stature_m"] == pytest.approx(synth.STATURE, abs=0.03)
    assert d["facing"] == 1
    m = d["reps"][0]["metrics"]
    assert m["peak_height_m"] == pytest.approx(1.25, abs=0.02)
    assert {"arm_bend_before_peak_deg", "torso_tip_first_pull_deg", "foot_displacement_m"} <= set(m)
    assert d["notes"][0] == "From the file name: snatch, set 1, 60 kg (60.0 kg)."
    assert not any(n.startswith("No pose available") for n in d["notes"])
    assert "implied by that scale" in (out / "report.md").read_text(encoding="utf-8")
    assert video.probe(out / "overlay.mp4").n_frames == video.probe(clip).n_frames


def test_height_cm_option(cached_snatch):
    clip, out = cached_snatch
    assert cli.main(["analyze", str(clip), "--no-video", "--height-cm", "180", "--out", str(out)]) == 0
    assert json.loads((out / "analysis.json").read_text(encoding="utf-8"))["stature_m"] == pytest.approx(1.80)


# -------------------------------------------------------------------- batch


@pytest.fixture
def session(run, tmp_path, monkeypatch):
    """A folder of clips as `batch` expects, and `analyze` forced onto the bar-only classical path.

    batch always asks for pose; the wrapper turns that off so no model is loaded.
    """
    path, _, _ = run
    root = tmp_path / "Training Block"
    (root / "day 2").mkdir(parents=True)
    shutil.copy(path, root / "back squat set 1 @ 100kg.mp4")
    shutil.copy(path, root / "day 2" / "PXL_20251017.mp4")
    shutil.copy(path, root / "snatch ext set 1.MP4")
    (root / "broken squat.mp4").write_text("not a video")
    (root / "notes.txt").write_text("ignore me")

    calls = []
    real = cli.analyze

    def bar_only(args):
        calls.append(args)
        args.no_pose, args.classical = True, True
        return real(args)

    monkeypatch.setattr(cli, "analyze", bar_only)
    return root, tmp_path / "out", calls


def test_batch_end_to_end(session, capsys):
    root, out, calls = session
    assert cli.main(["batch", str(root), "--out", str(out), "--no-video"]) == 0
    text = capsys.readouterr().out
    assert "[1/4] back squat set 1 @ 100kg.mp4" in text and "skipped: no analysis for this exercise yet" in text

    # analysed: the squat and the camera-named clip; attempted: the broken one; skipped: the extension
    assert sorted(a.video for a in calls) == sorted(
        str(root / n) for n in ("back squat set 1 @ 100kg.mp4", "broken squat.mp4", "day 2/PXL_20251017.mp4"))
    assert all(a.quiet and a.no_video and a.lift is None for a in calls)
    assert (out / "back squat set 1 @ 100kg" / "analysis.json").exists()
    assert (out / "day 2" / "PXL_20251017" / "analysis.json").exists()  # folder structure is mirrored
    assert not (out / "snatch ext set 1").exists()
    assert not (out / "back squat set 1 @ 100kg" / "overlay.mp4").exists()

    index = (out / "index.md").read_text(encoding="utf-8").splitlines()
    assert index[0] == "# Training Block"
    rows = {line.split("|")[1].strip(): [c.strip() for c in line.split("|")[2:-1]] for line in index[4:]}
    assert len(rows) == 4

    squat = rows["[back squat set 1 @ 100kg.mp4](<back squat set 1 @ 100kg/report.md>)"]
    assert squat[:3] == ["back squat", "100 kg", "1"]
    assert float(squat[3]) > 0.5 and squat[4] == "" and squat[5] == ""

    camera = rows["[day 2/PXL_20251017.mp4](<day 2/PXL_20251017/report.md>)"]
    assert camera[:3] == ["back squat", "", "1"]

    assert rows["snatch ext set 1.MP4"] == ["snatch ext", "", "", "", "", "skipped: no analysis for this exercise yet"]
    broken = rows["broken squat.mp4"]
    assert broken[0] == "broken squat" and broken[5].startswith("failed: ")


def test_batch_reuses_finished_clips_unless_retrack(session, capsys):
    root, out, calls = session
    cli.main(["batch", str(root), "--out", str(out), "--no-video", "--match", "back squat"])
    assert len(calls) == 1
    cli.main(["batch", str(root), "--out", str(out), "--no-video", "--match", "back squat"])
    assert len(calls) == 1, "analysis.json already there: not analysed again"
    cli.main(["batch", str(root), "--out", str(out), "--no-video", "--match", "back squat", "--retrack"])
    assert len(calls) == 2 and calls[-1].retrack
    capsys.readouterr()


@pytest.mark.parametrize(
    "extra, expected",
    [
        (["--match", "SQUAT"], ["back squat set 1 @ 100kg.mp4", "broken squat.mp4"]),  # case-insensitive
        (["--match", "day 2"], ["day 2/PXL_20251017.mp4"]),  # matches the folder part too
        (["--match", "nothing like this"], []),
        (["--limit", "1"], ["back squat set 1 @ 100kg.mp4"]),
        (["--limit", "2"], ["back squat set 1 @ 100kg.mp4", "broken squat.mp4"]),
    ],
)
def test_batch_match_and_limit(session, extra, expected, capsys):
    root, out, _ = session
    assert cli.main(["batch", str(root), "--out", str(out), "--no-video", *extra]) == 0
    capsys.readouterr()
    rows = (out / "index.md").read_text(encoding="utf-8").splitlines()[4:]
    names = [r.split("|")[1].strip().split("](")[0].lstrip("[") for r in rows]
    assert names == expected


def test_batch_passes_options_through(session, capsys):
    root, out, calls = session
    cli.main(["batch", str(root), "--out", str(out), "--match", "back squat", "--height-cm", "175", "--device", "cpu",
              "--pose-model", "lightweight"])
    capsys.readouterr()
    (a,) = calls
    assert (a.height_cm, a.device, a.pose_model, a.no_video) == (175.0, "cpu", "lightweight", False)
    assert not a.no_classifier and a.skip_unsupported
    assert a.out == str(out / "back squat set 1 @ 100kg")
    assert (out / "back squat set 1 @ 100kg" / "overlay.mp4").exists()


def test_batch_default_output_root(session, tmp_path, monkeypatch, capsys):
    root, _, _ = session
    monkeypatch.chdir(tmp_path)
    assert cli.main(["batch", str(root), "--no-video", "--match", "ext"]) == 0
    capsys.readouterr()
    assert (tmp_path / "runs" / "Training Block" / "index.md").exists()


def test_batch_flags_and_unreliable_marker(session, tmp_path, capsys):
    """The index lists warn/fault codes and marks UNRELIABLE clips, read back from each analysis.json."""
    root, out, calls = session
    done = out / "back squat set 1 @ 100kg"
    done.mkdir(parents=True)
    (done / "analysis.json").write_text(json.dumps({
        "lift": "snatch", "notes": ["UNRELIABLE: a plate was found in only 10% of the frames"],
        "reps": [
            {"metrics": {"peak_velocity_mps": 1.91}, "findings": [
                {"code": "caught_forward", "severity": "fault"}, {"code": "bar_sweep", "severity": "good"}]},
            {"metrics": {"peak_velocity_mps": 1.8}, "findings": [
                {"code": "large_drop", "severity": "warn"}, {"code": "caught_forward", "severity": "fault"}]},
        ]}), encoding="utf-8")
    cli.main(["batch", str(root), "--out", str(out), "--no-video", "--match", "back squat"])
    capsys.readouterr()
    assert calls == []
    row = (out / "index.md").read_text(encoding="utf-8").splitlines()[4]
    cells = [c.strip() for c in row.split("|")[2:-1]]
    assert cells == ["snatch", "100 kg", "2", "1.91, 1.80", "caught_forward, large_drop", "UNRELIABLE"]


# ------------------------------------- the pose and point-cloud branches, with fakes


class ScriptedPose:
    """Stands in for trackers.pose.PoseEstimator: returns a scripted lifter instead of running RTMPose."""

    track: ClassVar = None  # PoseTrack to replay, set by the test
    made: ClassVar[list] = []

    def __init__(self, mode="balanced", device="auto"):
        self.mode, self.device, self.i = mode, "cpu", 0
        type(self).made.append(self)

    def __call__(self, frame):
        i = min(self.i, len(self.track) - 1)
        self.i += 1
        return self.track.xy_px[i][None], self.track.conf[i][None]


def test_analyze_with_pose_end_to_end(squat_clip, tmp_path, monkeypatch, capsys):
    """The whole pipeline including the pose branch: only the RTMPose network itself is replaced."""
    from oly_coach.trackers import pose as pose_module
    from oly_coach.types import BarTrack

    path, centres = squat_clip
    truth = BarTrack(centres.copy(), np.full(len(centres), 40.0), np.ones(len(centres)))
    # a 1.70 m back squatter at the clip's scale (plate radius 40 px, not synth's 50)
    ScriptedPose.track = synth.pose_for_rack(truth, rack="back", body_scale=0.8)
    ScriptedPose.made = []
    monkeypatch.setattr(pose_module, "PoseEstimator", ScriptedPose)
    out = tmp_path / "out"
    code = cli.main(["analyze", str(path), "--classical", "--no-video", "--pose-model", "lightweight", "--out", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    assert "pose: RTMPose (lightweight) on cpu" in text and "bar: classical ellipse fitting" in text
    (est,) = ScriptedPose.made
    assert est.mode == "lightweight" and est.i == len(centres)

    z = np.load(out / "tracks.npz")
    assert {"pose_xy", "pose_conf", "bar_xy", "bar_r", "bar_conf"} <= set(z.files)
    assert z["pose_xy"].shape == (len(centres), 26, 2)
    seen = z["bar_conf"] > 0.5
    assert seen.mean() > 0.9
    assert np.median(np.linalg.norm(z["bar_xy"][seen] - centres[seen], axis=1)) < 3.0

    d = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert d["lift"] == "back_squat" and len(d["reps"]) == 1
    assert d["stature_m"] == pytest.approx(1.70, abs=0.08)
    rep = d["reps"][0]
    assert rep["metrics"]["depth_bar_travel_m"] == pytest.approx(0.55, abs=0.03)
    assert rep["metrics"]["hip_below_knee_m"] > 0.02
    assert {f["code"]: f["severity"] for f in rep["findings"]} == {"bar_path": "good", "depth": "good", "path_deviation": "info"}
    assert any("bar carried behind the shoulders" in n for n in d["notes"])


def test_cloud_option_calls_the_scene_builder(run, tmp_path, monkeypatch, capsys):
    from oly_coach.viz import scene3d

    path, _, out = run
    target = tmp_path / "out"
    target.mkdir()
    shutil.copy(out / "tracks.npz", target / "tracks.npz")
    seen = {}

    def fake_log_scene(src, out_path, res, bar, pose, every, device, spawn, body3d=None, title="", camera=None):
        seen.update(src=src, out_path=out_path, lift=res.analysis.lift, n=len(bar), pose=pose, every=every,
                    device=device, spawn=spawn, focal=camera.focal)
        out_path.write_bytes(b"rrd")
        return out_path

    monkeypatch.setattr(scene3d, "log_scene", fake_log_scene)
    argv = ["analyze", str(path), *BAR_ONLY, "--no-video", "--cloud", "--cloud-every", "4", "--device", "cpu",
            "--out", str(target)]
    assert cli.main(argv) == 0
    assert seen == {"src": path, "out_path": target / "scene.rrd", "lift": "back_squat", "n": video.probe(path).n_frames,
                    "pose": None, "every": 4, "device": "cpu", "spawn": False, "focal": pytest.approx(0.86 * 400)}
    assert str(target / "scene.rrd") in capsys.readouterr().out
    # a focal length that is given is used, also by later runs, whether or not the room showed the camera's tilt
    assert cli.main([*argv, "--focal-px", "300"]) == 0 and seen["focal"] == 300
    assert cli.main(argv) == 0 and seen["focal"] == 300
    assert cli.main([*argv, "--focal-px", "0"]) == 0 and seen["focal"] == pytest.approx(0.86 * 400)


def test_focal_length_in_millimetres_is_an_error(squat_clip, tmp_path, capsys):
    assert cli.main(["analyze", str(squat_clip[0]), "--focal-px", "26", "--out", str(tmp_path / "out")]) == 2
    assert "not in millimetres" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


# ------------------------------------------------ cached tracks and the settings they were made with


def resave(cache, **changes):
    """Rewrite a tracks.npz with some arrays replaced, or dropped (None)."""
    with np.load(cache) as z:
        arrays = {name: z[name] for name in z.files} | changes
    np.savez_compressed(cache, **{name: a for name, a in arrays.items() if a is not None})


@pytest.fixture
def bar_only_copy(run, tmp_path):
    """The clip and a fresh output folder holding a copy of the shared run's tracks."""
    path, _, out = run
    target = tmp_path / "out"
    target.mkdir()
    shutil.copy(out / "tracks.npz", target / "tracks.npz")
    return path, target


@pytest.fixture
def bar_tracker_calls(monkeypatch):
    from oly_coach.trackers import barbell

    calls = []
    real = barbell.track_plates
    monkeypatch.setattr(barbell, "track_plates", lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def args_for(**kw) -> argparse.Namespace:
    return argparse.Namespace(**({"no_pose": False, "pose_model": "balanced", "classical": False} | kw))


@pytest.mark.parametrize(
    "kw, model, expected",
    [
        ({}, None, {"pose": "balanced", "bar": "classical"}),
        ({"pose_model": "performance"}, "somewhere/plates.onnx", {"pose": "performance", "bar": "plate detector plates.onnx"}),
        ({"classical": True}, "somewhere/plates.onnx", {"pose": "balanced", "bar": "classical"}),
        ({"no_pose": True, "pose_model": "lightweight"}, None, {"pose": "none", "bar": "classical"}),
    ],
)
def test_track_settings(monkeypatch, kw, model, expected):
    from pathlib import Path

    from oly_coach.trackers import plates

    monkeypatch.setattr(plates, "find_model", lambda: Path(model) if model else None)
    settings, found = cli._track_settings(args_for(**kw))
    assert settings == expected
    assert found == (Path(model) if model and not kw.get("classical") else None)


def test_track_settings_do_not_depend_on_the_device(monkeypatch):
    from oly_coach.trackers import plates

    monkeypatch.setattr(plates, "find_model", lambda: None)
    assert cli._track_settings(args_for(device="cpu")) == cli._track_settings(args_for(device="directml"))


@pytest.mark.parametrize(
    "stored, has_pose, want, reason",
    [
        ({"pose": "balanced", "bar": "classical"}, True, {"pose": "balanced", "bar": "classical"}, ""),
        ({"pose": "balanced", "bar": "classical"}, True, {"pose": "performance", "bar": "classical"},
         "pose was balanced, now performance"),
        ({"pose": "balanced", "bar": "classical"}, True, {"pose": "none", "bar": "classical"}, "pose was balanced, now none"),
        ({"pose": "none", "bar": "classical"}, False, {"pose": "none", "bar": "plate detector plates.onnx"},
         "bar was classical, now plate detector plates.onnx"),
        ({"pose": "none", "bar": "plate detector plates.onnx"}, False, {"pose": "lightweight", "bar": "classical"},
         "pose was none, now lightweight, bar was plate detector plates.onnx, now classical"),
        # caches from before settings were stored: only the presence of pose can be checked
        (None, True, {"pose": "performance", "bar": "classical"}, ""),
        (None, False, {"pose": "none", "bar": "plate detector plates.onnx"}, ""),
        (None, False, {"pose": "balanced", "bar": "classical"}, "pose was none, now balanced"),
        (None, True, {"pose": "none", "bar": "classical"}, "pose was tracked, now none"),
    ],
)
def test_cache_mismatch(stored, has_pose, want, reason):
    z = {"bar_xy": np.zeros((3, 2))}
    if stored is not None:
        z["settings"] = np.array(json.dumps(stored))
    if has_pose:
        z["pose_xy"] = np.zeros((3, 26, 2))
    assert cli._cache_mismatch(z, want) == reason


def test_cache_from_other_settings_is_retracked(bar_only_copy, bar_tracker_calls, capsys):
    path, target = bar_only_copy
    resave(target / "tracks.npz", settings=np.array(json.dumps({"pose": "none", "bar": "plate detector plates.onnx"})))
    assert cli.main(["analyze", str(path), *BAR_ONLY, "--no-video", "--out", str(target)]) == 0
    text = capsys.readouterr().out
    assert "cached tracks do not match this run (bar was plate detector plates.onnx, now classical); retracking\n" in text
    assert "using cached tracks" not in text and bar_tracker_calls == [1]
    z = np.load(target / "tracks.npz")
    assert json.loads(str(z["settings"])) == {"pose": "none", "bar": "classical"}

    # the new cache matches, so the next run uses it
    assert cli.main(["analyze", str(path), *BAR_ONLY, "--no-video", "--out", str(target)]) == 0
    assert "using cached tracks" in capsys.readouterr().out and bar_tracker_calls == [1]


def test_device_does_not_invalidate_the_cache(bar_only_copy, bar_tracker_calls, capsys):
    path, target = bar_only_copy
    assert cli.main(["analyze", str(path), *BAR_ONLY, "--no-video", "--device", "cpu", "--out", str(target)]) == 0
    assert "using cached tracks" in capsys.readouterr().out and bar_tracker_calls == []


def test_cache_without_settings_is_used_as_it_is(bar_only_copy, bar_tracker_calls, capsys):
    path, target = bar_only_copy
    resave(target / "tracks.npz", settings=None)
    before = (target / "tracks.npz").read_bytes()
    assert cli.main(["analyze", str(path), *BAR_ONLY, "--no-video", "--out", str(target)]) == 0
    assert "using cached tracks" in capsys.readouterr().out and bar_tracker_calls == []
    assert (target / "tracks.npz").read_bytes() == before


def test_asking_for_pose_retracks_a_bar_only_cache(bar_only_copy, squat_clip, monkeypatch, capsys):
    from oly_coach.trackers import pose as pose_module
    from oly_coach.types import BarTrack

    path, target = bar_only_copy
    centres = squat_clip[1]
    truth = BarTrack(centres.copy(), np.full(len(centres), 40.0), np.ones(len(centres)))
    ScriptedPose.track = synth.pose_for_rack(truth, rack="back", body_scale=0.8)
    ScriptedPose.made = []
    monkeypatch.setattr(pose_module, "PoseEstimator", ScriptedPose)
    assert cli.main(["analyze", str(path), "--classical", "--no-video", "--out", str(target)]) == 0
    text = capsys.readouterr().out
    assert "cached tracks do not match this run (pose was none, now balanced); retracking\n" in text
    assert len(ScriptedPose.made) == 1
    z = np.load(target / "tracks.npz")
    assert "pose_xy" in z.files and json.loads(str(z["settings"])) == {"pose": "balanced", "bar": "classical"}
    d = json.loads((target / "analysis.json").read_text(encoding="utf-8"))
    assert not any(n.startswith("No pose available") for n in d["notes"])


# ------------------------------------------------------- the learned lift classifier


def blank_clip(path, n: int):
    grey = np.full((480, 240, 3), 90, np.uint8)
    with video.Writer(path, FPS, (240, 480)) as w:
        for _ in range(n):
            w.write(grey)
    return path


def snatch_tracks(out, with_pose: bool = True):
    """Write a tracks.npz for a synthetic snatch into `out`, as an earlier run would have left it."""
    x, y = synth.metric(synth.snatch()[0])
    bar = synth.to_track(x, y, origin=(140.0, 430.0))
    arrays = {"bar_xy": bar.xy_px, "bar_r": bar.radius_px, "bar_conf": bar.conf}
    if with_pose:
        pose = synth.pose_for_pull(bar)
        arrays |= {"pose_xy": pose.xy_px, "pose_conf": pose.conf}
    out.mkdir(parents=True)
    np.savez_compressed(out / "tracks.npz", **arrays)
    return len(bar)


@pytest.fixture
def camera_clip(tmp_path):
    """Like `cached_snatch`, but the file name says nothing about the lift."""
    out = tmp_path / "out"
    return blank_clip(tmp_path / "PXL_20251017.mp4", snatch_tracks(out)), out


@pytest.fixture
def model(tmp_path, monkeypatch):
    """Install a classifier that calls every clip `favour` with probability `prob`."""

    def install(favour: str, prob: float):
        path = write_model(tmp_path / "lift_classifier.npz", favour, prob)
        monkeypatch.setattr(liftclass, "find_model", lambda: path)
        return path

    return install


def analysed(out) -> dict:
    return json.loads((out / "analysis.json").read_text(encoding="utf-8"))


def detected(d: dict) -> bool:
    return any(n.startswith("Detected lift") for n in d["notes"])


def test_threshold_is_a_sensible_probability():
    assert 0.5 <= cli.CLASSIFIER_MIN_PROB <= 0.75


def test_classifier_sets_the_lift_when_the_name_says_nothing(camera_clip, model, capsys):
    clip, out = camera_clip
    model("clean", 0.91)  # the rules would call these tracks a snatch
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(out)]) == 0
    d = analysed(out)
    assert d["lift"] == "clean" and not detected(d)
    assert d["notes"][0] == "Lift type from the pose classifier: clean (0.91)."
    assert "lift: clean (classifier, 0.91)\n" in capsys.readouterr().out
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "**Lift:** clean" in md and "> Lift type from the pose classifier: clean (0.91)." in md


def test_without_a_model_nothing_changes(camera_clip, capsys):
    clip, out = camera_clip
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(out)]) == 0
    d = analysed(out)
    assert d["lift"] == "snatch" and d["notes"][0].startswith("Detected lift: snatch")
    text = capsys.readouterr()
    assert "classifier" not in text.out + text.err + json.dumps(d)
    assert "lift: snatch (auto-detected)\n" in text.out


def test_unsure_classifier_leaves_it_to_the_rules(camera_clip, model, capsys):
    clip, out = camera_clip
    model("clean", cli.CLASSIFIER_MIN_PROB - 0.05)
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(out)]) == 0
    d = analysed(out)
    assert d["lift"] == "snatch" and detected(d)
    assert not any("classifier" in n for n in d["notes"])
    assert "lift: snatch (auto-detected; classifier unsure: clean 0.55)\n" in capsys.readouterr().out


def test_confident_classifier_whose_lift_is_not_in_the_bar_path_gives_way_to_the_rules(camera_clip, model, capsys):
    clip, out = camera_clip
    model("jerk", 0.97)  # the bar comes off the floor: there is no jerk from the rack here
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(out)]) == 0
    d = analysed(out)
    assert d["lift"] == "snatch" and len(d["reps"]) == 1 and detected(d)
    assert d["notes"][0].startswith("The pose classifier read this as a jerk (0.97), but no such lift was found")
    assert "lift: snatch (auto-detected; classifier's jerk 0.97 found no reps)\n" in capsys.readouterr().out


@pytest.mark.parametrize("build, build_pose, lift", [
    (synth.jerks, synth.pose_for_jerk, "jerk"),
    (synth.push_presses, lambda b: synth.pose_for_rack(b, rack="front"), "push_press"),
])
def test_a_classified_jerk_pressed_out_on_straight_legs_is_a_push_press(tmp_path, model, capsys, build, build_pose, lift):
    """The classifier has one class for both, so the knees after the drive decide."""
    x, y = synth.metric(build())
    bar = synth.to_track(x, y, origin=(120.0, 200.0))
    pose = build_pose(bar)
    out = tmp_path / "out"
    out.mkdir()
    np.savez(out / "tracks.npz", bar_xy=bar.xy_px, bar_r=bar.radius_px, bar_conf=bar.conf, pose_xy=pose.xy_px, pose_conf=pose.conf)
    model("jerk", 0.97)
    assert cli.main(["analyze", str(blank_clip(tmp_path / "PXL_1.mp4", len(bar))), "--no-video", "--out", str(out)]) == 0
    d = analysed(out)
    assert d["lift"] == lift and len(d["reps"]) == 1 and not detected(d)
    assert d["notes"][0] == "Lift type from the pose classifier: jerk (0.97)."  # what it said, whatever was made of it
    assert any("taken as a push press" in n for n in d["notes"]) == (lift == "push_press")
    by = ", a push press by the knees" if lift == "push_press" else ""
    assert f"lift: {lift.replace('_', ' ')} (classifier, 0.97{by})\n" in capsys.readouterr().out


def test_classifier_at_the_threshold_is_trusted(camera_clip, model):
    clip, out = camera_clip
    model("clean_and_jerk", cli.CLASSIFIER_MIN_PROB + 1e-6)
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(out)]) == 0
    assert analysed(out)["lift"] == "clean_and_jerk"


def test_no_classifier_flag(camera_clip, model, monkeypatch, capsys):
    clip, out = camera_clip
    model("clean", 0.99)
    monkeypatch.setattr(liftclass, "LiftClassifier", forbidden)
    assert cli.main(["analyze", str(clip), "--no-video", "--no-classifier", "--out", str(out)]) == 0
    d = analysed(out)
    assert d["lift"] == "snatch" and detected(d)
    assert "lift: snatch (auto-detected)\n" in capsys.readouterr().out


def forbidden(*a, **k):
    raise AssertionError("the classifier must not be consulted here")


def test_lift_option_beats_the_classifier(camera_clip, model, monkeypatch, capsys):
    clip, out = camera_clip
    model("clean", 0.99)
    monkeypatch.setattr(liftclass, "LiftClassifier", forbidden)
    assert cli.main(["analyze", str(clip), "--no-video", "--lift", "snatch", "--out", str(out)]) == 0
    d = analysed(out)
    assert d["lift"] == "snatch" and not detected(d) and not any("classifier" in n for n in d["notes"])
    assert "lift: snatch (--lift)\n" in capsys.readouterr().out


def test_file_name_beats_the_classifier(cached_snatch, model, monkeypatch, capsys):
    clip, out = cached_snatch
    model("clean", 0.99)
    monkeypatch.setattr(liftclass, "LiftClassifier", forbidden)
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(out)]) == 0
    d = analysed(out)
    assert d["lift"] == "snatch" and d["notes"][0].startswith("From the file name: snatch")
    assert "lift: snatch (file name)\n" in capsys.readouterr().out


def test_unsupported_file_name_is_not_second_guessed_by_the_classifier(tmp_path, model, monkeypatch, capsys):
    out = tmp_path / "out"
    clip = blank_clip(tmp_path / "snatch pull set 1 @ 80kg.mp4", snatch_tracks(out))
    model("clean", 0.99)
    monkeypatch.setattr(liftclass, "LiftClassifier", forbidden)
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(out)]) == 0
    d = analysed(out)
    assert "no dedicated analysis for this exercise yet" in d["notes"][0] and detected(d)
    assert "(auto-detected)\n" in capsys.readouterr().out


@pytest.mark.parametrize("exercise", ["pull", "press"])
def test_classifier_naming_an_unanalysed_exercise_is_noted_and_the_lift_guessed(camera_clip, model, capsys, exercise):
    clip, out = camera_clip
    model(exercise, 0.93)
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(out)]) == 0
    d = analysed(out)
    assert d["notes"][0] == (f"The pose classifier reads this as a {exercise} (0.93). There is no dedicated analysis "
                             "for this exercise yet, so the lift type below was guessed.")
    assert d["lift"] == "snatch" and detected(d)
    assert f"lift: snatch (auto-detected; classifier: {exercise} 0.93, which has no analysis)\n" in capsys.readouterr().out


def test_unsure_unanalysed_exercise_is_not_noted(camera_clip, model):
    clip, out = camera_clip
    model("pull", 0.4)
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(out)]) == 0
    d = analysed(out)
    assert d["notes"][0].startswith("Detected lift") and not any("classifier" in n for n in d["notes"])


def test_classifier_needs_pose(tmp_path, model, monkeypatch):
    out = tmp_path / "out"
    clip = blank_clip(tmp_path / "PXL_1.mp4", snatch_tracks(out, with_pose=False))
    model("clean", 0.99)
    monkeypatch.setattr(liftclass, "LiftClassifier", forbidden)
    assert cli.main(["analyze", str(clip), "--no-pose", "--classical", "--no-video", "--out", str(out)]) == 0
    assert detected(analysed(out))


def test_classifier_that_cannot_judge_the_pose_falls_back(camera_clip, model, monkeypatch):
    clip, out = camera_clip
    model("clean", 0.99)
    monkeypatch.setattr(liftclass, "features", lambda pose, fps: None)
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(out)]) == 0
    d = analysed(out)
    assert d["lift"] == "snatch" and detected(d)


@pytest.mark.parametrize("damage", ["garbage", "other features", "missing array"])
def test_unusable_model_is_reported_and_ignored(camera_clip, model, capsys, damage):
    clip, out = camera_clip
    path = model("clean", 0.99)
    if damage == "garbage":
        path.write_bytes(b"not a model")
    elif damage == "other features":
        write_model(path, "clean", 0.99, features=np.array(["one", "two"]))
    else:
        write_model(path, "clean", 0.99, coef=None)
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(out)]) == 0
    assert f"lift classifier ignored ({path}): " in capsys.readouterr().out
    d = analysed(out)
    assert d["lift"] == "snatch" and detected(d)


@pytest.fixture
def camera_session(tmp_path):
    """A folder with one camera-named clip whose pose tracks are already cached where `batch` will look."""
    root, out = tmp_path / "Day 1", tmp_path / "out"
    root.mkdir()
    blank_clip(root / "PXL_20251017.mp4", snatch_tracks(out / "PXL_20251017"))
    return root, out


def index_row(out) -> list[str]:
    (row,) = (out / "index.md").read_text(encoding="utf-8").splitlines()[4:]
    return [c.strip() for c in row.split("|")[1:-1]]


def test_batch_index_says_when_the_classifier_chose_the_lift(camera_session, model, capsys):
    root, out = camera_session
    model("clean", 0.91)
    assert cli.main(["batch", str(root), "--out", str(out), "--no-video"]) == 0
    assert "  clean (classifier, 0.91): " in capsys.readouterr().out
    row = index_row(out)
    assert row[0] == "[PXL_20251017.mp4](<PXL_20251017/report.md>)" and row[1] == "clean (classifier, 0.91)"

    # read back from analysis.json on the next run, without analysing again
    assert cli.main(["batch", str(root), "--out", str(out), "--no-video"]) == 0
    capsys.readouterr()
    assert index_row(out)[1] == "clean (classifier, 0.91)"


def test_batch_skips_what_the_classifier_calls_an_unanalysed_exercise(camera_session, model, capsys):
    root, out = camera_session
    model("pull", 0.93)
    assert cli.main(["batch", str(root), "--out", str(out), "--no-video"]) == 0
    text = capsys.readouterr()
    assert "skipped: the classifier reads this as a pull (0.93); no analysis for it yet" in text.out
    assert "Traceback" not in text.err
    assert index_row(out) == ["PXL_20251017.mp4", "pull (classifier, 0.93)", "", "", "", "",
                              "skipped: no analysis for this exercise yet"]
    assert sorted(p.name for p in (out / "PXL_20251017").iterdir()) == ["tracks.npz"]


def test_batch_no_classifier_flag(camera_session, model, monkeypatch, capsys):
    root, out = camera_session
    model("pull", 0.93)
    monkeypatch.setattr(liftclass, "LiftClassifier", forbidden)
    assert cli.main(["batch", str(root), "--out", str(out), "--no-video", "--no-classifier"]) == 0
    capsys.readouterr()
    assert index_row(out)[1:3] == ["snatch", ""]


def test_batch_without_a_model_is_unchanged(camera_session, capsys):
    root, out = camera_session
    assert cli.main(["batch", str(root), "--out", str(out), "--no-video"]) == 0
    assert "  snatch (auto-detected): 1 reps" in capsys.readouterr().out
    assert index_row(out)[1:4] == ["snatch", "", "1"]


# ------------------------------------------------------------------ 3D body pass


def test_body3d_flag_runs_the_worker_once_and_reports_3d_angles(camera_clip, body3d_worker, capsys):
    clip, out = camera_clip
    body3d_worker()
    args = ["analyze", str(clip), "--no-video", "--no-keyframes", "--out", str(out)]
    assert cli.main(args) == 0
    plain = analysed(out)
    assert not (out / "body3d.npz").exists() and not any("3D body model" in n for n in plain["notes"])  # only on request

    assert cli.main([*args, "--body3d"]) == 0
    text = capsys.readouterr().out
    assert "3D body pass on" in text and (out / "body3d.npz").exists()
    d = analysed(out)
    assert any("3D body model (fake auto)" in n for n in d["notes"])
    assert len(d["reps"]) == len(plain["reps"]) and d["lift"] == plain["lift"]

    assert cli.main([*args, "--body3d"]) == 0  # the joints are kept beside the tracks and reused
    assert "using cached 3D body joints" in capsys.readouterr().out


def test_body3d_failure_is_reported_and_the_analysis_still_finishes(camera_clip, body3d_worker, capsys):
    clip, out = camera_clip
    body3d_worker("print('no weights', file=sys.stderr); sys.exit(3)")
    assert cli.main(["analyze", str(clip), "--no-video", "--no-keyframes", "--body3d", "--out", str(out)]) == 0
    assert "3D body pass skipped: the 3D body environment is incomplete: no weights" in capsys.readouterr().out
    assert len(analysed(out)["reps"]) == 1 and not (out / "body3d.npz").exists()


def test_body3d_needs_pose(squat_clip, tmp_path, body3d_worker, capsys):
    body3d_worker()
    out = tmp_path / "out"
    assert cli.main(["analyze", str(squat_clip[0]), *BAR_ONLY, "--no-video", "--body3d", "--out", str(out)]) == 0
    assert "3D body pass skipped: it needs pose" in capsys.readouterr().out


def test_bar_out_of_date_when_cached_before_plates_or_with_another_plate_model(tmp_path):
    from oly_coach.cli import _bar_out_of_date

    xy = np.zeros((3, 2))
    old, other, current = tmp_path / "old.npz", tmp_path / "other.npz", tmp_path / "current.npz"
    np.savez(old, bar_xy=xy)
    np.savez(other, bar_xy=xy, plate0_xy=xy, settings=np.array(json.dumps({"pose": "balanced", "bar": "plate detector plates.onnx"})))
    np.savez(current, bar_xy=xy, plate0_xy=xy, settings=np.array(json.dumps({"pose": "balanced", "bar": "plate detector plates_shaft.onnx"})))
    now = "plate detector plates_shaft.onnx"
    assert _bar_out_of_date(old, now) and _bar_out_of_date(other, now)
    assert not _bar_out_of_date(current, now)
    assert not _bar_out_of_date(tmp_path / "missing.npz", now)
    (tmp_path / "broken.npz").write_bytes(b"not a zip")
    assert not _bar_out_of_date(tmp_path / "broken.npz", now)


# ------------------------------------------------------------------ one process per clip


@pytest.fixture
def apart(session, monkeypatch):
    """`batch` with one process per clip, each on the bar-only classical path so no model is loaded."""
    root, out, _ = session
    monkeypatch.delenv(cli.IN_PROCESS_ENV)
    real = cli._analyze_apart

    def light(ns, *a, **k):
        ns.no_pose, ns.classical = True, True
        return real(ns, *a, **k)

    monkeypatch.setattr(cli, "_analyze_apart", light)
    return root, out


def test_batch_runs_each_clip_in_its_own_process_and_reports_what_it_raised(apart, monkeypatch, capsys):
    root, out = apart
    assert cli.main(["batch", str(root), "--out", str(out / "apart"), "--no-video", "--no-keyframes", "--match", "squat"]) == 0
    index = (out / "apart" / "index.md").read_text(encoding="utf-8")
    assert "[back squat set 1 @ 100kg.mp4]" in index  # analysed by a child process
    assert "| broken squat.mp4 | " in index and "failed: " in index  # the child's exception came back as text
    assert not list((out / "apart").rglob(cli.CRASH_LOG))


def test_batch_survives_a_clip_that_takes_its_process_down_and_redoes_it_next_time(apart, monkeypatch, capsys):
    root, out = apart
    out = out / "crash"
    real = cli._child_command
    die = "import ctypes, faulthandler, json, sys, pathlib; j = json.load(open(sys.argv[1])); " \
          "f = open(pathlib.Path(j['args']['out']) / 'crash.log', 'w'); faulthandler.enable(f); faulthandler._sigsegv()"
    calls = []

    def sometimes(job):
        calls.append(job)
        return [sys.executable, "-c", die, str(job)] if "back squat" in json.loads(job.read_text())["args"]["video"] else real(job)

    monkeypatch.setattr(cli, "_child_command", sometimes)
    args = ["batch", str(root), "--out", str(out), "--no-video", "--no-keyframes", "--match", "squat set"]
    assert cli.main(args) == 1  # a crash is reported in the exit code
    text = capsys.readouterr().out
    assert len(calls) == 2 and "trying once more" in text and "1 clip(s) crashed" in text
    log = out / "back squat set 1 @ 100kg" / cli.CRASH_LOG
    assert "failed: crashed (" in (out / "index.md").read_text(encoding="utf-8")
    assert "access violation" in log.read_text(encoding="utf-8") or "Segmentation" in log.read_text(encoding="utf-8")

    monkeypatch.setattr(cli, "_child_command", real)
    assert cli.main(args) == 0  # the same command again redoes the clip that crashed
    assert (out / "back squat set 1 @ 100kg" / "analysis.json").exists() and not log.exists()
    (out / "back squat set 1 @ 100kg" / cli.CRASH_LOG).write_text("")  # a run stopped in the middle of this clip
    assert cli.main(args) == 0 and not log.exists()  # it is redone, which clears the marker


# ------------------------------------------------------------------ view


def test_view_opens_the_recording_of_a_run_and_says_how_to_build_a_missing_one(tmp_path, monkeypatch, capsys):
    opened = []
    assert cli._viewer_command(Path("x.rrd"))[1:] == ["-m", "rerun", "x.rrd"]
    monkeypatch.setattr(cli, "_viewer_command", lambda scene: opened.append(scene) or [sys.executable, "-c", "pass"])
    assert cli.main(["view", str(tmp_path)]) == 1 and not opened
    assert "analyze <video> --cloud" in capsys.readouterr().err
    (tmp_path / "scene.rrd").write_bytes(b"rrd")
    assert cli.main(["view", str(tmp_path)]) == 0 and opened == [tmp_path / "scene.rrd"]
    assert cli.main(["view", str(tmp_path / "scene.rrd")]) == 0 and len(opened) == 2


def test_a_clip_with_no_plate_anywhere_ends_with_a_message_not_a_traceback(squat_clip, tmp_path, monkeypatch, capsys):
    from oly_coach.trackers import barbell
    from oly_coach.types import BarTrack

    n = len(squat_clip[1])
    nothing = BarTrack(np.full((n, 2), np.nan), np.full(n, np.nan), np.zeros(n))
    monkeypatch.setattr(barbell, "track_plates", lambda *a, **k: [nothing])
    assert cli.main(["analyze", str(squat_clip[0]), *BAR_ONLY, "--no-video", "--out", str(tmp_path / "o")]) == 2
    assert "no plate was found anywhere in this clip" in capsys.readouterr().err
    assert not (tmp_path / "o" / "analysis.json").exists()
