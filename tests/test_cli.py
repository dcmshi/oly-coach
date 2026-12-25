import argparse
import json
import shutil
from typing import ClassVar

import numpy as np
import pytest

from oly_coach import cli, video
from oly_coach.types import LIFTS

from . import synth

FPS = synth.FPS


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
    assert not (a.no_pose or a.no_video or a.retrack or a.classical or a.cloud or a.show or a.quiet)
    assert a.cloud_every == 2


def test_analyze_all_options(parsed):
    a = parsed("analyze", "my clip.mp4", "--lift", "front_squat", "--height-cm", "172.5", "--out", "o", "--device", "cpu",
               "--pose-model", "lightweight", "--no-pose", "--no-video", "--retrack", "--classical", "--cloud",
               "--cloud-every", "5", "--show")
    assert (a.video, a.lift, a.height_cm, a.out, a.device, a.pose_model) == (
        "my clip.mp4", "front_squat", 172.5, "o", "cpu", "lightweight")
    assert a.no_pose and a.no_video and a.retrack and a.classical and a.cloud and a.show
    assert a.cloud_every == 5


@pytest.mark.parametrize("lift", LIFTS)
def test_analyze_accepts_every_lift(parsed, lift):
    assert parsed("analyze", "x.mp4", "--lift", lift).lift == lift


def test_batch_defaults(parsed):
    b = parsed("batch", "some/folder")
    assert b.folder == "some/folder" and b.cmd == "batch"
    assert b.out is None and b.match is None and b.limit is None and b.height_cm is None
    assert b.device == "auto" and b.pose_model == "balanced"
    assert not (b.no_video or b.retrack)


def test_batch_all_options(parsed):
    b = parsed("batch", "f", "--out", "o", "--match", "snatch", "--limit", "3", "--height-cm", "180", "--device", "cuda",
               "--pose-model", "performance", "--no-video", "--retrack")
    assert (b.out, b.match, b.limit, b.height_cm, b.device, b.pose_model) == ("o", "snatch", 3, 180.0, "cuda", "performance")
    assert b.no_video and b.retrack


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
        "analysis.json", "bar_path.png", "overlay.mp4", "report.md", "tracks.npz"]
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
    assert {f["code"] for f in rep["findings"]} == {"bar_path"}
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
    assert set(z.files) == {"bar_xy", "bar_r", "bar_conf", "bar_aspect"}  # bar only: no pose arrays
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
    real = barbell.track_bar
    monkeypatch.setattr(barbell, "track_bar", lambda *a, **k: calls.append(1) or real(*a, **k))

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
    assert "## Rep 1" in text and "wrote:" in text
    for name in ("report.md", "analysis.json", "bar_path.png"):
        assert str(out / name) in text
    assert "overlay.mp4" not in text


def test_no_video_skips_the_overlay(squat_clip, tmp_path):
    out = tmp_path / "out"
    assert cli.main(["analyze", str(squat_clip[0]), "--no-pose", "--classical", "--no-video", "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["analysis.json", "bar_path.png", "report.md", "tracks.npz"]


def test_default_output_folder_is_runs_slash_clip_name(run, tmp_path, monkeypatch):
    path, _, out = run
    monkeypatch.chdir(tmp_path)
    default = tmp_path / "runs" / path.stem
    default.mkdir(parents=True)
    shutil.copy(out / "tracks.npz", default / "tracks.npz")  # reuse the tracks: this test is about the path
    assert cli.main(["analyze", str(path), "--no-pose", "--no-video"]) == 0
    assert (default / "analysis.json").exists() and (default / "report.md").exists()


def test_lift_option_overrides_detection(run, tmp_path):
    path, _, out = run
    target = tmp_path / "out"
    target.mkdir()
    shutil.copy(out / "tracks.npz", target / "tracks.npz")
    assert cli.main(["analyze", str(path), "--no-video", "--lift", "front_squat", "--out", str(target)]) == 0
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
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(target)]) == 0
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
    assert cli.main(["analyze", str(clip), "--no-video", "--out", str(target)]) == 0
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
    assert {f["code"]: f["severity"] for f in rep["findings"]} == {"bar_path": "good", "depth": "good"}
    assert any("bar carried behind the shoulders" in n for n in d["notes"])


def test_cloud_option_calls_the_scene_builder(run, tmp_path, monkeypatch, capsys):
    from oly_coach.viz import scene3d

    path, _, out = run
    target = tmp_path / "out"
    target.mkdir()
    shutil.copy(out / "tracks.npz", target / "tracks.npz")
    seen = {}

    def fake_log_scene(src, out_path, res, bar, pose, every, device, spawn):
        seen.update(src=src, out_path=out_path, lift=res.analysis.lift, n=len(bar), pose=pose, every=every,
                    device=device, spawn=spawn)
        out_path.write_bytes(b"rrd")
        return out_path

    monkeypatch.setattr(scene3d, "log_scene", fake_log_scene)
    argv = ["analyze", str(path), "--no-video", "--cloud", "--cloud-every", "4", "--device", "cpu", "--out", str(target)]
    assert cli.main(argv) == 0
    assert seen == {"src": path, "out_path": target / "scene.rrd", "lift": "back_squat", "n": video.probe(path).n_frames,
                    "pose": None, "every": 4, "device": "cpu", "spawn": False}
    assert str(target / "scene.rrd") in capsys.readouterr().out
