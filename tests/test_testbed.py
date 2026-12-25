"""Smoke tests for the scripts in testbed/ on a synthetic clip, so they do not rot.

The test bed itself (real footage, pose model) is not run here; see testbed/README.md.
"""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

TESTBED = Path(__file__).resolve().parents[1] / "testbed"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"testbed_{name}", TESTBED / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run_py():
    return load("run")


@pytest.fixture(scope="module")
def make_manifest_py():
    return load("make_manifest")


@pytest.fixture
def clips(squat_clip, tmp_path):
    folder = tmp_path / "clips"
    (folder / "day 2").mkdir(parents=True)
    shutil.copy(squat_clip[0], folder / "back squat set 1 @ 100kg.mp4")
    shutil.copy(squat_clip[0], folder / "day 2" / "PXL_2025.mp4")
    (folder / "snatch ext set 1.mov").write_text("not a video")
    (folder / "notes.txt").write_text("not a video either")
    return folder


# ------------------------------------------------------------ make_manifest


def test_example_manifest_is_valid(run_py):
    entries = run_py.load_manifest(TESTBED / "manifest.example.json")
    assert len(entries) >= 3
    assert {e["lift"] for e in entries} >= {"snatch", "clean_and_jerk", None}
    assert entries[-1]["video"] == TESTBED / "clips" / "PXL_20251017_005210921.mp4"  # relative to the manifest
    assert all(set(e) == {"video", "lift", "reps", "notes", "height_cm"} for e in entries)


def test_make_manifest_skeleton(make_manifest_py, clips, tmp_path, capsys):
    out = tmp_path / "manifest.json"
    assert make_manifest_py.main([str(clips), "--out", str(out)]) == 0
    entries = json.loads(out.read_text(encoding="utf-8"))
    by_name = {Path(e["video"]).name: e for e in entries}
    assert set(by_name) == {"back squat set 1 @ 100kg.mp4", "PXL_2025.mp4", "snatch ext set 1.mov"}
    assert all(e["reps"] is None and set(e) == {"video", "lift", "reps", "notes"} for e in entries)
    assert all(Path(e["video"]).is_absolute() for e in entries)
    assert by_name["back squat set 1 @ 100kg.mp4"]["lift"] == "back_squat"
    assert by_name["back squat set 1 @ 100kg.mp4"]["notes"] == ""
    assert by_name["PXL_2025.mp4"]["lift"] is None and "by hand" in by_name["PXL_2025.mp4"]["notes"]
    assert by_name["snatch ext set 1.mov"]["lift"] is None and "no analysis yet" in by_name["snatch ext set 1.mov"]["notes"]
    assert "3 clips (3 new, 0 kept)" in capsys.readouterr().out


def test_make_manifest_keeps_what_was_filled_in(make_manifest_py, clips, squat_clip, tmp_path, capsys):
    out = tmp_path / "manifest.json"
    make_manifest_py.main([str(clips), "--out", str(out), "--relative"])
    entries = json.loads(out.read_text(encoding="utf-8"))
    assert sorted(e["video"] for e in entries) == [
        "clips/back squat set 1 @ 100kg.mp4", "clips/day 2/PXL_2025.mp4", "clips/snatch ext set 1.mov"]
    for e in entries:
        e["reps"], e["notes"] = 4, "watched"
    out.write_text(json.dumps(entries), encoding="utf-8")
    shutil.copy(squat_clip[0], clips / "snatch set 2.mp4")
    make_manifest_py.main([str(clips), "--out", str(out), "--relative"])
    again = json.loads(out.read_text(encoding="utf-8"))
    assert again[:3] == entries
    assert again[3] == {"video": "clips/snatch set 2.mp4", "lift": "snatch", "reps": None, "notes": ""}
    assert "4 clips (1 new, 3 kept)" in capsys.readouterr().out


def test_make_manifest_match_and_bad_folder(make_manifest_py, clips, tmp_path, capsys):
    out = tmp_path / "m.json"
    make_manifest_py.main([str(clips), "--out", str(out), "--match", "DAY 2"])
    assert [Path(e["video"]).name for e in json.loads(out.read_text(encoding="utf-8"))] == ["PXL_2025.mp4"]
    assert make_manifest_py.main([str(tmp_path / "nowhere"), "--out", str(out)]) == 2
    assert "not a folder" in capsys.readouterr().err


# ---------------------------------------------------------------------- run


@pytest.mark.parametrize(
    "entry, message",
    [
        ({"lift": "snatch"}, "has no \"video\""),
        ({"video": "a.mp4", "lift": "deadlift"}, "lift must be null or one of"),
        ({"video": "a.mp4", "reps": 2.5}, "reps must be null or a whole number"),
        ({"video": "a.mp4", "reps": -1}, "reps must be null or a whole number"),
        ({"video": "a.mp4", "reps": True}, "reps must be null or a whole number"),
    ],
)
def test_bad_manifest_entries_are_rejected(run_py, tmp_path, entry, message, capsys):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps([entry]), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        run_py.load_manifest(path)
    assert run_py.main(["--manifest", str(path), "--out", str(tmp_path / "out")]) == 2
    assert "bad manifest" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_missing_manifest(run_py, tmp_path, capsys):
    assert run_py.main(["--manifest", str(tmp_path / "none.json")]) == 2
    assert "manifest not found" in capsys.readouterr().err


def test_clip_dirs_are_stable_and_do_not_collide(run_py, tmp_path):
    a = run_py.clip_dir(tmp_path, tmp_path / "week 1" / "snatch set 1 @ 60kg.mp4")
    b = run_py.clip_dir(tmp_path, tmp_path / "week 2" / "snatch set 1 @ 60kg.mp4")
    assert a != b and a.parent == b.parent == tmp_path / "clips"
    assert a == run_py.clip_dir(tmp_path, tmp_path / "week 1" / "snatch set 1 @ 60kg.mp4")
    assert a.name.startswith("snatch_set_1_60kg-")


def row(**kw):
    base = {"status": "ok", "expected_lift": None, "expected_reps": None, "detected_lift": None, "lift_ok": None,
            "reps": None, "rep_error": None, "reps_ok": None, "unreliable": False, "plate_visible_in_reps": None,
            "track_s": 1.0, "analyse_s": 0.1}
    return base | kw


def test_summarise_totals(run_py):
    rows = [
        row(expected_lift="snatch", detected_lift="snatch", lift_ok=True, expected_reps=3, reps=3, rep_error=0,
            reps_ok=True, plate_visible_in_reps=0.9),
        row(expected_lift="snatch", detected_lift="clean", lift_ok=False, expected_reps=2, reps=4, rep_error=2,
            reps_ok=False, unreliable=True, plate_visible_in_reps=0.1),
        row(expected_lift="back_squat", detected_lift="back_squat", lift_ok=True, expected_reps=5, reps=4,
            rep_error=-1, reps_ok=False, plate_visible_in_reps=0.5),
        row(expected_lift=None, detected_lift="jerk", expected_reps=None, reps=1),  # unlabelled: not scored
        row(status="failed", expected_lift="clean", expected_reps=1, track_s=None, analyse_s=None),
        row(status="missing", expected_lift=None, expected_reps=2, track_s=None, analyse_s=None),
    ]
    t = run_py.summarise(rows)
    assert (t["clips"], t["ran"], t["failed"], t["missing"]) == (6, 4, 1, 1)
    assert (t["lift_correct"], t["lift_labelled"]) == (2, 4) and t["lift_accuracy"] == 0.5
    assert (t["rep_exact"], t["rep_labelled"]) == (1, 5) and t["rep_exact_rate"] == 0.2
    assert t["rep_mae"] == pytest.approx(1.0) and t["rep_mae_clips"] == 3  # (0 + 2 + 1) / 3: clips that ran
    assert t["unreliable"] == 1
    assert t["mean_plate_visible_in_reps"] == pytest.approx(0.5)
    assert t["track_s"] == pytest.approx(4.0)
    assert t["per_lift"]["snatch"] == {"clips": 2, "lift_correct": 1, "rep_labelled": 2, "rep_exact": 1, "rep_mae": 1.0}
    assert t["per_lift"]["clean"] == {"clips": 1, "lift_correct": 0, "rep_labelled": 1, "rep_exact": 0, "rep_mae": None}
    assert {"expected": "snatch", "detected": "clean", "clips": 1} in t["confusion"]
    assert {"expected": "clean", "detected": "failed", "clips": 1} in t["confusion"]


def test_summarise_with_nothing_labelled(run_py):
    t = run_py.summarise([row(detected_lift="snatch", reps=1)])
    assert t["lift_accuracy"] is None and t["rep_exact_rate"] is None and t["rep_mae"] is None
    assert run_py.summarise([])["clips"] == 0


def test_run_end_to_end_on_a_synthetic_clip(run_py, clips, tmp_path, capsys):
    """Bar-only, classical tracking: the whole script without the pose model or a GPU."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([
        {"video": "clips/back squat set 1 @ 100kg.mp4", "lift": "back_squat", "reps": 1, "notes": "side-on | clean"},
        {"video": "clips/day 2/PXL_2025.mp4", "lift": "snatch", "reps": 3, "notes": ""},  # wrong on purpose
        {"video": "clips/snatch ext set 1.mov", "lift": None, "reps": None, "notes": "cannot be decoded"},
        {"video": "clips/deleted.mp4", "lift": "clean", "reps": 2},
    ]), encoding="utf-8")
    out = tmp_path / "out"
    argv = ["--manifest", str(manifest), "--out", str(out), "--no-pose", "--classical"]
    assert run_py.main(argv) == 0
    text = capsys.readouterr().out
    assert "[4/4] deleted.mp4" in text and "lift type 33% (1/3), reps exact 33% (1/3)" in text

    card = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    assert card["manifest"] == str(manifest) and "bar only" in card["settings"]
    squat, wrong, broken, gone = card["clips"]

    assert squat["status"] == "ok" and squat["cached"] is False and squat["track_s"] > 0
    assert (squat["detected_lift"], squat["lift_ok"], squat["reps"], squat["rep_error"], squat["reps_ok"]) == (
        "back_squat", True, 1, 0, True)
    assert squat["name_lift"] == "back_squat" and squat["has_pose"] is False and squat["unreliable"] is False
    assert squat["plate_visible"] > 0.9 and squat["plate_visible_in_reps"] > 0.9
    assert squat["frames"] > 50 and squat["fps"] == pytest.approx(30.0, abs=0.01)
    assert sorted(p.name for p in Path(squat["out"]).iterdir()) == [
        "analysis.json", "bar_path.png", "report.md", "run.log", "testbed.json", "tracks.npz"]
    assert "## Rep 1" in (Path(squat["out"]) / "run.log").read_text(encoding="utf-8")

    # expected a snatch: the lift is scored on the blind detection, the reps with the clip analysed as a snatch
    assert (wrong["detected_lift"], wrong["lift_ok"], wrong["analysed_as"]) == ("back_squat", False, "snatch")
    assert (wrong["reps_blind"], wrong["reps"], wrong["rep_error"], wrong["reps_ok"]) == (1, 0, -3, False)
    assert wrong["name_lift"] is None

    assert broken["status"] == "failed" and "cannot open video" in broken["error"]
    assert (Path(broken["out"]) / "error.log").read_text(encoding="utf-8").startswith("Traceback")
    assert gone["status"] == "missing" and gone["lift_ok"] is None

    t = card["totals"]
    assert (t["clips"], t["ran"], t["failed"], t["missing"]) == (4, 2, 1, 1)
    assert (t["lift_correct"], t["lift_labelled"], t["rep_exact"], t["rep_labelled"]) == (1, 3, 1, 3)
    assert t["rep_mae"] == pytest.approx(1.5)

    md = (out / "scorecard.md").read_text(encoding="utf-8")
    assert "| lift type accuracy | 33% | 1/3 clips with an expected lift |" in md
    assert "| snatch | back_squat | 1 |" in md
    table = md.split("## Clips")[1].strip().splitlines()
    assert len(table) == 2 + 4 and all(line.count("|") == table[0].count("|") for line in table)
    assert "side-on / clean" in table[2]  # a pipe in the notes cannot break the table

    # second pass: tracks are cached; --limit and --match narrow the run; --retrack tracks again
    assert run_py.main(argv) == 0
    again = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    assert again["clips"][0]["cached"] is True and again["clips"][0]["track_s"] == 0.0
    assert again["totals"]["rep_exact"] == 1
    assert run_py.main([*argv, "--limit", "1", "--retrack"]) == 0
    limited = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    assert len(limited["clips"]) == 1 and limited["clips"][0]["cached"] is False
    assert run_py.main([*argv, "--match", "PXL"]) == 0
    assert [c["name"] for c in json.loads((out / "scorecard.json").read_text(encoding="utf-8"))["clips"]] == ["PXL_2025.mp4"]
    capsys.readouterr()
