"""Smoke tests for the scripts in testbed/ on a synthetic clip, so they do not rot.

The test bed itself (real footage, pose model) is not run here; see testbed/README.md.
"""

import importlib.util
import io
import json
import shutil
from pathlib import Path

import numpy as np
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
        "analysis.json", "bar_path.png", "camera.json", "keyframes.jpg", "report.md", "run.log", "source.json", "testbed.json", "tracks.npz"]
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


# ------------------------------------------------------------------ comparing reviewers


@pytest.fixture(scope="module")
def compare_py():
    return load("compare_reviewers")


def test_reviewer_score_against_the_truth(compare_py):
    from .test_review import AGREES, ANALYSIS, OBJECTS

    assert compare_py.score(AGREES, ANALYSIS, {"lift": "clean", "real": [True, True], "missed": 0}) == {
        "lift": True, "reps": True, "missed": True, "all": True}
    # the analysis called a jerk a clean, invented rep 1 and missed a lift: OBJECTS says exactly that
    assert compare_py.score(OBJECTS, ANALYSIS, {"lift": "jerk", "real": [False, True], "missed": 1})["all"]
    waved = compare_py.score(AGREES, ANALYSIS, {"lift": "jerk", "real": [False, True], "missed": 1})
    assert waved == {"lift": False, "reps": False, "missed": False, "all": False}


def test_compare_reviewers_end_to_end_with_a_fake_api(compare_py, tmp_path, monkeypatch, capsys):
    from oly_coach import review

    from .test_review import AGREES, ANALYSIS, OBJECTS, answer

    for name in ("good", "bad"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "keyframes.jpg").write_bytes(b"jpeg")
        (tmp_path / name / "analysis.json").write_text(json.dumps(ANALYSIS), encoding="utf-8")
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"good": {"lift": "clean", "real": [True, True], "missed": 0},
                                 "bad": {"lift": "jerk", "real": [False, True], "missed": 1}}), encoding="utf-8")
    calls = []

    def post(url, headers, body):
        model = json.loads(body)["model"]
        calls.append(model)
        if model == "broken/model":
            raise review.ReviewError("OpenRouter answered 404")
        sharp = model == "sharp/model" and len([c for c in calls if c == model]) == 1  # runs sort: "bad" first
        return answer(OBJECTS if sharp else AGREES, usage={"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.01})

    monkeypatch.setenv(review.KEY_ENV, "sk-test")
    argv = [str(tmp_path), "--truth", str(truth), "--models", "sharp/model", "lazy/model", "broken/model"]
    assert compare_py.main(argv, post=post) == 0
    table = json.loads((tmp_path / "reviewers" / "summary.json").read_text(encoding="utf-8"))
    assert table["sharp/model"]["all"] == 1.0 and table["sharp/model"]["caught"] == 1.0
    assert table["sharp/model"]["false_alarms"] == 0.0 and table["sharp/model"]["cost_usd"] == pytest.approx(0.02)
    assert table["lazy/model"]["all"] == 0.5 and table["lazy/model"]["caught"] == 0.0
    assert table["broken/model"]["failed"] == 2 and table["broken/model"]["all"] is None
    assert "[WRONG]" in capsys.readouterr().out

    assert compare_py.main(argv, post=post) == 0  # answers are kept; only the failures are asked again
    assert len(calls) == 8

    monkeypatch.delenv(review.KEY_ENV)
    assert compare_py.main(argv, post=post) == 1


def test_compare_reviewers_says_which_planted_errors_were_named(compare_py):
    from .test_review import AGREES, OBJECTS

    def said(verdict, **truth):
        return compare_py.named(verdict, {"lift": "clean", "real": [True, True], "missed": 0} | truth)

    assert said(OBJECTS) is None and said(OBJECTS, kind="correct") is None  # nothing planted
    assert said(OBJECTS, kind="missed") and not said(AGREES, kind="missed")
    assert said(OBJECTS, kind="wrong_lift") and not said(AGREES, kind="wrong_lift")
    assert said(OBJECTS, kind="invented", rep=1) and not said(OBJECTS, kind="invented", rep=2)  # it objected to another rep
    assert said(OBJECTS, kind="shifted", rep=2) and not said(AGREES, kind="shifted", rep=2)
    assert said(AGREES, kind="shifted", rep=7) is False  # it left the rep out of its answer

    rows = [{"score": {"all": False, "lift": True, "reps": True, "missed": True}, "analysis_wrong": False, "flagged": True,
             "review": AGREES | {"reps": [AGREES["reps"][0] | {"events_ok": False}]}, "named": None, "kind": "correct",
             "usage": {"cost": 0.02}, "seconds": 4.0},
            {"score": {"all": True, "lift": True, "reps": True, "missed": True}, "analysis_wrong": True, "flagged": True,
             "review": OBJECTS, "named": True, "kind": "missed", "usage": {"cost": 0.04}, "seconds": 8.0},
            {"error": "not in the expected shape", "usage": {"cost": 0.03}, "seconds": 90.0}]
    s = compare_py.summarise(rows)
    assert s["false_alarms"] == 1.0 and s["false_alarms_facts"] == 0.0 and s["false_alarms_by"]["events"] == 1.0
    assert s["named"] == {"missed": [1, 1]} and s["failed"] == 1
    assert s["cost_per_sheet_usd"] == pytest.approx(0.03) and s["median_seconds"] == 6.0  # a failure costs, but its time says nothing


def test_a_real_rep_under_a_wrong_lift_type_may_be_called_either_way(compare_py):
    from .test_review import AGREES, ANALYSIS

    neither = AGREES | {"lift_agrees": False, "reps": [r | {"real": False} for r in AGREES["reps"]]}
    assert compare_py.score(neither, ANALYSIS, {"lift": "snatch", "real": [True, True], "missed": 0})["all"]
    assert not compare_py.score(neither, ANALYSIS, {"lift": "clean", "real": [True, True], "missed": 0})["reps"]


def test_compare_reviewers_keeps_to_a_budget_and_reads_the_key_file(compare_py, tmp_path, monkeypatch, capsys):
    from oly_coach import review

    from .test_review import AGREES, ANALYSIS, answer

    for i in range(5):
        (tmp_path / f"run{i}").mkdir()
        (tmp_path / f"run{i}" / "keyframes.jpg").write_bytes(b"jpeg")
        (tmp_path / f"run{i}" / "analysis.json").write_text(json.dumps(ANALYSIS), encoding="utf-8")
    monkeypatch.delenv(review.KEY_ENV, raising=False)
    env = tmp_path / "key.env"
    env.write_text(f"{review.KEY_ENV}=sk-from-file\n", encoding="utf-8")
    monkeypatch.setattr(review, "ENV_FILE", str(env))
    keys = []

    def post(url, headers, body):
        keys.append(headers["Authorization"])
        good = len(keys) != 2
        return answer(AGREES if good else {"summary": "no verdict"}, usage={"prompt_tokens": 1, "completion_tokens": 1, "cost": 1.0})

    argv = [str(tmp_path), "--models", "a/model", "--budget", "3.5"]
    assert compare_py.main([*argv, "--limit", "1"], post=post) == 0
    assert keys == ["Bearer sk-from-file"]
    assert compare_py.main(argv, post=post) == 0
    text = capsys.readouterr().out
    # 1 kept, then 2 more: a fourth could have gone over. The unusable answer counts, as it was paid for
    assert len(keys) == 3 and "run4: not asked, the budget is used up" in text and "have cost $3.00 so far" in text
    assert compare_py.main([*argv, "--label", "v2", "--budget", "9"], post=post) == 0  # another prompt, answers kept apart
    assert len(keys) == 8 and (tmp_path / "reviewers" / "a_model-v2" / "run4.json").exists()
    assert "sk-from-file" not in text + capsys.readouterr().out


# ------------------------------------------------------------------ sheets with planted errors


@pytest.fixture(scope="module")
def bench_py():
    return load("review_bench")


PULL = {"liftoff": 100, "peak_velocity": 125, "peak_height": 135, "catch": 150, "recovery_end": 180}
JERK = {"jerk_dip_start": 250, "jerk_dip_bottom": 262, "jerk_peak_velocity": 270, "jerk_peak_height": 280, "jerk_catch": 286,
        "jerk_end": 300}


def rep(index, events, by=0):
    events = {k: v + by for k, v in events.items()}
    return {"index": index, "start": min(events.values()), "end": max(events.values()), "events": events}


def test_shifted_events_stay_in_order_and_land_on_the_wrong_part_of_the_lift(bench_py):
    import random

    def shift(events):
        reps, index = bench_py.shifted([rep(1, events)], random.Random(0))
        assert index == 1 and reps[0]["end"] == max(reps[0]["events"].values())
        assert list(reps[0]["events"].values()) == sorted(reps[0]["events"].values())
        return reps[0]["events"]

    assert shift(PULL)["catch"] == PULL["peak_velocity"]  # the bar at the hips
    assert shift(JERK)["jerk_catch"] == JERK["jerk_dip_bottom"]
    assert shift({"descent_start": 10, "bottom": 40, "peak_velocity": 60, "ascent_end": 70})["bottom"] == 20
    both = shift(PULL | JERK)
    assert both["catch"] == PULL["peak_velocity"] and {k: both[k] for k in JERK} == JERK  # the jerk after the clean is left alone


def test_wrong_lift_gives_a_clean_and_jerk_the_events_of_a_snatch(bench_py):
    reps = [rep(1, PULL), rep(2, PULL | JERK, by=300)]
    called, got = bench_py.wrong_lift("clean_and_jerk", reps)
    assert called == "snatch" and all(list(r["events"]) == list(PULL) for r in got) and got[1]["end"] == PULL["recovery_end"] + 300
    assert bench_py.wrong_lift("clean_and_jerk", [*reps, rep(3, JERK, by=600)]) is None  # a lone jerk is no snatch
    assert bench_py.wrong_lift("push_press", [rep(1, JERK)]) == ("jerk", [rep(1, JERK)])
    assert set(bench_py.CALLED) == set(bench_py.LIFTS)


def test_missed_and_invented_reps_keep_the_truth_straight(bench_py):
    import random

    y = np.zeros(900)
    reps = [rep(1, PULL, by=100), rep(2, PULL, by=500)]
    for r in reps:
        y[r["start"]: r["end"] + 60] = 1.0  # up, held, and down again two seconds later
        y[r["start"]] = 0.0
    for seed in range(20):
        lift, got, truth = bench_py.plant("missed", "clean", reps, y, 30.0, random.Random(seed))
        assert lift == "clean" and [r["index"] for r in got] == [1] and truth["real"] == [True] and truth["missed"] == 1
        lift, got, truth = bench_py.plant("invented", "clean", reps, y, 30.0, random.Random(seed))
        fake = got[truth["rep"] - 1]
        assert [r["index"] for r in got] == [1, 2, 3] and truth["real"].count(False) == 1 and truth["missed"] == 0
        assert truth["real"][truth["rep"] - 1] is False and y[fake["start"]: fake["end"] + 1].max() == 0.0  # nothing is lifted there
        assert list(fake["events"]) == list(PULL) and fake["start"] == fake["events"]["liftoff"]
    assert bench_py.missed(reps[:1], random.Random(0)) is None  # it would leave nothing to compare with
    assert bench_py.invented(reps, y[:700], 30.0, random.Random(0)) is not None
    assert bench_py.invented([rep(1, PULL)], y[:200], 30.0, random.Random(0)) is None  # no idle stretch long enough


def test_pick_spreads_the_clips_over_the_lifts(bench_py):
    runs = {f"snatch {i}": "snatch" for i in range(10)} | {"clean 1": "clean", "jerk 1": "jerk", "jerk 2": "jerk"}
    got = bench_py.pick(runs, 7)
    assert len(got) == len(set(got)) == 7 and {"clean 1", "jerk 1", "jerk 2"} <= set(got)
    assert len(bench_py.pick(runs, 99)) == 13


def test_review_bench_end_to_end_on_a_synthetic_session(bench_py, compare_py, tmp_path, monkeypatch, capsys):
    from oly_coach import review
    from oly_coach.analysis import analyse
    from oly_coach.types import BarTrack

    from . import synth
    from .test_review import AGREES, answer

    centres = synth.squat_centres(reps=3)
    centres = np.vstack([np.repeat(centres[:1], 120, axis=0), centres])
    bar = BarTrack(centres, np.full(len(centres), 40.0), np.ones(len(centres)))
    found = analyse(bar, 30.0, lift="back_squat").analysis
    assert len(found.reps) == 3
    videos, runs, out = tmp_path / "videos", tmp_path / "runs", tmp_path / "bench"
    (videos / "day 1").mkdir(parents=True)
    synth.write_video(videos / "day 1" / "secret name.mp4", centres)
    for name in ("day 1/secret name", "day 1/no video"):
        (runs / name).mkdir(parents=True)
        np.savez(runs / name / "tracks.npz", bar_xy=centres, bar_r=bar.radius_px, bar_conf=bar.conf)
        (runs / name / "analysis.json").write_text(json.dumps(
            {"lift": "back_squat", "fps": 30.0, "notes": ["From the file name: back squat, set 1.", "Camera is about 40° off side-on.",
                                                          "Lift type from the pose classifier: back squat (0.99)."],
             "reps": [{"index": r.index, "start": r.start, "end": r.end, "events": r.events, "metrics": {}} for r in found.reps]}),
            encoding="utf-8")
    before = sorted(p.name for p in runs.rglob("*"))
    argv = [str(runs), "--videos", str(videos), "--out", str(out), "--clips", "1", "--planted", "4"]
    assert bench_py.main([*argv, "--drop", "c01/shifted"]) == 0
    truth = json.loads((out / "truth.json").read_text(encoding="utf-8"))
    assert set(truth) == {"c01/correct", "c01/missed", "c01/invented", "c01/wrong_lift"}
    assert json.loads((out / "sources.json").read_text(encoding="utf-8")) == {"c01": "day 1/secret name"}
    assert sorted(p.name for p in runs.rglob("*")) == before  # the runs are only read
    counts = {}
    for name in truth:
        sheet, analysis = review.load_run(out / name)
        assert sheet[:2] == b"\xff\xd8" and analysis["notes"] == ["Camera is about 40° off side-on."]
        assert "secret" not in json.dumps(analysis)
        assert len(truth[name]["real"]) == len(analysis["reps"])
        counts[name.split("/")[1]] = (analysis["lift"], len(analysis["reps"]))
    assert counts == {"correct": ("back_squat", 3), "missed": ("back_squat", 2), "invented": ("back_squat", 4), "wrong_lift": ("front_squat", 3)}
    assert "4 sheets" in capsys.readouterr().out
    assert bench_py.main(argv) == 1 and "already holds a benchmark" in capsys.readouterr().out

    # a reviewer that agrees with everything names nothing and raises no alarm
    monkeypatch.setenv(review.KEY_ENV, "sk-test")
    assert compare_py.main([str(out), "--truth", str(out / "truth.json"), "--models", "lazy/model", "--parallel", "3"],
                           post=lambda *_: answer(AGREES | {"lift_seen": "back squat"})) == 0
    s = json.loads((out / "reviewers" / "summary.json").read_text(encoding="utf-8"))["lazy/model"]
    assert s["runs"] == 4 and s["named"] == {"invented": [0, 1], "missed": [0, 1], "wrong_lift": [0, 1]}
    assert s["caught"] == 0.0 and s["false_alarms"] == 0.0 and s["lift_named"] == 1.0

    assert bench_py.main([str(tmp_path / "videos"), "--videos", str(videos), "--out", str(tmp_path / "none")]) == 1
    argv[4] = str(tmp_path / "second")
    assert bench_py.main([*argv, "--fresh-from", str(out / "sources.json")]) == 1  # the only clip was in the first benchmark


# ------------------------------------------------------------------ angles against mocap


@pytest.fixture(scope="module")
def validate_py():
    return load("validate_body3d")


def test_validation_finds_the_offset_between_mocap_and_video(validate_py):
    t = np.arange(300) / 30.0
    knee = 130 + 50 * np.cos(2 * np.pi * 0.4 * t)
    late = validate_py.shifted(knee, 4, len(knee))
    assert validate_py.best_lag(knee, late) == 4
    assert validate_py.best_lag(late, knee) == -4
    back = validate_py.shifted(late, -4, len(knee))
    assert np.allclose(back[10:-10], knee[10:-10])
    assert np.isnan(late[:4]).all()


def test_validation_errors_ignore_missing_frames_and_need_enough(validate_py):
    ref = np.linspace(60, 170, 100)
    est = ref + 3.0
    est[:20] = np.nan
    e = validate_py.errors(est, ref)
    assert e["n"] == 80 and e["mae"] == pytest.approx(3.0) and e["bias"] == pytest.approx(3.0) and e["r"] == pytest.approx(1.0)
    assert validate_py.errors(est[:40], ref[:40]) is None


def test_validation_reads_mocap_joints_as_a_body(validate_py, tmp_path):
    import zipfile

    from oly_coach import body3d

    from .synth import figure3d

    # the dataset's layout: 26 joints, y up, a fourth column of ones
    ours = figure3d(knee=120.0, trunk=30.0, shin=20.0, n=40) * np.array([1.0, -1.0, 1.0])
    raw = np.ones((40, 26, 4))
    for i, name in enumerate(body3d.NAMES):
        raw[:, validate_py.MOCAP[name], :3] = ours[:, i]
    buf = io.BytesIO()
    np.save(buf, raw)
    with zipfile.ZipFile(tmp_path / "3d_joints.zip", "w") as z:
        z.writestr("Ex6/PM_001-30fps.npy", buf.getvalue())
        z.writestr("Ex6/PM_001-120fps.npy", b"")
    body = validate_py.truth(tmp_path, "PM_001")
    assert body.up.tolist() == [0.0, 1.0, 0.0]
    a = body3d.angles(body, 40, 30.0)
    assert a["knee"][20] == pytest.approx(120.0, abs=0.5)
    assert a["torso_lean"][20] == pytest.approx(30.0, abs=0.5)
    assert a["shin_lean"][20] == pytest.approx(20.0, abs=0.5)
    with pytest.raises(FileNotFoundError):
        validate_py.truth(tmp_path, "PM_999")


def test_validation_table_pools_by_view(validate_py):
    def rec(view, mae, n):
        e = {"n": n, "mae": mae, "bias": -mae, "r": 0.9}
        return {"video": "v", "camera": "17", "view": view, "reps": 2, "frames": n,
                "angles": {a: {"2d": e, "3d": e} for a in validate_py.ANGLES},
                "bottom": {a: {"2d": [4.0, -2.0], "3d": [1.0, float("nan")]} for a in validate_py.ANGLES}}

    results = [rec("front", 10.0, 100), rec("front", 4.0, 300), rec("profile", 2.0, 100)]
    front = validate_py.pooled(results, "front")["knee"]["3d"]
    assert front["mae"] == pytest.approx(5.5) and front["bias"] == pytest.approx(-5.5)
    assert front["bottom_n"] == 2 and front["bottom_mae"] == pytest.approx(1.0)
    assert validate_py.pooled(results, None)["knee"]["2d"]["bottom_mae"] == pytest.approx(3.0)
    md = validate_py.to_markdown(results)
    assert "Seen from the front" in md and "Seen from the profile" in md and "All views" in md


# ------------------------------------------------------------------ rep counts against a person's reading


def test_check_truth_scores_runs_by_what_was_real_and_what_was_missed(tmp_path, capsys):
    check = load("check_truth")
    truth = {"a": {"lift": "snatch", "real": [True, True], "missed": 0},
             "b": {"lift": "clean_and_jerk", "real": [True, False], "missed": 2, "confident": False},
             "c": {"lift": "push_press", "real": [], "missed": 5},
             "d": {"lift": "jerk", "real": [True], "missed": 0}}
    found = {"a": ("snatch", 2), "b": ("clean_and_jerk", 2), "c": ("jerk", 6)}  # d was never analysed
    for run, (lift, n) in found.items():
        (tmp_path / run).mkdir()
        (tmp_path / run / "analysis.json").write_text(json.dumps({"lift": lift, "reps": [{}] * n}), encoding="utf-8")
    assert check.expected(truth["b"]) == ("clean_and_jerk", 3)
    s = check.summary(check.score(tmp_path, truth))
    assert (s["clips"], s["ran"], s["lift_right"], s["reps_right"], s["lifts"]) == (4, 3, 2, 1, 11)
    assert s["too_few"] == 1 + 1 and s["too_many"] == 1  # b is one short, d was not found at all; c has one too many
    assert s["by_lift"]["clean_and_jerk"] == [1, 0, 1, 0]

    (tmp_path / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    assert check.main([str(tmp_path), "--truth", str(tmp_path / "truth.json")]) == 0
    text = capsys.readouterr().out
    assert "rep count right: 1/4" in text and "lift type right: 2/4" in text
    assert "  b: clean_and_jerk x2, should be clean_and_jerk x3  (truth unsure)" in text
    assert "  c: jerk x6, should be push_press x5" in text and "  d: not analysed, should be jerk x1" in text
    assert "  a:" not in text


def test_compare_runs_says_what_changed_between_two_runs_of_the_same_clips(tmp_path, capsys):
    cmp = load("compare_runs")

    def rep(i, peak, speed, codes):
        return {"index": i, "events": {"liftoff": 10, "peak_height": peak, "catch": None}, "failed": False,
                "metrics": {"peak_velocity_mps": speed}, "findings": [{"code": c} for c in codes]}  # fmt: skip

    runs = {
        "one": {"day/a": {"lift": "snatch", "scale_source": "plate", "m_per_px": 0.002,
                          "reps": [rep(1, 50, 2.0, ["bar_sweep"]), rep(2, 150, 2.1, [])]},
                "day/b": {"lift": "jerk", "scale_source": "height", "m_per_px": 0.002, "reps": [rep(1, 40, 1.5, [])]},
                "day/c": {"lift": "snatch", "reps": []}},
        "two": {"day/a": {"lift": "snatch", "scale_source": "height", "m_per_px": 0.0021,
                          "reps": [rep(1, 50, 2.5, ["early_arm_bend"]), rep(2, 158, 2.1, [])]},
                "day/b": {"lift": "jerk", "scale_source": "height", "m_per_px": 0.002,
                          "reps": [rep(1, 40, 1.5, []), rep(2, 90, 1.4, [])]}},
    }  # fmt: skip
    for name, clips in runs.items():
        for run, a in clips.items():
            (tmp_path / name / run).mkdir(parents=True)
            (tmp_path / name / run / "analysis.json").write_text(json.dumps(a), encoding="utf-8")

    c = cmp.compare(cmp.load(tmp_path / "one"), cmp.load(tmp_path / "two"))
    assert [r["run"] for r in c["clips"]] == ["day/a", "day/b"] and c["missing_b"] == ["day/c"]
    assert [(r["run"], r["rep"]) for r in c["reps"]] == [("day/a", 1), ("day/a", 2)]  # b's rep count differs: not matched
    assert c["reps"][1]["shifts"] == {"liftoff": 0, "peak_height": 8}  # an event one side lacks is left out
    assert dict(c["only_a"]) == {"bar_sweep": 1} and dict(c["only_b"]) == {"early_arm_bend": 1}

    assert cmp.main([str(tmp_path / "one"), str(tmp_path / "two"), "--json", str(tmp_path / "out.json")]) == 0
    text = capsys.readouterr().out
    assert "2 clips in both, 1 only in the first" in text
    assert "rep count differs: 1" in text and "  day/b: 1 -> 2" in text
    assert "scale source differs: 1" in text and "  day/a: plate -> height" in text
    assert "events: 4, moved at all 1, by more than 3 frames 1, largest 8" in text
    assert "  day/a rep 1: 2.00 -> 2.50 m/s" in text and "  day/a rep 2: peak_height +8" in text
    assert len(json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["reps"]) == 2
    assert cmp.main([str(tmp_path / "one"), str(tmp_path / "nothing")]) == 1


# ------------------------------------------------------------------ metric scale against gravity and the lifter's height


def test_check_scale_reads_gravity_from_a_dropped_bar_and_compares_the_height(tmp_path, capsys):
    check = load("check_scale")
    fps, scale = 30.0, 0.002  # metres per pixel
    t = np.arange(20) / fps
    fall = 2.0 - 0.5 * 9.81 * t**2  # dropped from 2 m
    y_m = np.concatenate([np.full(30, 2.0), fall[fall > 0.2], np.full(30, 0.2)])
    y_px = y_m / scale
    ok = np.ones(len(y_px), bool)
    (got,) = check.falls(y_px, ok, fps, scale)
    assert got == pytest.approx(9.81, rel=0.02)
    (big,) = check.falls(y_px, ok, fps, scale * 1.1)  # a scale 10% too large reads 1.1 g
    assert big / 9.81 == pytest.approx(1.1, rel=0.02)
    assert check.falls(np.full(100, 500.0), np.ones(100, bool), fps, scale) == []  # a bar that never falls
    assert check.falls(y_px[:40], ok[:40], fps, scale) == []  # too short a fall to fit

    run = tmp_path / "a"
    run.mkdir()
    (run / "analysis.json").write_text(json.dumps(
        {"lift": "snatch", "fps": fps, "m_per_px": scale, "stature_m": 1.53, "stature_source": "plate"}), encoding="utf-8")
    np.savez(run / "tracks.npz", bar_xy=np.stack([np.zeros(len(y_px)), -y_px], axis=1), bar_conf=np.ones(len(y_px)))
    row = check.check(run, 1.68)
    assert row["falls_g"] == pytest.approx([1.0], rel=0.02) and row["stature_ratio"] == pytest.approx(0.9)
    assert check.check(tmp_path / "missing", 1.68) is None
    assert check.main([str(tmp_path), "--height-cm", "168", "--clips"]) == 0
    text = capsys.readouterr().out
    assert "1 runs" in text and "over 1.70 m in shoes" in text and "height ratio 0.90" in text
    assert check.main([str(tmp_path / "missing")]) == 1


# ------------------------------------------------------------------ what the bar's shaft adds


def test_check_shaft_compares_wrists_with_the_shaft_line_where_plates_are_hidden(tmp_path, capsys, snatch_bar, snatch_pose):
    from oly_coach.types import KP

    from . import synth
    from .test_barbell_tracker import R_BAR, two_plates
    from .test_shaft import lines_through

    check = load("check_shaft")
    a, b = two_plates(snatch_bar)
    pose_xy = snatch_pose.xy_px.copy()
    for name in ("l_wrist", "r_wrist"):
        pose_xy[:, KP[name], 1] += R_BAR * np.sin(np.arange(len(pose_xy)) / 7.0)  # wrists that wander by a radius
    run = tmp_path / "a"
    run.mkdir()
    arrays = {"pose_xy": pose_xy, "pose_conf": snatch_pose.conf, "shaft": lines_through(snatch_bar.xy_px)}
    for i, pl in enumerate((a, b)):
        arrays |= {f"plate{i}_xy": pl.xy_px, f"plate{i}_r": pl.radius_px, f"plate{i}_conf": pl.conf, f"plate{i}_aspect": pl.aspect}
    np.savez(run / "tracks.npz", **arrays)
    row = check.check(run / "tracks.npz", synth.FPS)
    assert row["found"] == 1.0 and row["used"] > 0.5
    assert np.median(row["shaft"]) < 0.1 < np.median(row["wrists"])  # the line holds the height; the wrists do not

    np.savez(tmp_path / "tracks.npz", **{k: v for k, v in arrays.items() if k != "shaft"})  # tracked without a shaft map
    assert check.check(tmp_path / "tracks.npz") is None
    assert check.main([str(tmp_path), "--fps", str(synth.FPS), "--clips"]) == 0
    text = capsys.readouterr().out
    assert "1 runs" in text and "with the shaft line" in text and "from the wrists alone" in text
    assert check.main([str(tmp_path / "missing")]) == 1


def test_check_scale_compares_floor_to_overhead_travel_with_what_the_height_allows():
    check = load("check_scale")
    height, scale = 1.70, 0.002
    expected = 1.13 * height + check.SHOE_M - check.FLOOR_M
    y = np.zeros(100)
    y[50:] = expected / scale  # the bar ends exactly where a lifter of that height holds it
    got = {"lift": "snatch", "m_per_px": scale, "reps": [{"events": {"liftoff": 10, "recovery_end": 90}},
                                                        {"events": {"liftoff": 10}}]}  # the second never got overhead
    assert check.reach(got, y, height) == pytest.approx([1.0])
    assert check.reach(got | {"m_per_px": scale * 0.9}, y, height) == pytest.approx([0.9])  # a scale 10% small
    assert check.reach(got | {"lift": "back_squat"}, y, height) == []
    y[90] = np.nan
    assert check.reach(got, y, height) == []


def test_check_scale_compares_the_lockout_height_with_a_tape_measure(tmp_path, capsys):
    """A bar held at 1.95 m: the plate's scale reads 10% small, the standing height's 4%, the one in use is right."""
    check = load("check_scale")
    fps, scale, tape = 30.0, 0.002, 1.95
    n = 240
    y = np.full(n, 0.225)
    y[30:60] = np.linspace(0.225, 1.90, 30)
    y[60:90] = 1.90  # the rep ends where the bar first stops, before the lifter is all the way up
    y[90:100] = np.linspace(1.90, tape, 10)
    y[100:115] = tape
    y[115:] = tape + 0.10  # and then a step towards the camera, which lifts the bar in the picture
    below = np.full(n, 480.0)
    below[115:] *= 1.08
    rep = {"start": 30, "end": 70, "events": {"liftoff": 29, "recovery_end": 70}}
    got = {"lift": "snatch", "fps": fps, "m_per_px": scale, "scale_source": "height_at_lift", "plate_m_per_px": 0.9 * scale,
           "height_m_per_px": 0.96 * scale, "reps": [rep, rep | {"failed": True}, {"start": 30, "end": 60, "events": {"liftoff": 29}}]}
    assert check.lockouts(got, y / scale, below) == pytest.approx([(tape - 0.225) / scale])
    assert check.lockouts(got, y / scale) == pytest.approx([(tape + 0.10 - 0.225) / scale])  # no feet to go by
    assert check.lockouts(got, y / scale, np.where(np.arange(n) > 60, 1.2, 1.0) * 480.0) == []  # never held where it was lifted
    shaky = y / scale + 15 * (np.arange(n) % 2) * (np.arange(n) > 60)
    assert check.lockouts(got, shaky, below) == []  # nor held still
    assert check.lockouts(got | {"lift": "jerk"}, y / scale, below) == []  # not from the floor

    assert check.scales({"m_per_px": 0.003}) == {"plate": 0.003}
    assert check.scales({"m_per_px": 0.003, "scale_source": "height", "plate_m_per_px": 0.002}) == {"plate": 0.002, "height": 0.003}
    assert list(check.scales(got)) == ["plate", "height", "height_at_lift"]

    from oly_coach.types import KEYPOINTS, KP

    run = tmp_path / "a"
    run.mkdir()
    (run / "analysis.json").write_text(json.dumps(got | {"stature_m": 1.75, "stature_source": "given"}), encoding="utf-8")
    (run / "camera.json").write_text(json.dumps({"camera": {"width": 1080, "height": 1920, "roll": 0.0, "pitch": 0.0, "focal": 1650.0}}), encoding="utf-8")
    pose = np.zeros((n, len(KEYPOINTS), 2))
    for side in "lr":
        pose[:, KP[f"{side}_ankle"], 1] = 960 + below
    np.savez(run / "tracks.npz", bar_xy=np.stack([np.zeros(n), -y / scale], axis=1), bar_conf=np.ones(n), pose_xy=pose, pose_conf=np.ones(pose.shape[:2]))
    assert check.main([str(tmp_path), "--snatch-lockout-cm", "195"]) == 0
    text = capsys.readouterr().out
    assert "snatch, 195.0 cm by the tape, 1 of 1 lockouts used" in text
    assert "height_at_lift   195.0 cm" in text and "ratio 1.000, error +0.0 cm, scale off by +0.0%" in text
    assert "plate            177.8 cm" in text and "ratio 0.912, error -17.2 cm, scale off by -10.0%" in text
    assert f"{run}: plate 0.912 (-17.2 cm), height 0.965 (-6.9 cm), height_at_lift 1.000 (+0.0 cm), n=1" in text
    assert "tape" not in (check.main([str(tmp_path)]), capsys.readouterr().out)[1]  # only when asked
    with pytest.raises(SystemExit):
        check.main([str(tmp_path), "--jerk-lockout-cm", "2.05"])  # metres
