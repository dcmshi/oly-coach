import json

import pytest

from oly_coach import report
from oly_coach.analysis import analyse

from . import synth

FPS = synth.FPS


@pytest.fixture(scope="module")
def snatch_res():
    return analyse(synth.pull(top_x=0.06, catch_x=0.05, drop=0.30), FPS)  # one fault, one warning, some good


@pytest.fixture(scope="module")
def squat_res():
    bar = synth.squats(reps=3)
    return analyse(bar, FPS, synth.pose_for_rack(bar))


def all_results():
    bar, _ = synth.snatch()
    cj = synth.clean_and_jerk()
    sq = synth.squats(reps=2)
    return {
        "snatch": analyse(bar, FPS),
        "snatch_pose": analyse(bar, FPS, synth.pose_for_pull(bar)),
        "snatch_height": analyse(bar, FPS, synth.pose_for_pull(bar), height_m=1.80),
        "clean_and_jerk": analyse(cj, FPS, synth.pose_for_pull(cj)),
        "squat_pose": analyse(sq, FPS, synth.pose_for_rack(sq)),
        "jerk": analyse(synth.jerks(), FPS),
        "no_reps": analyse(synth.squats(reps=1, depth=0.1), FPS, lift="snatch"),
        "unreliable": analyse(synth.with_conf(bar, 0.35), FPS),
        "oblique": analyse(synth.with_aspect(bar, 0.6), FPS),
    }


RESULTS = all_results()


# ------------------------------------------------------------------- dict


@pytest.mark.parametrize("name", list(RESULTS))
def test_to_dict_round_trips_through_json(name):
    res = RESULTS[name]
    d = report.to_dict(res)
    back = json.loads(json.dumps(d, default=float))
    assert back["lift"] == res.analysis.lift
    assert back["fps"] == res.analysis.fps
    assert back["m_per_px"] == pytest.approx(res.analysis.m_per_px)
    assert back["facing"] == res.analysis.facing
    assert back["notes"] == res.analysis.notes
    assert back["stature_m"] == (pytest.approx(res.stature_m) if res.stature_m else None)
    assert back["stature_source"] == (("given" if res.stature_given else "plate") if res.stature_m else None)
    assert len(back["reps"]) == len(res.analysis.reps)
    for got, rep in zip(back["reps"], res.analysis.reps):
        assert got["index"] == rep.index and (got["start"], got["end"]) == (rep.start, rep.end)
        assert got["events"] == rep.events
        assert got["metrics"] == pytest.approx(rep.metrics)
        assert [f["code"] for f in got["findings"]] == [f.code for f in rep.findings]
        for f, orig in zip(got["findings"], rep.findings):
            assert set(f) == {"code", "severity", "message", "value", "unit", "threshold", "source", "rep"}
            assert (f["severity"], f["message"], f["rep"]) == (orig.severity, orig.message, orig.rep)


@pytest.mark.parametrize("name", list(RESULTS))
def test_to_dict_is_plain_data_after_the_json_default(name):
    """Everything left after json's default=float is a str, number, bool, None, list or dict."""
    text = json.dumps(report.to_dict(RESULTS[name]), default=float, allow_nan=False)
    assert json.loads(text)["lift"]


def test_to_dict_does_not_alias_the_analysis(snatch_res):
    d = report.to_dict(snatch_res)
    d["notes"].append("scribble")
    d["reps"][0]["metrics"]["peak_height_m"] = -1
    assert "scribble" not in snatch_res.analysis.notes
    assert snatch_res.analysis.reps[0].metrics["peak_height_m"] > 0


@pytest.mark.parametrize("name, source", [("snatch", None), ("snatch_pose", "plate"), ("snatch_height", "given"),
                                          ("squat_pose", "plate"), ("no_reps", None)])
def test_to_dict_says_where_the_stature_came_from(name, source):
    d = report.to_dict(RESULTS[name])
    assert d["stature_source"] == source
    assert (d["stature_m"] is None) == (source is None)


def test_result_built_without_the_new_field_reads_as_plate_estimate():
    """Callers that build Result with four arguments keep working, and keep the old wording."""
    from oly_coach.analysis import Result

    old = RESULTS["snatch_pose"]
    res = Result(old.analysis, old.bar, old.angles, 1.75)
    assert res.stature_given is False
    assert report.to_dict(res)["stature_source"] == "plate"
    assert "**Lifter height implied by that scale:** 1.75 m" in report.to_markdown(res)


# --------------------------------------------------------------- markdown


def test_markdown_header(snatch_res):
    md = report.to_markdown(snatch_res, "my clip.mp4")
    lines = md.splitlines()
    assert lines[0] == "# my clip.mp4"
    assert "**Lift:** snatch  " in lines
    assert "**Reps found:** 1  " in lines
    assert "**Scale:** 4.50 mm per pixel (from the 450 mm plate)" in lines
    assert md.endswith("\n")
    assert "implied by that scale" not in md  # no pose


def test_markdown_default_title_and_underscores(squat_res):
    md = report.to_markdown(squat_res)
    assert md.startswith("# Lift analysis\n")
    assert "**Lift:** back squat" in md and "back_squat" not in md
    assert "**Lifter height implied by that scale:** 1.69 m" in md


def test_markdown_says_when_the_height_was_given():
    given, implied = report.to_markdown(RESULTS["snatch_height"]), report.to_markdown(RESULTS["snatch_pose"])
    assert "**Lifter height as given:** 1.80 m" in given
    assert "implied by that scale" not in given
    assert f"**Lifter height implied by that scale:** {RESULTS['snatch_pose'].stature_m:.2f} m" in implied
    assert "as given" not in implied
    # the bar scale line is the plate's either way
    assert "**Scale:** 4.50 mm per pixel (from the 450 mm plate)" in given


def test_markdown_clean_findings_do_not_cite_snatch_norms():
    md = report.to_markdown(RESULTS["clean_and_jerk"])
    assert "no verified clean-specific norm" in md
    for line in md.splitlines():
        if line.startswith("- ") and "Jerk" not in line and "jerk" not in line:
            assert "reference: elite" not in line and "Nagao" not in line and "Garhammer" not in line, line


def test_markdown_notes_are_block_quotes(snatch_res):
    md = report.to_markdown(snatch_res)
    for note in snatch_res.analysis.notes:
        assert f"> {note}" in md


def test_markdown_has_a_section_and_metric_table_per_rep(squat_res):
    md = report.to_markdown(squat_res)
    assert [line for line in md.splitlines() if line.startswith("## ")] == ["## Rep 1", "## Rep 2", "## Rep 3"]
    assert md.count("| metric | value |") == 3
    rep = squat_res.analysis.reps[0]
    section = md.split("## Rep 1")[1].split("## Rep 2")[0]
    for name, value in rep.metrics.items():
        assert f"| {name} | {value:.3f} |" in section


def test_markdown_lists_findings_worst_first(snatch_res):
    rep = snatch_res.analysis.reps[0]
    severities = {f.severity for f in rep.findings}
    assert {"fault", "warn", "good"} <= severities
    md = report.to_markdown(snatch_res)
    bullets = [line for line in md.splitlines() if line.startswith("- ")]
    assert len(bullets) == len(rep.findings)
    order = [report.ORDER[line.split("**")[1]] for line in bullets]
    assert order == sorted(order)
    for f in rep.findings:
        line = next(b for b in bullets if f.message in b)
        assert line.startswith(f"- {report.ICON[f.severity]} **{f.severity}**")
        assert f.threshold in line and f.source in line


def test_markdown_omits_the_reference_when_a_finding_has_none(snatch_res):
    from copy import deepcopy

    res = deepcopy(snatch_res)
    f = res.analysis.reps[0].findings[0]
    f.threshold, f.source = "", ""
    line = next(b for b in report.to_markdown(res).splitlines() if f.message in b)
    assert "reference" not in line


def test_markdown_with_no_reps():
    md = report.to_markdown(RESULTS["no_reps"])
    assert "**Reps found:** 0" in md and "## Rep" not in md
    assert "> No complete rep was found" in md


@pytest.mark.parametrize("name", list(RESULTS))
def test_markdown_renders_every_kind_of_result(name):
    md = report.to_markdown(RESULTS[name], name)
    assert md.startswith(f"# {name}\n")
    assert md.count("## Rep ") == len(RESULTS[name].analysis.reps)


# ------------------------------------------------------------------ write


def test_write_creates_both_files(tmp_path, snatch_res):
    out = tmp_path / "nested" / "run"
    md, js = report.write(snatch_res, out, title="clip.mp4")
    assert (md, js) == (out / "report.md", out / "analysis.json")
    assert md.read_text(encoding="utf-8") == report.to_markdown(snatch_res, "clip.mp4")
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data == json.loads(json.dumps(report.to_dict(snatch_res), default=float))
    assert data["reps"][0]["findings"]


def test_write_overwrites_and_keeps_non_ascii(tmp_path):
    res = RESULTS["oblique"]  # its note has a degree sign
    report.write(RESULTS["snatch"], tmp_path)
    md, js = report.write(res, tmp_path, title="snatch – 60 kg")
    text = md.read_text(encoding="utf-8")
    assert text.startswith("# snatch – 60 kg") and "° off side-on" in text
    assert any("off side-on" in n for n in json.loads(js.read_text(encoding="utf-8"))["notes"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["analysis.json", "report.md"]


def test_report_states_the_filter_and_its_cutoff():
    from oly_coach.signal import CUTOFF_HZ

    bar = synth.snatch()[0]
    res = analyse(bar, synth.FPS)
    d = report.to_dict(res)
    assert d["filter"]["type"] == "butterworth" and d["filter"]["order"] == 4 and d["filter"]["zero_lag"] is True
    assert d["filter"]["cutoff_hz"] == CUTOFF_HZ == 6.0
    assert d["filter"]["residual_analysis_cutoff_hz"] is None or 1.0 <= d["filter"]["residual_analysis_cutoff_hz"] <= 24.0
    json.dumps(d)  # still serialisable
    assert "**Filter:** 4th-order zero-lag Butterworth low-pass at 6 Hz on the bar path (60 fps video)" in report.to_markdown(res)


def test_report_says_when_the_scale_came_from_the_lifters_height(snatch_bar, snatch_pose):
    from oly_coach.types import BarTrack

    bar = BarTrack(snatch_bar.xy_px, snatch_bar.radius_px, snatch_bar.conf, snatch_bar.aspect, at_lifter=True)
    res = analyse(bar, synth.FPS, snatch_pose, lift="snatch", height_m=1.80)
    text = report.to_markdown(res)
    assert "mm per pixel (from the lifter's height where they stand, not moved to where they lift: " in text  # no camera tilt here
    assert "; the 450 mm plate alone gives 4.50)" in text
    assert "(bar and body measurements are scaled to it, not to the plate)" in text
    d = report.to_dict(res)
    assert d["scale_source"] == "height" and d["plate_m_per_px"] == pytest.approx(0.0045)
    assert report.to_dict(analyse(snatch_bar, synth.FPS, snatch_pose, lift="snatch"))["scale_source"] == "plate"
