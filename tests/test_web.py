"""The web UI's server and exporters, on synthetic runs. The page itself is checked by looking at it."""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from datetime import UTC, datetime
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import quote, urlencode

import numpy as np
import pytest

from oly_coach import barpath, body3d, cli, report
from oly_coach.analysis import analyse
from oly_coach.trackers.barbell import fuse
from oly_coach.types import KP
from oly_coach.web import details, intake, media, server, tracks
from oly_coach.web.jobs import BadRequest, Options, Queue, analyze_command
from oly_coach.web.library import FILES, SOURCE, Library, NotFound, remember_video
from oly_coach.web.tree import Tree

from . import synth

FPS = synth.FPS


def write_run(out: Path, bar, pose=None, lift="back_squat", title="", plates=True, change=None) -> dict:
    """A run folder as `analyze` leaves it, from synthetic tracks. Returns its analysis."""
    out.mkdir(parents=True)
    fused = fuse([bar], pose, FPS) if plates else bar
    res = analyse(fused, FPS, pose, lift=lift)
    report.write(res, out, title=title or out.name + ".mp4")
    arrays = {"bar_xy": fused.xy_px, "bar_r": fused.radius_px, "bar_conf": fused.conf}
    if plates:
        arrays |= {"plate0_xy": bar.xy_px, "plate0_r": bar.radius_px, "plate0_conf": bar.conf}
    if pose is not None:
        arrays |= {"pose_xy": pose.xy_px, "pose_conf": pose.conf}
    np.savez_compressed(out / "tracks.npz", **arrays)
    (out / "keyframes.jpg").write_bytes(b"\xff\xd8 a sheet")
    d = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    if change:
        change(d)
        (out / "analysis.json").write_text(json.dumps(d), encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Two training days in a block, laid out as `batch` does, and the folder of their videos."""
    top = tmp_path_factory.mktemp("web")
    root, videos = top / "runs", top / "videos"
    squats = synth.squats(3)

    def one_missed(d):
        d["reps"][-1]["failed"] = True
        d["reps"][0]["metrics"]["odd"] = float("nan")

    write_run(root / "block 1/day 2/back squat set 1 @ 100kg", squats, synth.pose_for_rack(squats), change=one_missed)
    write_run(root / "block 1/day 10/IMG_0001", synth.snatch()[0], lift="snatch")
    (root / "index.md").write_text(
        "# Spring block\n\n| clip | lift | load | reps | peak speed (m/s) | flags | notes |\n|---|---|---|---|---|---|---|\n"
        "| [block 1/day 2/back squat set 1 @ 100kg.mp4](<x/report.md>) | back squat | 100 kg | 2 | 1.0 |  |  |\n"
        "| block 1/day 2/clean pull set 1 @ 120kg.mp4 | clean pull | 120 kg |  |  |  | skipped: no analysis for this exercise yet |\n",
        encoding="utf-8")
    day = videos / "block 1/day 2"
    day.mkdir(parents=True)
    centres = np.full((len(squats), 2), 100.0)
    synth.write_video(day / "back squat set 1 @ 100kg.mp4", centres, fps=FPS, size=(120, 90), radius=10)
    (day / "not analysed set 1.mp4").write_bytes(b"later")
    (top / "secret.txt").write_text("private", encoding="utf-8")
    return root, videos


SQUAT, SNATCH = "block 1/day 2/back squat set 1 @ 100kg", "block 1/day 10/IMG_0001"


class Client:
    def __init__(self, port: int):
        self.port = port

    def __call__(self, path: str, method: str = "GET", **headers):
        """(status, headers, body). `path` is sent as it is; pass `Range_="..."` style names for reserved words."""
        c = HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request(method, path, headers={k.rstrip("_").replace("_", "-"): v for k, v in headers.items()})
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, r.headers, body

    def json(self, path: str, **kw):
        status, _, body = self(path, **kw)
        return status, json.loads(body)

    def post(self, path: str, value=None, body: bytes | None = None, **headers):
        """A POST as this server's own page would send it: (status, answer)."""
        c = HTTPConnection("127.0.0.1", self.port, timeout=30)
        sent = body if body is not None else json.dumps(value).encode() if value is not None else None
        c.request("POST", path, body=sent, headers={"Origin": f"http://127.0.0.1:{self.port}"} | headers)
        r = c.getresponse()
        answer = json.loads(r.read())
        c.close()
        return r.status, answer


@pytest.fixture(scope="module")
def serving():
    """Start a server on a folder of runs; all of them stop when this file's tests are done."""
    running = []

    def start(root, videos=None, queue=None) -> Client:
        s = server.make_server(root, videos, queue=queue)
        threading.Thread(target=s.serve_forever, args=(0.02,), daemon=True).start()
        running.append(s)
        return Client(s.server_port)

    yield start
    for s in running:
        s.shutdown()
        s.server_close()
        s.app.queue.close()


@pytest.fixture(scope="module")
def get(serving, runs):
    return serving(*runs)


def at(path: str, run: str, **more) -> str:
    return f"{path}?{urlencode({'id': run, **more})}"


# --------------------------------------------------------------------- overview and clip


def test_overview_lists_clips_by_day_with_failed_attempts(get):
    status, d = get.json("/api/overview")
    assert status == 200 and d["title"] == "Spring block"
    assert [c["id"] for c in d["clips"]] == [SQUAT, SNATCH]  # day 2 before day 10
    squat, snatch = d["clips"]
    assert (squat["exercise"], squat["set"], squat["load"], squat["lift"]) == ("back squat", 1, "100 kg", "back_squat")
    assert [r["failed"] for r in squat["reps"]] == [False, False, True]
    assert all(r["speed"] > 0 for r in squat["reps"])
    assert not snatch["labelled"] and snatch["exercise"] == "" and snatch["lift"] == snatch["analysed_as"] == "snatch"
    assert squat["video"] and not snatch["video"]


def test_overview_says_why_clips_have_no_results(get):
    _, d = get.json("/api/overview")
    assert {(m["name"], m["kind"], m["why"]) for m in d["missing"]} == {
        ("clean pull set 1 @ 120kg", "skipped", "no analysis for this exercise yet"),
        ("not analysed set 1", "new", "not analysed yet")}


def test_flags_are_the_warnings_and_faults(tmp_path):
    write_run(tmp_path / "r/snatch", synth.snatch(caught_forward=True, drop=0.3)[0], lift="snatch")
    (rep,) = Library(tmp_path / "r").overview()["clips"][0]["reps"]
    assert ["caught_forward", "fault"] in rep["flags"] and rep["worst"] == "fault"
    assert all(severity in ("warn", "fault") for _, severity in rep["flags"])


def test_unfinished_and_unreadable_runs_are_listed_not_fatal(tmp_path):
    write_run(tmp_path / "good", synth.squats(1))
    (tmp_path / "crashed").mkdir()
    (tmp_path / "crashed/crash.log").write_text("", encoding="utf-8")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken/analysis.json").write_text("{", encoding="utf-8")
    d = Library(tmp_path).overview()
    assert [c["id"] for c in d["clips"]] == ["good"]
    assert {(m["name"], m["kind"]) for m in d["missing"]} == {("crashed", "unfinished"), ("broken", "unreadable")}


def test_overview_follows_a_new_analysis(tmp_path):
    write_run(tmp_path / "clip", synth.squats(1))
    lib = Library(tmp_path)
    assert len(lib.overview()["clips"][0]["reps"]) == 1
    d = json.loads((tmp_path / "clip/analysis.json").read_text(encoding="utf-8"))
    d["reps"] = []
    time.sleep(0.02)
    (tmp_path / "clip/analysis.json").write_text(json.dumps(d), encoding="utf-8")
    assert lib.overview()["clips"][0]["reps"] == []


def test_clip_has_the_report_and_no_nan(get):
    status, d = get.json(at("/api/clip", SQUAT))
    assert status == 200 and d["fps"] == FPS and len(d["reps"]) == 3
    assert d["reps"][0]["metrics"]["odd"] is None  # NaN is not JSON
    assert d["reps"][0]["failed"] is False and d["reps"][2]["failed"] is True
    assert d["files"] == ["keyframes.jpg", "report.md"] and d["tracks"] and not d["body"] and not d["cloud"]
    assert d["review"] is None and d["reps"][0]["findings"]


def test_the_page_is_told_which_scale_was_used(tmp_path):
    def moved(d):
        d |= {"m_per_px": 0.0044, "scale_source": "height_at_lift", "plate_m_per_px": 0.004, "height_m_per_px": 0.0042, "scale_why": ""}

    def not_moved(d):
        d |= {"scale_source": "height", "plate_m_per_px": 0.004, "height_m_per_px": None, "scale_why": "the camera was too low"}

    def older(d):
        for k in ("scale_source", "plate_m_per_px", "height_m_per_px", "scale_why"):
            del d[k]

    for name, change in (("a", moved), ("b", not_moved), ("c", older)):
        write_run(tmp_path / name, synth.squats(1), change=change)
    a, b, c = (Library(tmp_path).clip(name)["scale"] for name in "abc")
    assert (a["from"], a["mm_per_px"], a["standing_mm_per_px"], a["plate_mm_per_px"]) == ("height_at_lift", pytest.approx(4.4), pytest.approx(4.2), pytest.approx(4.0))
    assert (b["from"], b["standing_mm_per_px"], b["why"]) == ("height", None, "the camera was too low")
    assert (c["from"], c["plate_mm_per_px"], c["standing_mm_per_px"], c["why"]) == ("plate", None, None, "")


def test_a_single_run_can_be_the_root(runs, serving):
    get = serving(runs[0] / SQUAT)
    _, d = get.json("/api/overview")
    assert [(c["id"], c["folder"]) for c in d["clips"]] == [(".", ".")]
    assert get(at("/api/frames", "."))[0] == 200


def test_review_is_shown_with_what_it_objects_to(tmp_path):
    write_run(tmp_path / "clip", synth.squats(1))
    verdict = {"lift_seen": "front_squat", "lift_agrees": False, "reps": [], "missed_lifts": 1, "missed_where": "", "concerns": [], "summary": "s"}
    (tmp_path / "clip/review.json").write_text(json.dumps({"model": "m", "review": verdict}), encoding="utf-8")
    lib = Library(tmp_path)
    assert lib.clip("clip")["review"]["problems"] == ["lift looks like front squat", "1 lift missed"]
    (tmp_path / "clip/review.json").write_text("[]", encoding="utf-8")
    assert lib.clip("clip")["review"] is None


# ------------------------------------------------------------------------------ bar path


def from_an_angle(degrees: float, reps: int = 1, lift: str = "snatch"):
    """The analysis of a lift, filmed with both plates in view from `degrees` off side-on."""
    bar = {"snatch": synth.pull(), "clean_and_jerk": synth.clean_and_jerk()}.get(lift, synth.squats(reps))
    if reps > 1 and lift == "snatch":
        bar = synth.repeat_from_floor(bar, reps)
    pose = synth.pose_for_rack(bar) if "squat" in lift else synth.pose_for_pull(bar)
    plates, pose, camera = synth.filmed(bar, pose, degrees)
    return analyse(fuse(plates, pose, FPS), FPS, pose, lift=lift, height_m=synth.STATURE, camera=camera)


def written(res, out: Path) -> Library:
    out.mkdir(parents=True)
    report.write(res, out, title=out.name + ".mp4")
    return Library(out.parent)


def test_the_page_is_told_how_far_to_trust_the_bar_path(tmp_path):
    lib = written(from_an_angle(40, reps=3), tmp_path / "r/good")
    clip, (entry,) = lib.clip("good"), lib.overview()["clips"]
    assert clip["forward"]["quality"] == "approximate" and 0 < clip["forward"]["margin_low_m"] < clip["forward"]["margin_overhead_m"]
    assert entry["forward"] == clip["forward"] and entry["consistency"] == clip["consistency"] and entry["consistency"]["reps"] == 3
    assert all(len(r["path"]["forward_m"]) == len(r["path"]["height_m"]) > 1 for r in clip["reps"])

    far = written(from_an_angle(60), tmp_path / "r/far").clip("far")
    assert far["forward"]["quality"] == "left_out" and far["forward"]["why"] and far["consistency"] == {}


@pytest.mark.parametrize("notes, quality", [([], "measured"), (["Camera is about 41° off side-on (the plate appears as an ellipse)."], "left_out")])
def test_runs_from_before_bar_paths_were_kept(tmp_path, notes, quality):
    def older(d):
        d["notes"] = notes
        for key in ("horizontal", "consistency"):
            del d[key]
        for r in d["reps"]:
            del r["path"]

    write_run(tmp_path / "clip", synth.squats(1), change=older)
    clip = Library(tmp_path).clip("clip")
    assert clip["forward"]["quality"] == quality and clip["forward"]["old"] and clip["consistency"] == {}
    assert bool(clip["forward"]["why"]) == (quality == "left_out")


def keys_of(name: str, file: str) -> set[str]:
    """The keys of an object literal in one of the page's modules."""
    body = re.search(rf"^(?:export )?const {name} = \{{\n(.*?)^\}};", (server.STATIC / "js" / file).read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL)
    assert body, name
    return set(re.findall(r"(?:^|, |\{ )\s*(\w+): ", re.sub(r'"[^"]*"', '""', body[1]), re.MULTILINE))


def test_everything_the_analysis_reports_has_a_name_on_the_page():
    source = Path(sys.modules[analyse.__module__].__file__ or "").read_text(encoding="utf-8")
    codes = set(re.findall(r'Finding\(\s*"(\w+)"', source))
    assert {"path_deviation", "bar_turn", "bar_over_foot", "press_dip_forward"} <= codes
    assert codes <= keys_of("FLAGS", "labels.js")
    documented = set(re.findall(r"`(\w+_(?:m|deg|mps|s|pct|stature))`", (Path(__file__).parents[1] / "docs/metrics.md").read_text(encoding="utf-8")))
    aside = {"path_spread_max_m", "path_spread_max_height_m"}  # said in words beside the spread
    settings = {"margin_low_m", "margin_overhead_m", "stature_m"}
    assert documented - aside - settings <= keys_of("METRICS", "labels.js")
    moments = {*barpath.PHASES, *barpath.SQUAT_PHASES}
    assert moments <= keys_of("EVENTS", "labels.js")
    assert moments - {"liftoff", "jerk_dip_start", "descent_start"} == keys_of("TO", "path.js")  # how each stretch is drawn


@pytest.fixture(scope="module")
def in_node(tmp_path_factory):
    """Runs a line of JavaScript against the page's modules that need no browser, with `given` as its input."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    folder = tmp_path_factory.mktemp("js")
    for name in ("dom.js", "labels.js", "path.js"):
        shutil.copy(server.STATIC / "js" / name, folder)
    (folder / "package.json").write_text('{"type": "module"}', encoding="utf-8")

    def run(expression: str, given):
        (folder / "run.js").write_text('import { readFileSync } from "node:fs";\nimport * as labels from "./labels.js";\nimport { Track } from "./path.js";\n'
                                       f'const given = JSON.parse(readFileSync(0, "utf8"));\nconsole.log(JSON.stringify({expression}));\n', encoding="utf-8")
        done = subprocess.run([node, "run.js"], cwd=folder, input=json.dumps(given), capture_output=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


def test_notes_about_the_camera_are_told_apart(in_node):
    notes = [n for res in (from_an_angle(40, reps=3), from_an_angle(60)) for n in res.analysis.notes if n.startswith(("Filmed", "Camera", "Bar path"))]
    assert len(notes) == 3
    near, spread, far = in_node("given.map(labels.note)", notes)
    assert re.fullmatch(r"Filmed \d+° off side-on: bar path ±(\d to )?\d cm", near["title"]) and near["calm"]
    assert spread["level"] == 3 and spread["title"] == "Spread between the reps"  # shown with the reps, from the numbers
    (part,) = in_node("given.map(labels.note)", [notes[1].replace("3 reps", "3 cleans")])
    assert part["title"] == "Spread between the cleans"
    assert re.fullmatch(r"Filmed \d+° off side-on: bar path left out", far["title"]) and far["calm"]


def test_a_point_of_the_path_is_the_frame_it_was_measured_in(in_node, tmp_path):
    (rep,) = written(from_an_angle(40, lift="clean_and_jerk"), tmp_path / "r/clip").clip("clip")["reps"]
    n, events = rep["path"]["points_per_phase"], [rep["events"][p] for p in rep["path"]["phases"]]
    assert len(events) == len(barpath.PHASES)
    got = in_node("((t) => ({ parts: t.parts.map((p) => [p.name, p.from, p.to]), frames: t.at.map((_, k) => t.frameOf(k * t.n)), index: t.at.map((f) => t.indexAt(f)),"
                  " outside: [t.indexAt(t.at[0] - 1), t.indexAt(t.at.at(-1) + 1)], furthest: t.parts.map((p) => t.extremes(p)) }))(new Track(given))", rep)
    assert got["frames"] == events and got["index"] == pytest.approx([k * n for k in range(len(events))])
    assert got["outside"] == [None, None]
    assert got["parts"] == [["liftoff", 0, 4 * n], ["jerk_dip_start", 5 * n, 10 * n]]
    m = rep["metrics"]
    told = [[m["path_max_forward_m"], m["path_max_forward_height_m"]], [-m["path_max_backward_m"], m["path_max_backward_height_m"]]]
    np.testing.assert_allclose(got["furthest"][0], told)
    jerk = np.array(rep["path"]["forward_m"])[5 * n: 9 * n + 1]  # from the dip to its catch, about its own start
    assert [x for x, _ in got["furthest"][1]] == pytest.approx([jerk.max() - jerk[0], jerk.min() - jerk[0]])


# -------------------------------------------------------------------------------- tracks


def test_pack_round_trip_is_aligned():
    given = {"a": np.arange(3, dtype=np.uint8), "b": np.arange(6, dtype=np.int16).reshape(3, 2), "c": np.array([1.5, np.nan], np.float32)}
    head, back = tracks.unpack(tracks.pack({"n": 3, "é": 1}, given))
    assert head["n"] == 3 and head["é"] == 1 and all(s["offset"] % 4 == 0 for s in head["arrays"])
    for name, a in given.items():
        assert back[name].dtype == a.dtype
        np.testing.assert_array_equal(back[name], a)


def test_tracks_carry_the_analysis_kinematics(get, runs):
    status, headers, body = get(at("/api/frames", SQUAT))
    assert status == 200 and headers["Content-Type"] == "application/octet-stream"
    head, a = tracks.unpack(body)
    bar = synth.squats(3)
    pose = synth.pose_for_rack(bar)
    k = analyse(fuse([bar], pose, FPS), FPS, pose, lift="back_squat").bar
    assert head["n"] == len(bar) and head["fps"] == FPS
    np.testing.assert_allclose(a["height"], k.y, atol=1e-5)
    np.testing.assert_allclose(a["vy"], k.vy, atol=1e-4)
    seen = a["pose_conf"][:, KP["l_knee"]] > 0
    np.testing.assert_allclose(a["pose"][seen, KP["l_knee"]] * head["px_unit"], pose.xy_px[seen, KP["l_knee"]], atol=head["px_unit"])
    np.testing.assert_allclose(a["path"] * head["px_unit"], a["bar"] * head["px_unit"], atol=3.0)  # smoothed, but the same path
    assert set(a["bar_by"]) == {tracks.PLATE}


def test_tracks_say_how_the_bar_was_located(tmp_path):
    bar = synth.squats(1)
    conf = np.ones(len(bar))
    conf[10:20], conf[20:30], conf[30:35] = 0.45, 0.35, 0.0
    bar.xy_px[30:35] = np.nan
    write_run(tmp_path / "old", synth.with_conf(bar, conf), plates=False)  # cached before the plates were kept apart
    _, a = tracks.unpack(tracks.message(tmp_path / "old"))
    assert [set(a["bar_by"][s]) for s in (slice(0, 10), slice(10, 20), slice(20, 30), slice(30, 35))] == [
        {tracks.PLATE}, {tracks.SHAFT}, {tracks.HANDS}, {tracks.LOST}]
    assert (a["bar"][30:35] == tracks.UNKNOWN).all() and "pose" not in a


def test_body_model_stands_on_the_floor_facing_forward(tmp_path):
    out = tmp_path / "clip"
    write_run(out, synth.squats(1))
    joints = synth.figure3d(knee=180, yaw=0, n=40)
    joints[20:] += [0.5, 0.2, 1.0]  # the second stretch is somewhere else, as the model may put it
    np.savez(out / "body3d.npz", frames=np.r_[10:30, 60:80], joints=joints, names=np.array(body3d.NAMES), up=np.array([0.0, -1.0, 0.0]), model="m")
    head, a = tracks.unpack(tracks.message(out))
    j = a["body_joints"]
    at = {n: j[:, i] for i, n in enumerate(head["body"]["names"])}
    assert a["body_frames"].tolist() == [*range(10, 30), *range(60, 80)]
    np.testing.assert_allclose(np.minimum(at["l_toe"], at["l_ankle"])[:, 1], 0, atol=0.02)
    assert (at["head"][:, 1] > 1.4).all()  # y is up
    np.testing.assert_allclose(at["l_ankle"][0], at["l_ankle"][30], atol=0.02)
    np.testing.assert_allclose(head["body"]["forward"], [1, 0, 0], atol=0.02)


def test_a_damaged_body_model_or_cache_does_not_take_the_page_down(tmp_path, serving):
    write_run(tmp_path / "a", synth.squats(1))
    (tmp_path / "a/body3d.npz").write_bytes(b"not a zip")
    head, a = tracks.unpack(tracks.message(tmp_path / "a"))
    assert "body" not in head and "body_joints" not in a
    (tmp_path / "a/tracks.npz").write_bytes(b"not a zip")
    status, d = serving(tmp_path).json(at("/api/frames", "a"))
    assert status == 404 and "analyse the clip again" in d["error"]


# ---------------------------------------------------------------- the page and what it may load


def test_the_page_is_served_with_a_policy_that_keeps_it_local(get):
    status, headers, body = get("/")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert "default-src 'none'" in headers["Content-Security-Policy"] and "http" not in headers["Content-Security-Policy"]
    for path in re.findall(r'(?:src|href)="(/static/[^"]+)"', body.decode()):
        assert get(path)[0] == 200, path


def test_nothing_in_the_page_points_outside():
    for path in server.STATIC.rglob("*"):
        if path.is_file():
            assert path.suffix in server.STATIC_TYPES
            if path.suffix in (".woff2", ".txt"):  # a typeface, and its licence
                continue
            found = set(re.findall(r"(?:https?:)?//[\w.-]+\.\w+", path.read_text(encoding="utf-8")))
            assert found <= {"http://www.w3.org"}, path  # the SVG namespace: a name, not an address


def test_the_typeface_is_small_and_comes_with_its_licence():
    fonts = server.STATIC / "fonts"
    faces = {path.name for path in fonts.glob("*.woff2")}
    used = {name for path in (server.STATIC / "css").glob("*.css") for name in re.findall(r"/static/fonts/([\w-]+\.woff2)", path.read_text(encoding="utf-8"))}
    assert used == faces and sum((fonts / f).stat().st_size for f in faces) < 60_000
    for face in faces:
        family = face.split(".")[0].split("-")[0]
        assert "SIL OPEN FONT LICENSE" in (fonts / f"{family}-OFL.txt").read_text(encoding="utf-8").upper()


# Severe colour blindness as a matrix on linear RGB (Machado, Oliveira and Fernandes 2009).
SEEN_AS = {
    "normal": np.eye(3),
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}


def linear(colour: str) -> np.ndarray:
    c = np.array([int(colour[i: i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(rgb: np.ndarray) -> np.ndarray:
    lms = np.cbrt(np.array([[0.41222147, 0.53633254, 0.05144599], [0.2119035, 0.68069955, 0.10739696], [0.08830246, 0.28171884, 0.6299787]]) @ rgb)
    return np.array([[0.21045426, 0.79361779, -0.00407205], [1.9779985, -2.42859221, 0.45059371], [0.02590404, 0.78277177, -0.80867577]]) @ lms


def contrast(a: str, b: str) -> float:
    low, high = sorted(float(np.array([0.2126, 0.7152, 0.0722]) @ linear(c)) for c in (a, b))
    return (high + 0.05) / (low + 0.05)


def closest(colours: list[str], eyes: str) -> float:
    """How far apart the two most alike of them are, in OKLab x 100, to someone with these eyes."""
    seen = [oklab(np.clip(SEEN_AS[eyes] @ linear(c), 0, 1)) for c in colours]
    return min(100 * float(np.linalg.norm(a - b)) for i, a in enumerate(seen) for b in seen[i + 1:])


PALETTES = [(path.stem, "dark" if dark else "light", dict(re.findall(r"--([\w-]+): (#[0-9a-f]{6});", body)))
            for path in sorted((server.STATIC / "css").glob("palette*.css"))
            for dark, body in re.findall(r"^:root(\[data-theme=\"dark\"\])? \{(.*?)^\}", path.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL)]


def test_every_palette_has_every_colour_in_both_themes():
    assert len(PALETTES) == 2 and len({frozenset(c) for _, _, c in PALETTES}) == 1
    assert {theme for _, theme, _ in PALETTES} == {"light", "dark"}


@pytest.mark.parametrize("colours", [pytest.param(c, id=f"{name}-{theme}") for name, theme, c in PALETTES])
def test_colours_that_mean_something_can_be_told_apart_and_text_can_be_read(colours):
    meaning = [colours[n] for n in ("accent", "by-plate", "by-shaft", "by-hands", "warn", "fault")]
    assert closest(meaning, "normal") >= 15
    for eyes in ("protan", "deutan", "tritan"):
        assert closest(meaning, eyes) >= 8, eyes
    grounds = ("floor", "panel", "raised", "stage", "band")
    for text, on, least in (("ink", (*grounds, "hover", "chip", "warn-wash", "fault-wash", "accent-wash"), 7), ("ink-3", grounds, 4.5),
                            ("ink-2", (*grounds, "hover", "chip", "warn-wash", "fault-wash", "accent-wash"), 4.5), ("fault", ("panel", "tile-hover"), 4.5),
                            ("warn-ink", ("panel", "warn-wash"), 4.5), ("on-accent", ("accent", "accent-hover"), 4.5), ("on-fault", ("fault",), 4.5),
                            ("on-ink", ("ink",), 4.5), ("accent", ("panel", "band"), 3), ("rep", ("panel",), 3), ("by-plate", ("panel",), 3),
                            ("by-shaft", ("panel",), 3), ("by-hands", ("panel",), 3)):
        for ground in on:
            assert contrast(colours[text], colours[ground]) >= least, f"{text} on {ground}"


def test_colours_on_the_video_can_be_told_apart():
    line = next(line for line in (server.STATIC / "js/overlay.js").read_text(encoding="utf-8").splitlines() if line.startswith("const LOCATED"))
    colours = re.findall(r"#[0-9a-f]{6}", line)
    assert len(colours) == 3 and all(closest(colours, eyes) >= 12 for eyes in SEEN_AS)


def test_modules_import_only_files_that_exist():
    for path in (server.STATIC / "js").glob("*.js"):
        for name in re.findall(r'^(?:import|export) .*?from "(.+?)"', path.read_text(encoding="utf-8"), re.MULTILINE):
            assert (path.parent / name).is_file(), f"{path.name} imports {name}"


# ----------------------------------------------------------------------------- path safety

BAD_IDS = ["", "..", "../runs", "../../secret.txt", "block 1/../../secret.txt", "block 1/day 2/../day 2/back squat set 1 @ 100kg", "/", "//host/share",
           "\\\\host\\share", "C:/Windows", "C:\\Windows", "block 1\\day 2", "block 1/day 2", "block 1//day 2", "./" + SQUAT, "nope", "a\0b", "CON"]


@pytest.mark.parametrize("run", BAD_IDS)
@pytest.mark.parametrize("path", ["/api/clip", "/api/frames", "/api/video", "/media/video", "/media/preview", "/media/cloud", "/media/file"])
def test_a_run_id_cannot_reach_anything_but_a_run(get, path, run):
    status, d = get.json(at(path, run, name="keyframes.jpg"))
    assert status == 404 and "private" not in json.dumps(d)


@pytest.mark.parametrize("name", ["tracks.npz", "source.json", "analysis.json", "../IMG_0001/keyframes.jpg", "..\\..\\..\\..\\secret.txt", "", "C:/Windows/win.ini",
                                  "overlay.mp4"])
def test_only_listed_files_of_a_run_are_served(get, name):
    assert get(at("/media/file", SQUAT, name=name))[0] == 404


@pytest.mark.parametrize("path", ["/static/../server.py", "/static/%2e%2e/server.py", "/static/..%5cserver.py", "/static//etc/passwd", "/static/C:/Windows/win.ini",
                                  "/static/", "/static/js", "/secret.txt", "/../secret.txt"])
def test_static_files_stay_in_their_folder(get, path):
    status, _, body = get(path)
    assert status == 404 and b"import" not in body


def test_a_recorded_path_is_served_only_if_it_is_a_video(tmp_path, serving):
    write_run(tmp_path / "runs/clip", synth.squats(1))
    secret = tmp_path / "secret.txt"
    secret.write_text("private", encoding="utf-8")
    (tmp_path / "runs/clip" / SOURCE).write_text(json.dumps({"video": str(secret)}), encoding="utf-8")
    status, d = serving(tmp_path / "runs").json(at("/media/video", "clip"))
    assert status == 404 and "private" not in json.dumps(d)


def test_requests_under_another_name_are_refused(get):
    assert get("/api/overview", Host="evil.example")[0] == 403  # a site whose name was pointed at this machine
    assert get("/api/overview", Host=f"localhost:{get.port}")[0] == 200
    assert get("/api/overview", Host=f"127.0.0.1:{get.port + 1}")[0] == 403


@pytest.mark.parametrize("path", [f"/api/preview?id={quote(SQUAT)}", "/api/upload?name=a.mp4", "/api/jobs", "/api/about", "/api/tags/rename", "/api/undo", "/api/jobs/cancel?job=1",
                                  "/api/jobs/dismiss?job=1"])
def test_only_this_servers_page_can_change_anything(get, runs, path):
    for origin in ("http://evil.example", "null", "http://localhost:3000", f"https://127.0.0.1:{get.port}", f"http://127.0.0.1:{get.port}.evil.example"):
        assert get.post(path, {}, Origin=origin)[0] == 403, origin
    assert get(path, method="POST")[0] == 403  # browsers always say where a POST comes from
    assert get.post(path, {}, Origin="http://evil.example", Host="evil.example")[0] == 403  # a name pointed at this machine
    assert get(path)[0] in (200, 404)  # asking with GET changes nothing
    assert not (runs[0] / "uploads").exists() and get.json("/api/jobs")[1]["jobs"] == []


def test_a_refused_request_gets_its_answer_whatever_it_was_sending(get):
    """Closing the connection with the rest unread would reset it, and the reason for the refusal could be lost."""
    much = b"x" * 3_000_000
    for _ in range(5):
        assert get.post("/api/upload?name=a.mp4", body=much, Origin="http://evil.example")[0] == 403
        assert get.post("/api/upload?name=a.txt", body=much)[0] == 415
        assert get.post("/api/about", body=much)[0] == 400


def test_what_a_request_sent_for_nothing_is_not_taken_for_the_next_one(get):
    c = HTTPConnection("127.0.0.1", get.port, timeout=30)
    for _ in range(3):
        c.request("POST", "/api/nowhere", body=b"GET / HTTP/1.1\r\n\r\n" * 20, headers={"Origin": f"http://127.0.0.1:{get.port}"})
        r = c.getresponse()
        assert r.status == 404 and "no such page: /api/nowhere" in json.loads(r.read())["error"]
    c.close()


def test_reading_addresses_take_no_posts(get):
    assert get.post(at("/api/clip", SQUAT))[0] == 404


def test_only_this_machine_can_connect(runs):
    s = server.make_server(runs[0])
    assert s.server_address[0] == "127.0.0.1"
    s.server_close()


# ----------------------------------------------------------------------------------- video


@pytest.mark.parametrize("asked, expected", [
    (None, None), ("bytes=0-", (0, 99)), ("bytes=0-0", (0, 0)), ("bytes=10-19", (10, 19)), ("bytes=90-500", (90, 99)), ("bytes=-10", (90, 99)),
    ("bytes=-500", (0, 99)), ("bytes=0-1,5-6", None), ("bytes=-", None), ("items=0-5", None), ("bytes=9-5", None)])
def test_byte_range(asked, expected):
    assert server.byte_range(asked, 100) == expected


@pytest.mark.parametrize("asked", ["bytes=100-", "bytes=500-600", "bytes=-0"])
def test_byte_range_outside_the_file(asked):
    with pytest.raises(server.BadRange):
        server.byte_range(asked, 100)


def test_video_is_served_in_ranges(get, runs):
    whole = (runs[1] / f"{SQUAT}.mp4").read_bytes()
    url = at("/media/video", SQUAT)
    status, headers, body = get(url)
    assert status == 200 and body == whole and headers["Accept-Ranges"] == "bytes" and headers["Content-Type"] == "video/mp4"
    status, headers, body = get(url, Range="bytes=100-199")
    assert status == 206 and body == whole[100:200] and headers["Content-Range"] == f"bytes 100-199/{len(whole)}"
    assert get(url, Range="bytes=-50")[2] == whole[-50:]
    status, headers, body = get(url, Range=f"bytes={len(whole)}-")
    assert status == 416 and headers["Content-Range"] == f"bytes */{len(whole)}" and body == b""
    status, headers, body = get(url, method="HEAD")
    assert status == 200 and int(headers["Content-Length"]) == len(whole) and body == b""
    assert get(url, If_None_Match=headers["ETag"])[0] == 304
    assert get(url, Range="bytes=0-9", If_Range='"older"')[0] == 200  # the file changed since: send all of it


def test_video_info_has_a_time_for_every_tracked_frame(get):
    status, d = get.json(at("/api/video", SQUAT))
    n = len(synth.squats(3))
    assert status == 200 and d["codec"] == "h264" and d["size"] == [90, 120] and d["matches"] and d["preview"] == "none"
    np.testing.assert_allclose(d["times"], np.arange(n) / FPS, atol=2e-3)


def test_a_video_of_another_length_is_called_out(runs):
    d = media.info(runs[1] / f"{SQUAT}.mp4", 1000, FPS)
    assert not d["matches"] and d["times"] is None and d["frames"] == len(synth.squats(3))


def test_a_run_whose_video_is_missing_still_opens(get):
    _, d = get.json(at("/api/clip", SNATCH))
    assert d["video"] is False and d["videos_folder"] is True and "keyframes.jpg" in d["files"]
    assert get(at("/media/video", SNATCH))[0] == get(at("/api/video", SNATCH))[0] == 404
    assert get.post(at("/api/preview", SNATCH))[0] == 404
    assert get(at("/api/frames", SNATCH))[0] == 200
    status, headers, body = get(at("/media/file", SNATCH, name="keyframes.jpg"))
    assert status == 200 and headers["Content-Type"] == "image/jpeg" and body.startswith(b"\xff\xd8")


def test_playable_copy_keeps_every_frame(get, runs):
    url = at("/api/preview", SQUAT)
    assert get(at("/media/preview", SQUAT))[0] == 404
    assert get.post(url)[1]["state"] in ("working", "ready")
    for _ in range(300):
        state = get.json(url)[1]
        if state["state"] != "working":
            break
        time.sleep(0.05)
    assert state["state"] == "ready", state
    status, headers, body = get(at("/media/preview", SQUAT), Range="bytes=0-99")
    assert status == 206 and headers["Content-Type"] == "video/mp4" and len(body) == 100
    codec, _, times = media.inspect(runs[0] / SQUAT / "web_preview.mp4")
    assert codec == "h264"
    np.testing.assert_allclose(times, media.inspect(runs[1] / f"{SQUAT}.mp4")[2], atol=2e-3)


def test_a_playable_copy_is_made_without_the_graphics_chip_if_need_be(runs, tmp_path, monkeypatch):
    video, run = runs[1] / f"{SQUAT}.mp4", tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(media, "_DECODING", (["-hwaccel", "no such thing"], []))
    job = media.Job()
    media.Previews._make(run, video, job)
    assert job.state == "ready" and media.inspect(run / "web_preview.mp4")[0] == "h264"

    (run / "web_preview.mp4").unlink()
    monkeypatch.setattr(media, "_DECODING", (["-hwaccel", "no such thing"],))
    job = media.Job()
    media.Previews._make(run, video, job)
    assert job.state == "failed" and job.why and list(run.iterdir()) == []


def test_a_failed_copy_says_so(tmp_path):
    (tmp_path / "run").mkdir()
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    p = media.Previews()
    p.start(tmp_path / "run", bad)
    for _ in range(200):
        state = p.status(tmp_path / "run", bad)
        if state["state"] != "working":
            break
        time.sleep(0.05)
    assert state["state"] == "failed" and state["why"] and not list((tmp_path / "run").iterdir())


# -------------------------------------------------------------------- where the videos are


def video(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"v")
    return path


def test_the_recorded_video_comes_first(tmp_path):
    write_run(tmp_path / "runs/clip", synth.squats(1))
    video(tmp_path / "videos/clip.mp4")
    mine = video(tmp_path / "elsewhere/camera name é.MOV")
    remember_video(tmp_path / "runs/clip", mine)
    lib = Library(tmp_path / "runs", tmp_path / "videos")
    assert lib.video("clip") == mine.resolve()
    mine.unlink()  # moved since: fall back to the folder
    assert lib.video("clip") == (tmp_path / "videos/clip.mp4").resolve()


@pytest.mark.parametrize("run, where", [("day/clip @ 62.5", "day/clip @ 62.5.mov"), ("deeper/block/day/clip", "day/clip.mp4")])
def test_videos_are_found_by_relative_path(tmp_path, run, where):
    write_run(tmp_path / "runs" / run, synth.squats(1))
    expected = video(tmp_path / "videos" / where)
    video(tmp_path / "videos/other/unrelated.mp4")
    assert Library(tmp_path / "runs", tmp_path / "videos").video(run) == expected.resolve()


def test_a_renamed_run_is_matched_by_the_name_in_its_report_if_only_one_video_has_it(tmp_path):
    write_run(tmp_path / "runs/full", synth.squats(1), title="snatch set 2 @ 60kg.mp4")
    expected = video(tmp_path / "videos/day 1/snatch set 2 @ 60kg.mp4")
    lib = Library(tmp_path / "runs", tmp_path / "videos")
    assert lib.video("full") == expected.resolve()
    assert lib.overview()["clips"][0]["exercise"] == "snatch"  # the folder's name says nothing, the video's does
    video(tmp_path / "videos/day 2/snatch set 2 @ 60kg.mp4")
    assert Library(tmp_path / "runs", tmp_path / "videos").video("full") is None  # which of the two cannot be told


def test_analyze_records_where_the_video_is(squat_clip, tmp_path):
    out = tmp_path / "out"
    assert cli.main(["analyze", str(squat_clip[0]), "--out", str(out), "--no-pose", "--classical", "--no-video", "--no-keyframes"]) == 0
    assert json.loads((out / SOURCE).read_text(encoding="utf-8")) == {"video": str(squat_clip[0].resolve())}
    assert Library(tmp_path).video("out") == squat_clip[0].resolve()


# ----------------------------------------------------------------------------- point cloud


def test_point_cloud_is_taken_from_the_viewer_recording(tmp_path, serving):
    rr = pytest.importorskip("rerun")
    out = tmp_path / "clip"
    write_run(out, synth.squats(1))
    assert not Library(tmp_path).clip("clip")["cloud"]
    rec = rr.RecordingStream("test")
    rec.save(str(out / "scene.rrd"))
    rec.log("world/background", rr.Points3D([[0, 1, 5], [0, 1, 50]], colors=[[1, 2, 3], [4, 5, 6]]), static=True)  # the second is too far off
    for frame, points in ((0, np.empty((0, 3))), (2, [[0, 1, 4], [0, -0.5, 4]]), (4, [[0.5, 1, 4]])):
        rec.set_time("frame", sequence=frame)
        rec.log("world/lifter", rr.Points3D(points, colors=[[200, 100, 50]] * len(points)))
    rec.disconnect()
    assert Library(tmp_path).clip("clip")["cloud"]
    status, _, body = serving(tmp_path)(at("/media/cloud", "clip"))
    assert status == 200 and (out / "cloud.bin").is_file()
    _, a = tracks.unpack(body)
    assert a["frames"].tolist() == [0, 2, 4] and a["first"].tolist() == [0, 0, 2, 3]
    assert a["room"].shape == (1, 3) and a["room"][0, 2] < 0  # behind the lifter, seen from the camera
    low, high = sorted(a["lifter"][:2, 1])
    assert abs(low) < 60 and high - low == 1500  # millimetres above the floor
    assert hex(a["lifter_rgb"][0]) == "0xff3264c8"  # alpha, blue, green, red


# --------------------------------------------------------------------------- the job queue

STAND_IN = """
    import json, os, subprocess, sys, time
    from pathlib import Path
    mode, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    print("clip.mp4: 90x120, 60.0 fps, 40 frames -> out", flush=True)
    for name in ("pose", "bar "):
        for i in (1, 11, 40):
            sys.stderr.write(f"\\r{name}: {i}/40 frames (80.0 fps)   ")
            sys.stderr.flush()
        sys.stderr.write("\\n")
    if mode == "hang":
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        (out / "pids").write_text(f"{os.getpid()} {child.pid}")
        sys.stderr.write("\\rpose: 7/40 frames (3.5 fps)   \\rpose: 8/40")  # a line is over when the next one begins
        sys.stderr.flush()
        time.sleep(60)
    if mode == "fail":
        print("Traceback (most recent call last):\\n  ...", file=sys.stderr)
        sys.exit("error: cannot open video: clip.mp4")
    if mode == "crash" or (mode == "crash once" and not (out / "tried").exists()):
        (out / "tried").write_text("")
        os._exit(139)  # what a segmentation fault looks like from outside
    if mode == "nothing":
        sys.exit(0)
    print("3D body pass skipped: the 3D body environment is not installed", flush=True)
    print("lift: snatch (file name)", flush=True)
    (out / "analysis.json").write_text(json.dumps({"lift": "snatch", "fps": 60.0, "m_per_px": 0.004, "reps": [], "notes": []}))
"""


@pytest.fixture
def stand_in(tmp_path):
    """A queue whose analyses are a small script: `modes` says how each clip's goes, by its name."""
    script = tmp_path / "stand_in.py"
    script.write_text(textwrap.dedent(STAND_IN).replace("\\\\", "\\"), encoding="utf-8")
    modes: dict[str, str] = {}
    q = Queue(lambda video, out, options: [sys.executable, str(script), modes.get(video.stem, "work"), str(out)])
    yield q, modes
    q.close()


def until(true, seconds: float = 20.0):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "it did not happen in time"
        time.sleep(0.01)


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        running = ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == 0x102  # still going
        ctypes.windll.kernel32.CloseHandle(handle)
        return running
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f"/proc/{pid}/stat").exists() and Path(f"/proc/{pid}/stat").read_text().split(")")[1].split()[0] != "Z"


def add(q: Queue, tmp_path: Path, name: str, **options):
    return q.add(tmp_path / f"{name}.mp4", tmp_path / "runs" / name, name, Options(**options))


def test_a_job_runs_to_the_end_and_reports_skipped_passes(stand_in, tmp_path):
    q, _ = stand_in
    job = add(q, tmp_path, "good", body3d=True)
    until(lambda: job.state not in ("waiting", "running"))
    v = job.view()
    assert v["state"] == "done" and v["why"] == "" and v["stages"] == ["pose", "bar", "body3d", "report"] and v["stage"] == 3
    assert v["skipped"] == ["3D body pass skipped: the 3D body environment is not installed"]
    assert v["run"] == "good" and v["started"] <= v["ended"] and v["log"] == []


def test_a_failed_job_shows_its_last_lines(stand_in, tmp_path):
    q, modes = stand_in
    modes["bad"] = "fail"
    job = add(q, tmp_path, "bad")
    until(lambda: job.state == "failed")
    v = job.view()
    assert v["why"] == "cannot open video: clip.mp4" and v["log"][-1] == "error: cannot open video: clip.mp4"
    assert not any("40 frames (" in line for line in v["log"])  # progress is not worth showing


def test_a_job_that_wrote_nothing_is_not_done(stand_in, tmp_path):
    q, modes = stand_in
    modes["empty"] = "nothing"
    job = add(q, tmp_path, "empty")
    until(lambda: job.state == "failed")
    assert "without writing any results" in job.why


def test_a_crash_is_tried_once_more_and_does_not_stop_the_queue(stand_in, tmp_path):
    q, modes = stand_in
    modes |= {"a": "crash", "b": "crash once"}
    a, b, c = (add(q, tmp_path, n) for n in "abc")
    until(lambda: not q.active())
    assert (a.state, b.state, c.state) == ("failed", "done", "done")
    assert a.why == "it crashed (segmentation fault)" and "trying once more" in " ".join(a.log)


def test_one_at_a_time_in_order_and_cancel_ends_everything_it_started(stand_in, tmp_path):
    q, modes = stand_in
    modes["long"] = "hang"
    first, second, third = (add(q, tmp_path, n) for n in ("long", "next", "last"))
    until(lambda: (first.done, first.total) == (7, 40))
    v = first.view()
    assert v["stages"][v["stage"]] == "pose" and v["rate"] == 3.5
    assert (first.state, second.state, third.state) == ("running", "waiting", "waiting")
    q.cancel(second)  # one that has not begun never does
    pids = [int(p) for p in (first.out / "pids").read_text().split()]
    assert all(map(alive, pids))
    q.cancel(first)
    until(lambda: not any(map(alive, pids)))
    until(lambda: third.state == "done")
    assert (first.state, second.state) == ("cancelled", "cancelled") and not second.out.exists()


def test_the_same_clip_is_not_queued_twice_but_can_be_tried_again(stand_in, tmp_path):
    q, modes = stand_in
    modes["x"] = "hang"
    job = add(q, tmp_path, "x")
    with pytest.raises(BadRequest):
        add(q, tmp_path, "x")
    q.cancel(job)
    modes["x"] = "work"
    again = add(q, tmp_path, "x")
    until(lambda: again.state == "done")
    assert [j.id for j in q.jobs()] == [again.id]
    q.dismiss(again)
    assert q.jobs() == [] and (again.out / "analysis.json").exists()


def test_closing_the_queue_leaves_nothing_running(stand_in, tmp_path):
    q, modes = stand_in
    modes["x"] = "hang"
    job = add(q, tmp_path, "x")
    until(lambda: job.done == 7)
    pids = [int(p) for p in (job.out / "pids").read_text().split()]
    q.close()
    until(lambda: not any(map(alive, pids)))
    with pytest.raises(BadRequest):
        add(q, tmp_path, "y")


def test_a_child_born_while_the_analysis_is_being_ended_goes_too(tmp_path):
    """Each link of a chain starts the next, so one is always about to be born. A survivor would hold the output open and with it the queue."""
    link = ("import subprocess, sys, time; n = int(sys.argv[1]); "
            "n and subprocess.Popen([sys.executable, '-S', '-c', sys.argv[2], str(n - 1), sys.argv[2]]); time.sleep(20)")
    for wait in (0.0, 0.2, 0.3):
        tree = Tree([sys.executable, "-S", "-c", link, "12", link], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        time.sleep(wait)
        tree.end()
        assert tree.process.stdout is not None
        reader = threading.Thread(target=tree.process.stdout.read, daemon=True)
        reader.start()
        reader.join(10)
        assert not reader.is_alive()
        tree.end()  # over already: nothing happens
        tree.close()


def test_a_command_that_cannot_start_fails_the_job_only(tmp_path):
    q = Queue(lambda *_: [str(tmp_path / "no such program")])
    job = add(q, tmp_path, "x")
    until(lambda: job.state == "failed")
    assert "could not be started" in job.why
    q.close()


def test_the_command_is_an_argument_list(tmp_path):
    odd = tmp_path / 'a & del "x" $(y); --retrack.mp4'
    cmd = analyze_command(odd, tmp_path / "out", Options("snatch", 175.5, True, True))
    assert cmd == [sys.executable, "-m", "oly_coach.cli", "analyze", str(odd), "--out", str(tmp_path / "out"), "--no-video", "--lift", "snatch",
                   "--height-cm", "175.5", "--body3d", "--fill-gaps"]
    assert not {"--review", "--cloud"} & set(cmd)  # nothing from the page can send frames anywhere


@pytest.mark.parametrize("given", [{"lift": "deadlift"}, {"lift": "--review"}, {"height_cm": "170"}, {"height_cm": 17}, {"height_cm": 1e9}, {"height_cm": True},
                                   {"height_cm": float("nan")}, [], "x"])
def test_options_that_make_no_sense_are_refused(given):
    with pytest.raises(BadRequest):
        Options.read(given)


def test_options_default_to_what_analyze_does():
    assert Options.read(None) == Options.read({}) == Options.read({"lift": "", "height_cm": None, "body3d": "yes"}) == Options()
    assert Options.read({"lift": "push_press", "height_cm": 170, "body3d": True, "fill_gaps": True}) == Options("push_press", 170.0, True, True)


# -------------------------------------------------------------------- starting from the page


@pytest.mark.parametrize("given, expected", [
    ("snatch set 3 @ 60kg.mp4", "snatch set 3 @ 60kg.mp4"), ("clean + jerk.MOV", "clean + jerk.mov"), ("été.webm", "été.webm"),
    ("../../evil.mp4", "evil.mp4"), ("..\\..\\evil.mp4", "evil.mp4"), ("C:\\Windows\\x.avi", "x.avi"), ("/etc/x.mkv", "x.mkv"),
    ("a:b*c?.mp4", "abc.mp4"), ("a\0b\n.mp4", "ab.mp4"), ("CON.mp4", "_CON.mp4"), ("nul.x.mp4", "_nul.x.mp4"), ("com1.mov", "_com1.mov"),
    ("--retrack.mp4", "retrack.mp4"), (".mp4", "clip.mp4"), ("....mp4", "clip.mp4"), ("a . .mp4", "a.mp4"), ("x" * 300 + ".mp4", "x" * 120 + ".mp4")])
def test_upload_names_are_made_safe_but_stay_readable(given, expected):
    assert intake.safe_name(given) == expected


@pytest.mark.parametrize("given", ["", "notes.txt", "clip.mp4.exe", "clip", "clip.mp4/", "x.ogv", "x.html"])
def test_only_videos_the_pipeline_reads_are_taken(given):
    with pytest.raises(intake.Refused) as e:
        intake.safe_name(given)
    assert e.value.status == 415


def test_upload_then_analyse_then_open(tmp_path, serving, stand_in):
    q, modes = stand_in
    root = tmp_path / "root"
    root.mkdir()
    page = serving(root, queue=q)
    data = bytes(range(256)) * 4000  # more than one chunk
    status, clip = page.post("/api/upload?" + urlencode({"name": "C:\\fake\\snatch set 1 @ 60kg.mp4"}), body=data)
    assert status == 200 and clip == {"where": "uploads", "path": "snatch set 1 @ 60kg.mp4"}
    assert (root / "uploads" / clip["path"]).read_bytes() == data
    (waiting,) = page.json("/api/overview")[1]["missing"]
    assert waiting["video"] == clip and waiting["kind"] == "new" and waiting["load"] == "60 kg" and waiting["folder"] == "."

    modes["snatch set 1 @ 60kg"] = "hang"
    status, job = page.post("/api/jobs", {"clip": clip, "options": {"lift": "snatch", "height_cm": 170}})
    assert status == 200 and job["run"] == "snatch set 1 @ 60kg" and job["options"]["height_cm"] == 170
    assert str(root) not in json.dumps(job)
    until(lambda: page.json("/api/jobs")[1]["jobs"][0]["done"] == 7)  # a page loaded now sees it too
    assert page.json("/api/overview")[1]["missing"] == []
    assert page.post("/api/jobs", {"clip": clip})[0] == 400  # already running
    assert page.post(f"/api/jobs/cancel?job={job['id']}")[1]["jobs"][0]["state"] == "cancelled"

    modes.clear()
    _, job = page.post("/api/jobs", {"clip": clip})
    until(lambda: page.json("/api/jobs")[1]["jobs"][0]["state"] == "done")
    (done,) = page.json("/api/overview")[1]["clips"]
    assert done["id"] == job["run"] and done["exercise"] == "snatch" and page.json("/api/overview")[1]["missing"] == []
    status, d = page.post("/api/jobs", {"clip": clip})
    assert status == 400 and "already" in d["error"]
    assert page.post(f"/api/jobs/dismiss?job={job['id']}")[1]["jobs"] == []


def test_a_second_upload_of_a_name_gets_its_own_run(tmp_path):
    lib = Library(tmp_path)
    names = [intake.receive(lib, given, 1, io.BytesIO(b"v"))["path"] for given in ("a.mp4", "A.mov", "uploads.mp4", "a.mp4")]
    assert names == ["a.mp4", "A (2).mov", "uploads (2).mp4", "a (3).mp4"]
    (tmp_path / "old run").mkdir()
    assert intake.receive(lib, "Old run.mp4", 1, io.BytesIO(b"v"))["path"] == "Old run (2).mp4"


def test_uploads_that_are_too_large_or_cut_short_leave_nothing(tmp_path, serving):
    lib = Library(tmp_path)
    for length, body, status in ((101, b"x" * 101, 413), (None, b"x", 411), (0, b"", 400), (50, b"x" * 20, 400)):
        with pytest.raises(intake.Refused) as e:
            intake.receive(lib, "a.mp4", length, io.BytesIO(body), most=100)
        assert e.value.status == status
    assert not list(tmp_path.rglob("*.*"))
    page = serving(tmp_path)
    assert page.post("/api/upload?name=a.txt", body=b"x")[0] == 415
    assert page.post("/api/upload?name=a.mp4", body=b"")[0] in (400, 411)


def test_an_upload_is_written_as_it_arrives(tmp_path):
    largest = 0

    class Body(io.RawIOBase):
        def read(self, n=-1):
            nonlocal largest
            largest = max(largest, n)
            return b"\0" * n

    size = 5 * intake.CHUNK + 3
    intake.receive(Library(tmp_path), "a.mp4", size, Body())
    assert (tmp_path / "uploads/a.mp4").stat().st_size == size and largest <= intake.CHUNK


def test_videos_without_a_run_can_be_analysed_where_batch_would_put_them(tmp_path, serving, stand_in):
    q, _ = stand_in
    root, videos = tmp_path / "root", tmp_path / "videos"
    write_run(root / "cycle/day 1/snatch set 1", synth.squats(1))  # the runs sit one folder deeper than the videos
    video(videos / "day 1/snatch set 1.mp4")
    video(videos / "day 1/snatch set 2 @ 62.5kg.mp4")
    video(videos / "day 1/notes.m4v")  # not something batch reads
    page = serving(root, videos, q)
    (new,) = page.json("/api/overview")[1]["missing"]
    assert (new["folder"], new["name"], new["kind"]) == ("cycle/day 1", "snatch set 2 @ 62.5kg", "new")
    assert new["video"] == {"where": "videos", "path": "day 1/snatch set 2 @ 62.5kg.mp4"}
    status, job = page.post("/api/jobs", {"clip": new["video"], "options": {}})
    assert status == 200 and job["run"] == "cycle/day 1/snatch set 2 @ 62.5kg"
    until(lambda: (root / "cycle/day 1/snatch set 2 @ 62.5kg/analysis.json").exists())


@pytest.mark.parametrize("clip", [
    None, {}, [], {"where": "videos"}, {"where": "runs", "path": "a.mp4"}, {"where": [], "path": "a.mp4"}, {"where": "videos", "path": ["a.mp4"]},
    {"where": "videos", "path": "../secret.mp4"}, {"where": "uploads", "path": "../../secret.mp4"}, {"where": "videos", "path": "C:/secret.mp4"},
    {"where": "videos", "path": "//host/share/a.mp4"}, {"where": "videos", "path": "nope.mp4"}, {"where": "uploads", "path": "x.mp4"},
    {"where": "videos", "path": "block 1/day 2"}, {"where": "videos", "path": "a.txt"}, {"where": "videos", "path": "\\\\host\\a.mp4"}])
def test_only_known_videos_can_be_analysed(get, runs, clip):
    video(runs[1].parent / "secret.mp4")
    status, _ = get.post("/api/jobs", {"clip": clip, "options": {}})
    assert status == 404 and get.json("/api/jobs")[1]["jobs"] == []


def test_a_server_on_a_single_run_takes_no_clips(tmp_path, serving):
    write_run(tmp_path / "clip", synth.squats(1))
    page = serving(tmp_path / "clip")
    assert "single run" in page.json("/api/jobs")[1]["closed"]
    assert page.post("/api/upload?name=a.mp4", body=b"x")[0] == 404 and not (tmp_path / "clip/uploads").exists()


def test_bodies_that_are_not_json_are_refused(get):
    assert get.post("/api/jobs", body=b"{")[0] == get.post("/api/jobs", body=b"[1]")[0] == 400
    assert get.post("/api/jobs", body=b" " * 100_000)[0] == 400
    assert get.post("/api/jobs/cancel?job=x")[0] == get.post("/api/jobs/dismiss?job=99")[0] == 404


def test_a_real_analysis_from_the_page(squat_clip, tmp_path, serving):
    page = serving(tmp_path)
    _, clip = page.post("/api/upload?name=back%20squat.mp4", body=Path(squat_clip[0]).read_bytes())
    # everything as the page asks for it, but without the pose model, which tests do not have
    q = Queue(lambda *a: [*analyze_command(*a), "--no-pose", "--classical", "--no-keyframes"])
    page = serving(tmp_path, queue=q)
    status, _ = page.post("/api/jobs", {"clip": clip, "options": {}})
    assert status == 200
    until(lambda: not q.active(), 120)
    (job,) = q.jobs()
    assert job.state == "done", list(job.log)
    status, d = page.json(at("/api/clip", "back squat"))
    assert status == 200 and d["video"] and len(d["reps"]) == 1 and d["scale"]["from"] == "plate"


# ------------------------------------------------------------------ what is said about a clip


@pytest.mark.parametrize("given, kept", [
    ({}, {}), ({"exercise": "  pause \n snatch "}, {"exercise": "pause snatch"}), ({"exercise": " "}, {}), ({"exercise": None}, {}),
    ({"load": {"value": 62.5, "unit": "kg"}}, {"load": {"value": 62.5, "unit": "kg"}}), ({"load": None, "set": None, "session": None}, {"load": None, "set": None, "session": None}),
    ({"date": "2025-10-17", "set": 3, "lift": "push_press"}, {"date": "2025-10-17", "set": 3, "lift": "push_press"}),
    ({"tags": ["#Comp prep", "comp  prep", " belt,", ""]}, {"tags": ["Comp prep", "belt"]}), ({"tags": []}, {}), ({"notes": " a\r\nb\0 "}, {"notes": "a\nb"})])
def test_details_are_tidied(given, kept):
    assert details.checked(given) == kept


@pytest.mark.parametrize("given", [
    [], {"colour": "red"}, {"exercise": 3}, {"exercise": "x" * 81}, {"lift": "deadlift"}, {"load": 60}, {"load": {"value": "60", "unit": "kg"}}, {"load": {"value": 0, "unit": "kg"}},
    {"load": {"value": float("nan"), "unit": "kg"}}, {"load": {"value": True, "unit": "kg"}}, {"load": {"value": 60, "unit": "stone"}}, {"set": 0}, {"set": 2.5}, {"set": True}, {"set": 100},
    {"date": "17/10/2025"}, {"date": "2025-02-30"}, {"date": "20251017"}, {"date": 5}, {"session": ["a"]}, {"session": "x" * 81}, {"notes": "x" * 4001}, {"notes": {}},
    {"tags": "belt"}, {"tags": [1]}, {"tags": ["x" * 41]}, {"tags": [str(i) for i in range(21)]}])
def test_details_that_make_no_sense_are_refused(given):
    with pytest.raises(details.Unusable):
        details.checked(given)


def test_changes_to_details():
    was = {"load": {"value": 60, "unit": "kg"}, "tags": ["belt", "comp"], "session": "Monday"}
    assert details.changed(was, {"set": {"load": None, "session": ""}}) == {"load": None, "tags": ["belt", "comp"]}
    assert details.changed(was, {"forget": ["load", "session", "set"]}) == {"tags": ["belt", "comp"]}
    assert details.changed(was, {"add_tags": ["Belt", "straps"], "remove_tags": ["COMP"]})["tags"] == ["belt", "straps"]
    assert "tags" not in details.changed(was, {"remove_tags": ["comp", "belt"]})
    assert details.changed(was, {"replace": {"set": 2}}) == {"set": 2} and was["session"] == "Monday"
    assert details.changed(was, {"rename_tag": {"from": "BELT", "to": "#Lifting belt"}})["tags"] == ["Lifting belt", "comp"]
    assert details.changed(was, {"rename_tag": {"from": "belt", "to": "Comp"}})["tags"] == ["Comp"]  # it had both: one is left
    assert details.changed(was, {"rename_tag": {"from": "straps", "to": "wraps"}}) == was
    assert details.changed({}, {"rename_tag": {"from": "a", "to": "b"}}) == {}
    for bad in (None, {}, {"delete": 1}, {"set": 5}, {"forget": ["reps"]}, {"forget": "load"}, {"add_tags": "x"}, {"replace": None}, {"rename_tag": "belt"},
                {"rename_tag": {"from": "belt"}}, {"rename_tag": {"from": "belt", "to": " "}}, {"rename_tag": {"from": 1, "to": "x"}},
                {"rename_tag": {"from": "belt", "to": "x" * 41}}, {"rename_tag": {"from": "belt", "to": "x", "also": "y"}}):
        with pytest.raises(details.Unusable):
            details.changed(was, bad)


@pytest.fixture
def one_off(tmp_path, serving):
    """A run of a clip named by a phone, in no folder, with its video: (its page's client, run folder)."""
    write_run(tmp_path / "root/PXL_20240102_030405678.TS", synth.snatch()[0], lift="snatch")
    video(tmp_path / "videos/PXL_20240102_030405678.TS.mp4")
    return serving(tmp_path / "root", tmp_path / "videos"), tmp_path / "root/PXL_20240102_030405678.TS"


def test_a_clip_with_nothing_said_about_it_has_a_date_and_its_lift(one_off):
    get, run = one_off
    (c,) = get.json("/api/overview")[1]["clips"]
    when = datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC).astimezone()  # this phone names its files in UTC
    assert (c["date"], c["time"], c["date_from"]) == (when.date().isoformat(), when.strftime("%H:%M"), "recorded")
    assert (c["exercise"], c["lift"], c["load"], c["set"], c["session"], c["tags"], c["said"]) == ("", "snatch", "", None, "", [], {})
    assert not (run / "meta.json").exists()


def test_details_are_saved_shown_and_undone(one_off):
    get, run = one_off
    id_ = run.name
    before = (run / "analysis.json").read_bytes()
    change = {"exercise": "pause snatch", "load": {"value": 60, "unit": "kg"}, "set": 2, "date": "2025-10-20", "session": "Week 1", "notes": "felt slow", "tags": ["belt"]}
    status, d = get.post("/api/about", {"clips": [{"id": id_, "change": {"set": change}}]})
    assert status == 200 and d["clips"][0]["before"] == {}
    assert json.loads((run / "meta.json").read_text(encoding="utf-8")) == change
    for c in (d["clips"][0], get.json("/api/overview")[1]["clips"][0], get.json(at("/api/clip", id_))[1]):
        assert (c["exercise"], c["load"], c["load_kg"], c["set"], c["session"], c["tags"], c["notes_typed"]) == ("pause snatch", "60 kg", 60, 2, "Week 1", ["belt"], "felt slow")
        assert (c["date"], c["date_from"], c["time"]) == ("2025-10-20", "given", "") and c["names"]["date_from"] == "recorded"
    assert (run / "analysis.json").read_bytes() == before  # what was measured is not touched
    status, d = get.post("/api/about", {"clips": [{"id": id_, "change": {"replace": d["clips"][0]["before"]}}]})
    assert status == 200 and d["clips"][0]["before"] == change and d["clips"][0]["load"] == "" and not (run / "meta.json").exists()


def test_details_come_before_names_and_can_say_none(get, runs):
    try:
        _, d = get.post("/api/about", {"clips": [{"id": SQUAT, "change": {"set": {"load": None, "session": None, "exercise": "paused back squat"}}}]})
        c = d["clips"][0]
        assert (c["exercise"], c["load"], c["load_kg"], c["set"], c["no_session"]) == ("paused back squat", "", None, 1, True)
        assert c["names"]["load"] == "100 kg" and c["names"]["exercise"] == "back squat"
        _, d = get.post("/api/about", {"clips": [{"id": SQUAT, "change": {"forget": ["load"]}}]})
        assert d["clips"][0]["load"] == "100 kg"
    finally:
        (runs[0] / SQUAT / "meta.json").unlink(missing_ok=True)


def test_a_corrected_lift_leaves_the_numbers_and_says_what_they_were_made_for(one_off):
    get, run = one_off
    for change, lift in (({"lift": "clean"}, "clean"), ({"exercise": "hang clean"}, "clean"), ({"exercise": "power snatch"}, "snatch"), ({"exercise": "technique"}, "snatch")):
        c = get.post("/api/about", {"clips": [{"id": run.name, "change": {"replace": change}}]})[1]["clips"][0]
        assert (c["lift"], c["analysed_as"]) == (lift, "snatch")


def test_tags_go_on_many_clips_at_once_or_on_none(get, runs):
    try:
        status, d = get.post("/api/about", {"clips": [{"id": i, "change": {"add_tags": ["comp"]}} for i in (SQUAT, SNATCH)]})
        assert status == 200 and [c["tags"] for c in d["clips"]] == [["comp"], ["comp"]]
        for clips in ([{"id": SQUAT, "change": {"add_tags": ["x"]}}, {"id": SNATCH, "change": {"set": {"set": 0}}}],
                      [{"id": SQUAT, "change": {"add_tags": ["x"]}}, {"id": "../x", "change": {"add_tags": ["x"]}}],
                      [{"id": SQUAT, "change": {"add_tags": ["x"]}}, {"id": SQUAT, "change": {"add_tags": ["y"]}}], [], None, ["x"], [{"id": SQUAT}],
                      [{"id": SQUAT, "change": {"add_tags": ["x"]}}] * 501):
            assert get.post("/api/about", {"clips": clips})[0] in (400, 404)
        assert [c["tags"] for c in get.json("/api/overview")[1]["clips"]] == [["comp"], ["comp"]]
        assert get.post("/api/about", {"clips": [{"id": SQUAT, "change": {"set": {"notes": "x" * 70_000}}}]})[0] == 400
    finally:
        for i in (SQUAT, SNATCH):
            (runs[0] / i / "meta.json").unlink(missing_ok=True)


def test_load_and_date_go_on_many_clips_at_once_and_come_off_as_one_step(get, runs):
    try:
        change = {"set": {"load": {"value": 72.5, "unit": "kg"}, "date": "2025-03-04"}}
        status, d = get.post("/api/about", {"clips": [{"id": i, "change": change} for i in (SQUAT, SNATCH)], "note": "2 clips: load 72.5 kg"})
        assert status == 200 and d["undo"] >= 1 and [(c["load"], c["date"], c["date_from"]) for c in d["clips"]] == [("72.5 kg", "2025-03-04", "given")] * 2
        assert [c["set"] for c in d["clips"]] == [1, None]  # what was not named stays
        bad = [{"id": SQUAT, "change": change}, {"id": SNATCH, "change": {"set": {"date": "4 March"}}}]
        left = d["undo"]
        assert get.post("/api/about", {"clips": bad})[0] == 400 and get.post("/api/about", {"clips": [{"id": SQUAT, "change": change}]})[1]["undo"] == left  # nothing changed
        status, d = get.post("/api/undo")
        assert (status, d["note"], d["undo"]) == (200, "2 clips: load 72.5 kg", left - 1) and {c["id"] for c in d["clips"]} == {SQUAT, SNATCH}
        assert [(c["load"], c["said"]) for c in get.json("/api/overview")[1]["clips"]] == [("100 kg", {}), ("", {})]
        assert not (runs[0] / SQUAT / "meta.json").exists() and not (runs[0] / SNATCH / "meta.json").exists()
    finally:
        for i in (SQUAT, SNATCH):
            (runs[0] / i / "meta.json").unlink(missing_ok=True)


def test_a_tag_is_renamed_on_every_clip_that_has_it(tmp_path, serving):
    root = tmp_path / "root"
    for name in ("first", "second", "third"):
        write_run(root / "day 1" / name, synth.snatch()[0], lift="snatch")
    waiting = root / "day 1/fourth"  # said before its analysis, which has not been made
    for run, tags in ((root / "day 1/first", ["Belt", "heavy"]), (root / "day 1/second", ["straps", "belt"]), (root / "day 1/third", ["heavy"]), (waiting, ["belt"])):
        details.write(run, {"tags": tags, "notes": "kept"})
    get = serving(root)
    tags = lambda: [c["tags"] for c in get.json("/api/overview")[1]["clips"]]  # noqa: E731
    kept = lambda: details.said(waiting)["tags"]  # noqa: E731

    status, d = get.post("/api/tags/rename", {"from": "belt", "to": "Lifting belt", "note": "Tag renamed"})
    assert (status, d["changed"], d["undo"]) == (200, 3, 1) and [c["id"] for c in d["clips"]] == ["day 1/first", "day 1/second"]
    assert d["clips"][0]["before"] == {"notes": "kept", "tags": ["Belt", "heavy"]}
    assert tags() == [["Lifting belt", "heavy"], ["straps", "Lifting belt"], ["heavy"]] and kept() == ["Lifting belt"]

    status, d = get.post("/api/tags/rename", {"from": "lifting BELT", "to": "heavy"})  # a name that is in use takes them in
    assert (status, d["changed"]) == (200, 3) and tags() == [["heavy"], ["straps", "heavy"], ["heavy"]] and kept() == ["heavy"]
    assert get.post("/api/tags/rename", {"from": "nobody has it", "to": "x"})[1] == {"clips": [], "changed": 0, "undo": 2}
    for bad in (None, [], {}, {"from": "heavy"}, {"from": "heavy", "to": ""}, {"from": "heavy", "to": 5}, {"from": "heavy", "to": "x" * 41}):
        assert get.post("/api/tags/rename", bad)[0] == 400, bad
    assert tags() == [["heavy"], ["straps", "heavy"], ["heavy"]]

    status, d = get.post("/api/undo")  # the merge, of which the third clip was no part
    assert (status, d["note"], d["undo"]) == (200, "", 1) and tags() == [["Lifting belt", "heavy"], ["straps", "Lifting belt"], ["heavy"]] and kept() == ["Lifting belt"]
    assert get.post("/api/undo")[1]["note"] == "Tag renamed" and tags() == [["Belt", "heavy"], ["straps", "belt"], ["heavy"]] and kept() == ["belt"]
    assert details.said(root / "day 1/first")["notes"] == "kept"
    assert get.post("/api/undo")[0] == 400


def test_the_last_changes_are_undone_newest_first(one_off):
    get, run = one_off
    for n in range(1, details.MOST_STEPS + 3):
        status, d = get.post("/api/about", {"clips": [{"id": run.name, "change": {"set": {"set": n}}}], "note": f"  Set\n{n} " + "x" * 300})
        assert (status, d["undo"]) == (200, min(n, details.MOST_STEPS))
    assert get.post("/api/about", {"clips": [{"id": run.name, "change": {"set": {"set": n}}}]})[1]["undo"] == details.MOST_STEPS  # the same again is no step
    for n in range(details.MOST_STEPS + 2, 2, -1):
        status, d = get.post("/api/undo")
        assert status == 200 and d["note"].startswith(f"Set {n} xxx") and len(d["note"]) == 200
        assert (d["undo"], d["clips"][0]["set"], details.said(run)["set"]) == (n - 3, n - 1, n - 1)
    status, d = get.post("/api/undo")
    assert status == 400 and "nothing left" in d["error"] and details.said(run) == {"set": 2}  # the first two were too long ago
    shutil.rmtree(run)  # a step whose clip has gone since is taken back for the others
    write_run(run.with_name("other"), synth.snatch()[0], lift="snatch")
    lib = Library(run.parent)
    lib.change([{"id": "other", "change": {"set": {"set": 5}}}])
    lib._steps[-1][1].append((run, {"set": 1}))
    assert [c["id"] for c in lib.undo()[1]] == ["other"] and not run.exists() and lib.steps() == 0


def test_what_a_name_says(get):
    assert get.json("/api/named?name=" + quote("pause snatch set 2 @ 62.5kg.mp4"))[1] == {"exercise": "pause snatch", "load": "62.5 kg", "set": 2, "names": {"load": "62.5 kg", "set": 2}}
    assert get.json("/api/named?name=PXL_20240102_030405678.mp4")[1]["exercise"] == ""


def test_a_file_edited_by_hand_is_read_with_care(tmp_path):
    (tmp_path / "meta.json").write_text('{"load": "sixty", "set": 2, "colour": "red"}', encoding="utf-8")
    assert details.said(tmp_path) == {"set": 2}
    details.change_all([(tmp_path, {"set": {"set": 3}})])
    assert json.loads((tmp_path / "meta.json").read_text(encoding="utf-8")) == {"set": 3, "colour": "red"}
    (tmp_path / "meta.json").write_text("[", encoding="utf-8")
    assert details.said(tmp_path) == {}


def test_a_write_that_fails_leaves_the_old_details(tmp_path, monkeypatch):
    details.write(tmp_path, {"set": 1})

    def refuse(self, target):
        raise PermissionError

    monkeypatch.setattr(Path, "replace", refuse)
    monkeypatch.setattr(details.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        details.write(tmp_path, {"set": 2})
    assert details.said(tmp_path) == {"set": 1} and [p.name for p in tmp_path.iterdir()] == ["meta.json"]


def test_when_a_video_was_recorded(tmp_path, squat_clip):
    def mp4(name: str, seconds: int, version: int = 0) -> Path:
        body = bytes([version, 0, 0, 0]) + (seconds + details._SINCE_1904 if seconds else 0).to_bytes(8 if version else 4, "big") + bytes(80)
        box = (len(body) + 8).to_bytes(4, "big") + b"mvhd" + body
        path = tmp_path / name
        path.write_bytes(b"\0\0\0\x10ftypisom\0\0\0\0" + b"\0\0\0\x01mdat" + (24).to_bytes(8, "big") + bytes(8) + (len(box) + 8).to_bytes(4, "big") + b"moov" + box)
        os.utime(path, (1.6e9, 1.6e9))
        return path

    assert details.recorded(mp4("a.mp4", 1_750_000_000)) == details.recorded(mp4("b.mov", 1_750_000_000, 1)) == (1_750_000_000, "recorded")
    assert details.recorded(mp4("c.mp4", 0)) == (1.6e9, "file")  # cut or converted since, with no time in it
    assert details.recorded(mp4("d.mp4", 5)) == (1.6e9, "file")  # a clock that was never set
    assert details.recorded(mp4("PXL_20240102_030405678.mp4", 0)) == (datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC).timestamp(), "recorded")
    assert details.recorded(mp4("VID_20240102_190405.mp4", 0)) == (datetime(2024, 1, 2, 19, 4, 5).timestamp(), "recorded")
    for name in ("junk.mp4", "short.mov", "x.webm"):
        (tmp_path / name).write_bytes(b"\0\0\0\x02moov" if name == "junk.mp4" else b"abc")
        assert details.recorded(tmp_path / name)[1] == "file"
    assert details.recorded(squat_clip[0])[1] == "file"


def test_recording_times_are_read_once(tmp_path, monkeypatch):
    write_run(tmp_path / "root/clip", synth.squats(1))
    path = video(tmp_path / "videos/clip.mp4")
    first = Library(tmp_path / "root", tmp_path / "videos").overview()["clips"][0]["when"]
    asked = []
    monkeypatch.setattr(details, "recorded", lambda v: asked.append(v) or (0.0, "file"))
    assert Library(tmp_path / "root", tmp_path / "videos").overview()["clips"][0]["when"] == first and asked == []
    path.write_bytes(b"another video")
    Library(tmp_path / "root", tmp_path / "videos").overview()
    assert asked == [path.resolve()]
    (tmp_path / "root/web_times.json").write_text("[1]", encoding="utf-8")
    assert Library(tmp_path / "root", tmp_path / "videos").overview()["clips"][0]["when"] == 0.0


def test_details_given_before_the_analysis(tmp_path, serving, stand_in):
    q, modes = stand_in
    root = tmp_path / "root"
    root.mkdir()
    page = serving(root, queue=q)
    _, clip = page.post("/api/upload?name=IMG_1.mp4&modified=1700000000000", body=b"video")
    assert (root / "uploads/IMG_1.mp4").stat().st_mtime == 1_700_000_000
    assert page.post("/api/jobs", {"clip": clip, "about": {"load": 5}})[0] == 400 and not (root / "IMG_1").exists()
    modes["IMG_1"] = "hang"
    status, job = page.post("/api/jobs", {"clip": clip, "about": {"exercise": "hang snatch", "tags": ["belt"]}})
    assert status == 200 and job["options"]["lift"] == "snatch"  # what was typed says which lift it is, as a file name would
    assert details.said(root / "IMG_1") == {"exercise": "hang snatch", "tags": ["belt"]}
    page.post(f"/api/jobs/cancel?job={job['id']}")
    (m,) = page.json("/api/overview")[1]["missing"]
    assert m["exercise"] == "hang snatch" and m["tags"] == ["belt"] and m["date"] == datetime.fromtimestamp(1_700_000_000).date().isoformat()


def test_a_clip_can_be_analysed_again(tmp_path, serving, stand_in):
    q, modes = stand_in
    write_run(tmp_path / "root/clip", synth.squats(1))
    page = serving(tmp_path / "root", tmp_path / "videos", q)
    again = {"clip": {"where": "run", "path": "clip"}, "options": {"lift": "front_squat"}}
    assert page.post("/api/jobs", again)[0] == 400  # its video is not to be found
    video(tmp_path / "videos/clip.mp4")
    details.write(tmp_path / "root/clip", {"tags": ["belt"]})
    status, job = page.post("/api/jobs", again)
    assert status == 200 and job["run"] == "clip"
    until(lambda: not q.active())
    c = page.json(at("/api/clip", "clip"))[1]
    assert c["analysed_as"] == "snatch" and c["tags"] == ["belt"]  # the stand-in calls everything a snatch
    modes["clip"] = "nothing"  # the earlier results are still there, but do not pass for new ones
    old = (tmp_path / "root/clip/analysis.json")
    os.utime(old, (1.6e9, 1.6e9))
    page.post("/api/jobs", again)
    until(lambda: not q.active())
    assert q.jobs()[-1].state == "failed"
    for path in ("nope", "..", "../videos", "C:/x"):
        assert page.post("/api/jobs", {"clip": {"where": "run", "path": path}})[0] == 404


def test_files_from_an_earlier_analysis_are_marked(tmp_path):
    write_run(tmp_path / "clip", synth.squats(1))
    os.utime(tmp_path / "clip/keyframes.jpg", (1.6e9, 1.6e9))
    d = Library(tmp_path).clip("clip")
    assert d["old_files"] == ["keyframes.jpg"] and d["options"] == {"lift": "back_squat", "height_cm": None, "body3d": False, "fill_gaps": False}


# -------------------------------------------------------------------------------- command


def test_serve_command_passes_its_options(monkeypatch):
    calls = []
    monkeypatch.setattr(server, "serve", lambda *a: calls.append(a) or 0)
    assert cli.main(["serve", "runs/x", "--videos", "v", "--port", "9000", "--open"]) == 0
    assert cli.main(["serve", "runs/x"]) == 0
    assert cli.main(["serve"]) == 0
    assert calls == [("runs/x", "v", 9000, True), ("runs/x", None, None, False), ("runs", None, None, False)]


def test_serve_refuses_folders_that_do_not_exist(tmp_path, capsys):
    assert server.serve(tmp_path / "none") == 1
    assert server.serve(tmp_path, tmp_path / "none") == 1
    assert "videos folder" in capsys.readouterr().err


def test_serve_reports_a_port_in_use(runs, capsys):
    s = server.make_server(runs[0])
    assert server.serve(runs[0], port=s.server_port) == 1
    assert "could not start" in capsys.readouterr().err
    s.server_close()


def test_listed_files_do_not_include_anything_private():
    assert SOURCE not in FILES and quote("tracks.npz") not in FILES
    with pytest.raises(NotFound):
        Library(".").run_dir("..")


def test_nothing_the_page_loads_has_a_name_that_content_blockers_stop():
    """A file called analyse.js was blocked by an ad blocker as if it were analytics, which left the page blank."""
    import re
    from pathlib import Path

    import oly_coach.web as web

    risky = re.compile(r"analy|track|ads?[._/-]|banner|pixel|beacon|telemetry|metric|stat[s]?[._/-]", re.IGNORECASE)
    static = Path(web.__file__).parent / "static"
    names = [p.relative_to(static).as_posix() for p in static.rglob("*") if p.is_file()]
    assert names and not [n for n in names if risky.search(n)]
    routes = re.findall(r'"(/(?:api|media)/[a-z/]+)"', (Path(web.__file__).parent / "server.py").read_text(encoding="utf-8"))
    assert routes and not [r for r in routes if risky.search(r)]
