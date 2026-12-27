"""The web UI's server and exporters, on synthetic runs. The page itself is checked by looking at it."""

import json
import re
import threading
import time
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import quote, urlencode

import numpy as np
import pytest

from oly_coach import body3d, cli, report
from oly_coach.analysis import analyse
from oly_coach.trackers.barbell import fuse
from oly_coach.types import KP
from oly_coach.web import media, server, tracks
from oly_coach.web.library import FILES, SOURCE, Library, NotFound, remember_video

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


@pytest.fixture(scope="module")
def serving():
    """Start a server on a folder of runs; all of them stop when this file's tests are done."""
    running = []

    def start(root, videos=None) -> Client:
        s = server.make_server(root, videos)
        threading.Thread(target=s.serve_forever, args=(0.02,), daemon=True).start()
        running.append(s)
        return Client(s.server_port)

    yield start
    for s in running:
        s.shutdown()
        s.server_close()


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
    assert not snatch["recognised"] and snatch["lift"] == "snatch"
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


def test_a_single_run_can_be_the_root(runs, serving):
    get = serving(runs[0] / SQUAT)
    _, d = get.json("/api/overview")
    assert [(c["id"], c["folder"]) for c in d["clips"]] == [(".", ".")]
    assert get(at("/api/tracks", "."))[0] == 200


def test_review_is_shown_with_what_it_objects_to(tmp_path):
    write_run(tmp_path / "clip", synth.squats(1))
    verdict = {"lift_seen": "front_squat", "lift_agrees": False, "reps": [], "missed_lifts": 1, "missed_where": "", "concerns": [], "summary": "s"}
    (tmp_path / "clip/review.json").write_text(json.dumps({"model": "m", "review": verdict}), encoding="utf-8")
    lib = Library(tmp_path)
    assert lib.clip("clip")["review"]["problems"] == ["lift looks like front squat", "1 lift missed"]
    (tmp_path / "clip/review.json").write_text("[]", encoding="utf-8")
    assert lib.clip("clip")["review"] is None


# -------------------------------------------------------------------------------- tracks


def test_pack_round_trip_is_aligned():
    given = {"a": np.arange(3, dtype=np.uint8), "b": np.arange(6, dtype=np.int16).reshape(3, 2), "c": np.array([1.5, np.nan], np.float32)}
    head, back = tracks.unpack(tracks.pack({"n": 3, "é": 1}, given))
    assert head["n"] == 3 and head["é"] == 1 and all(s["offset"] % 4 == 0 for s in head["arrays"])
    for name, a in given.items():
        assert back[name].dtype == a.dtype
        np.testing.assert_array_equal(back[name], a)


def test_tracks_carry_the_analysis_kinematics(get, runs):
    status, headers, body = get(at("/api/tracks", SQUAT))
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
    status, d = serving(tmp_path).json(at("/api/tracks", "a"))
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
            found = set(re.findall(r"(?:https?:)?//[\w.-]+\.\w+", path.read_text(encoding="utf-8")))
            assert found <= {"http://www.w3.org"}, path  # the SVG namespace: a name, not an address


def test_modules_import_only_files_that_exist():
    for path in (server.STATIC / "js").glob("*.js"):
        for name in re.findall(r'^(?:import|export) .*?from "(.+?)"', path.read_text(encoding="utf-8"), re.MULTILINE):
            assert (path.parent / name).is_file(), f"{path.name} imports {name}"


# ----------------------------------------------------------------------------- path safety

BAD_IDS = ["", "..", "../runs", "../../secret.txt", "block 1/../../secret.txt", "block 1/day 2/../day 2/back squat set 1 @ 100kg", "/", "//host/share",
           "\\\\host\\share", "C:/Windows", "C:\\Windows", "block 1\\day 2", "block 1/day 2", "block 1//day 2", "./" + SQUAT, "nope", "a\0b", "CON"]


@pytest.mark.parametrize("run", BAD_IDS)
@pytest.mark.parametrize("path", ["/api/clip", "/api/tracks", "/api/video", "/media/video", "/media/preview", "/media/cloud", "/media/file"])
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
    assert get(at("/api/preview", SQUAT), method="POST", Origin="http://evil.example")[0] == 403
    assert get(at("/api/clip", SQUAT), method="POST")[0] == 404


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
    assert get(at("/api/preview", SNATCH), method="POST")[0] == 404
    assert get(at("/api/tracks", SNATCH))[0] == 200
    status, headers, body = get(at("/media/file", SNATCH, name="keyframes.jpg"))
    assert status == 200 and headers["Content-Type"] == "image/jpeg" and body.startswith(b"\xff\xd8")


def test_playable_copy_keeps_every_frame(get, runs):
    url = at("/api/preview", SQUAT)
    assert get(at("/media/preview", SQUAT))[0] == 404
    assert get.json(url, method="POST")[1]["state"] in ("working", "ready")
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


# -------------------------------------------------------------------------------- command


def test_serve_command_passes_its_options(monkeypatch):
    calls = []
    monkeypatch.setattr(server, "serve", lambda *a: calls.append(a) or 0)
    assert cli.main(["serve", "runs/x", "--videos", "v", "--port", "9000", "--open"]) == 0
    assert cli.main(["serve", "runs/x"]) == 0
    assert calls == [("runs/x", "v", 9000, True), ("runs/x", None, None, False)]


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
