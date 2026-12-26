import struct

import numpy as np
import pytest

from oly_coach import video
from oly_coach.analysis import analyse
from oly_coach.viz import keyframes, overlay
from oly_coach.viz.plots import SERIES, summary_figure

from . import synth

FPS = synth.FPS
SIZE = (480, 240)  # frame height, width for the overlay tests


def png_size(path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def small_snatch():
    """A snatch whose pixel track fits a 480x240 frame, with its lifter."""
    x, y = synth.metric(synth.snatch()[0])
    bar = synth.to_track(x, y, origin=(140.0, 430.0))
    return bar, synth.pose_for_pull(bar)


# ---------------------------------------------------------- summary figure


FIGURE_CASES = {
    "snatch": lambda: analyse(synth.snatch()[0], FPS),
    "snatch_set": lambda: analyse(synth.repeat_from_floor(synth.snatch()[0], 3), FPS),
    "clean_and_jerk": lambda: analyse(synth.clean_and_jerk(), FPS),
    "jerk": lambda: analyse(synth.jerks(), FPS),
    "squats": lambda: analyse(synth.squats(reps=3), FPS),
    "more_reps_than_colours": lambda: analyse(synth.squats(reps=len(SERIES) + 2), FPS),
    "no_reps": lambda: analyse(synth.squats(reps=1, depth=0.1), FPS, lift="snatch"),
    "oblique_unreliable": lambda: analyse(synth.with_conf(synth.with_aspect(synth.snatch()[0], 0.6), 0.35), FPS),
}


@pytest.mark.parametrize("case", list(FIGURE_CASES))
def test_summary_figure_writes_a_png(case, tmp_path):
    res = FIGURE_CASES[case]()
    path = summary_figure(res, tmp_path / "bar_path.png", title=f"{case} - test")
    assert path == tmp_path / "bar_path.png" and path.exists()
    assert png_size(path) == (12 * 130, 6 * 130)
    assert path.stat().st_size > 5000


def test_summary_figure_creates_folders_and_accepts_str(tmp_path):
    res = FIGURE_CASES["snatch"]()
    target = tmp_path / "a" / "b" / "fig.png"
    assert summary_figure(res, str(target)) == target and target.exists()


def test_summary_figure_closes_its_figure(tmp_path):
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    summary_figure(FIGURE_CASES["squats"](), tmp_path / "fig.png")
    assert plt.get_fignums() == before


def test_summary_figure_shows_the_path_it_was_given(tmp_path):
    """A lift and a flat line give different pictures (the plot is drawn from the data, not a template)."""
    a = summary_figure(FIGURE_CASES["snatch"](), tmp_path / "a.png")
    b = summary_figure(FIGURE_CASES["no_reps"](), tmp_path / "b.png")
    assert a.read_bytes() != b.read_bytes()


# ----------------------------------------------------------------- overlay


@pytest.mark.parametrize("v, expected_end", [(-1.0, 0), (0.0, 0), (overlay.MAX_SPEED, 255), (99.0, 255)])
def test_speed_colour_is_clamped(v, expected_end):
    c = overlay.speed_colour(v)
    assert len(c) == 3 and all(isinstance(x, int) and 0 <= x <= 255 for x in c)
    assert c == tuple(int(x) for x in overlay._LUT[expected_end])


def test_speed_colour_changes_with_speed():
    assert len({overlay.speed_colour(v) for v in np.linspace(0, overlay.MAX_SPEED, 6)}) == 6


def test_phase_labels_for_a_pull():
    ev = {"liftoff": 10, "peak_velocity": 30, "peak_height": 40, "catch": 50, "recovery_end": 80}
    assert overlay._phase(ev, 5) == ""
    assert overlay._phase(ev, 10) == "pull"
    assert overlay._phase(ev, 35) == "turnover"
    assert overlay._phase(ev, 60) == "recovery"
    assert overlay._phase(ev, 80) == "standing"


def test_phase_labels_for_a_squat_and_a_jerk():
    squat = {"descent_start": 10, "bottom": 50, "peak_velocity": 70, "ascent_end": 90}
    assert [overlay._phase(squat, f) for f in (10, 49, 50, 75, 90)] == ["descent", "descent", "ascent", "ascent", "standing"]
    jerk = {"jerk_dip_start": 10, "jerk_dip_bottom": 20, "jerk_peak_velocity": 25, "jerk_peak_height": 30,
            "jerk_catch": 35, "jerk_end": 60}
    assert [overlay._phase(jerk, f) for f in (12, 22, 27, 40, 60)] == [
        "jerk dip", "jerk drive", "jerk turnover", "jerk recovery", "standing"]


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    bar, pose = small_snatch()
    res = analyse(bar, FPS, pose)
    n = 150  # through the catch
    grey = np.full((*SIZE, 3), 90, np.uint8)
    out = tmp_path_factory.mktemp("overlay") / "deep" / "overlay.mp4"
    path = overlay.render((grey for _ in range(n)), out, FPS, res, bar, pose)
    return path, out, n, res, bar


def test_render_writes_a_video_of_the_same_shape(rendered):
    path, out, n, _, _ = rendered
    assert path == out and path.exists()
    meta = video.probe(path)
    assert (meta.width, meta.height, meta.n_frames) == (SIZE[1], SIZE[0], n)
    assert meta.fps == pytest.approx(FPS, abs=0.01)


def test_render_draws_on_the_frames(rendered):
    path, _, _, res, bar = rendered
    frames = list(video.frames(path))
    rep = res.analysis.reps[0]
    before, during = frames[5].astype(int), frames[rep.events["peak_height"]].astype(int)
    # every frame has the lift label, speed readout, skeleton and plate circle
    assert (np.abs(before - 90).max(axis=2) > 60).sum() > 200
    # during the rep the bar path is drawn as well: more of the frame is covered
    changed_before = (np.abs(before - 90).max(axis=2) > 60).sum()
    changed_during = (np.abs(during - 90).max(axis=2) > 60).sum()
    assert changed_during > changed_before
    # the white dot marking the bar sits on the track
    x, y = bar.xy_px[5].round().astype(int)
    assert frames[5][y, x].min() > 180


def test_render_without_pose_and_with_low_confidence_plate(tmp_path):
    bar, _ = small_snatch()
    bar = synth.with_conf(bar, np.where(np.arange(len(bar)) % 2, 1.0, 0.35))
    bar.xy_px[40:44] = np.nan  # frames with no plate to draw
    res = analyse(bar, FPS)
    grey = np.full((*SIZE, 3), 90, np.uint8)
    path = overlay.render([grey] * 60, tmp_path / "overlay.mp4", FPS, res, bar)
    assert video.probe(path).n_frames == 60


def test_render_stops_at_the_end_of_the_track(tmp_path):
    bar = synth.to_track(*synth.metric(synth.squats(reps=1)), origin=(120.0, 150.0))
    res = analyse(bar, FPS, synth.pose_for_rack(bar))
    grey = np.full((*SIZE, 3), 90, np.uint8)
    path = overlay.render((grey for _ in range(len(bar) + 25)), tmp_path / "overlay.mp4", FPS, res, bar)
    assert video.probe(path).n_frames == len(bar)


def test_render_with_no_reps(tmp_path):
    bar = synth.to_track(np.zeros(30), np.zeros(30), origin=(120.0, 150.0))
    res = analyse(bar, FPS, lift="snatch")
    assert res.analysis.reps == []
    grey = np.full((*SIZE, 3), 90, np.uint8)
    assert video.probe(overlay.render([grey] * 30, tmp_path / "o.mp4", FPS, res, bar)).n_frames == 30


def test_render_with_no_frames_raises(tmp_path):
    bar, _ = small_snatch()
    with pytest.raises(ValueError, match="no frames"):
        overlay.render([], tmp_path / "overlay.mp4", FPS, analyse(bar, FPS), bar)
    assert not (tmp_path / "overlay.mp4").exists()


# ---------------------------------------------------------- keyframe contact sheet


def jpeg_size(path) -> tuple[int, int]:
    import cv2

    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    return img.shape[1], img.shape[0]


def test_wanted_frames_are_the_rep_events():
    bar, pose = small_snatch()
    res = analyse(bar, FPS, pose)
    want = keyframes.wanted(res, len(bar))
    rep = res.analysis.reps[0]
    assert set(want) == set(rep.events.values())
    assert all(label.startswith("r1 ") for label in want.values())
    # events that share a frame share a tile
    assert sum(label.count(" / ") + 1 for label in want.values()) == len(rep.events)


def test_wanted_frames_spread_over_the_clip_when_there_are_no_reps():
    bar = synth.to_track(np.zeros(100), np.zeros(100), origin=(120.0, 150.0))
    res = analyse(bar, FPS, lift="snatch")
    want = keyframes.wanted(res, len(bar))
    assert sorted(want) == [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]
    assert set(want.values()) == {"no reps found"}
    assert keyframes.wanted(res, 0) == {}


def test_contact_sheet_has_a_tile_per_event_frame_and_the_trace(tmp_path):
    bar, pose = small_snatch()
    res = analyse(bar, FPS, pose)
    n = len(keyframes.wanted(res, len(bar)))
    grey = np.full((*SIZE, 3), 90, np.uint8)
    path = keyframes.contact_sheet((grey for _ in range(len(bar))), tmp_path / "deep" / "keyframes.jpg", res, bar, pose)
    tile_w = round(SIZE[1] * keyframes.TILE_HEIGHT / SIZE[0])
    rows = -(-n // keyframes.PER_ROW)
    assert jpeg_size(path) == (tile_w * min(n, keyframes.PER_ROW), rows * keyframes.TILE_HEIGHT + 260)


def test_contact_sheet_without_pose_and_with_gaps(tmp_path):
    bar, _ = small_snatch()
    res = analyse(bar, FPS)
    bar.xy_px[:] = np.nan  # nothing to mark; must still draw
    grey = np.full((*SIZE, 3), 90, np.uint8)
    assert keyframes.contact_sheet([grey] * len(bar), tmp_path / "k.jpg", res, bar).exists()


def test_contact_sheet_with_no_frames_raises(tmp_path):
    bar, _ = small_snatch()
    with pytest.raises(ValueError, match="no frames"):
        keyframes.contact_sheet([], tmp_path / "k.jpg", analyse(bar, FPS), bar)


def test_height_trace_boxes_each_rep():
    bar = synth.to_track(*synth.metric(synth.squats(reps=2)), origin=(120.0, 150.0))
    res = analyse(bar, FPS, synth.pose_for_rack(bar))
    plot = keyframes.height_trace(res, bar, 600)
    assert plot.shape == (260, 600, 3)
    blue = (plot[:, :, 0] > 150) & (plot[:, :, 1] < 60) & (plot[:, :, 2] < 60)
    assert blue.any() and len(res.analysis.reps) == 2
    flat = keyframes.height_trace(analyse(bar, FPS, lift="snatch"), bar, 1)
    assert flat.shape == (260, 1, 3)
