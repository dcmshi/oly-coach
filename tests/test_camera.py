"""The camera's tilt from the uprights in the room."""

import json

import cv2
import numpy as np
import pytest

from oly_coach import camera
from oly_coach.camera import Camera, from_uprights, from_video, uprights
from oly_coach.video import Writer

W, H = 540, 960


def poles(roll: float, pitch: float, n: int = 24, seed: int = 0, clutter: int = 10, focal: float = 0.0) -> np.ndarray:
    """(S, 2, 2) images of vertical poles in a room, and some sloping edges, as a camera tilted like that sees them."""
    rng = np.random.default_rng(seed)
    cam = Camera(W, H, focal=focal)
    r, p = np.radians(roll), np.radians(pitch)
    out = []
    for _ in range(n):
        z, x = rng.uniform(3, 8), rng.uniform(-1.2, 1.2)
        lo = rng.uniform(-1.0, 0.2)
        ends = []
        for up in (lo, lo + rng.uniform(0.7, 1.4)):
            ahead = z * np.cos(p) + up * np.sin(p)
            v = up * np.cos(p) - z * np.sin(p)
            ends.append([W / 2 + cam.focal * (x * np.cos(r) + v * np.sin(r)) / ahead, H / 2 - cam.focal * (v * np.cos(r) - x * np.sin(r)) / ahead])
        out.append(ends)
    for _ in range(clutter):
        a = rng.uniform([50, 50], [W - 50, H - 200])
        out.append([a, a + np.array([rng.uniform(15, 40), 120])])
    return np.array(out)


@pytest.mark.parametrize("roll, pitch", [(0.0, 0.0), (3.0, -2.5), (-2.0, 4.0), (1.0, -10.0)])
def test_roll_and_pitch_from_uprights(roll, pitch):
    cam = from_uprights(poles(roll, pitch), W, H)
    assert cam is not None
    assert cam.roll == pytest.approx(roll, abs=0.15) and cam.pitch == pytest.approx(pitch, abs=0.5)


def test_a_wrong_focal_length_hardly_changes_the_roll():
    """The phone's focal length is not known; what the bar path needs from it is the roll."""
    cam = from_uprights(poles(3.0, -2.5, focal=0.72 * H), W, H)
    assert cam is not None and cam.roll == pytest.approx(3.0, abs=0.2)


def test_level_undoes_the_tilt():
    """Seen by a level camera a pole stands at one x from floor to ceiling."""
    seg = poles(3.0, -2.5, clutter=0)
    raw, level = np.ptp(seg[:, :, 0], axis=1), np.ptp(Camera(W, H, 3.0, -2.5).level(seg)[:, :, 0], axis=1)
    assert raw.max() > 5 and level.max() < 1e-6


def test_too_few_uprights_say_nothing():
    assert from_uprights(poles(2.0, 0.0, n=5, clutter=0), W, H) is None
    assert from_uprights(np.empty((0, 2, 2)), W, H) is None


def room_video(path, roll: float):
    rng = np.random.default_rng(1)
    room = np.full((H, W, 3), 200, np.uint8)
    for i in range(14):
        x, top, bottom = 30 + 36 * i, rng.integers(60, 200), rng.integers(600, 900)
        a, b = np.radians(roll), (top - H / 2, bottom - H / 2)
        ends = [(round(x - np.tan(a) * v), round(H / 2 + v)) for v in b]
        cv2.line(room, ends[0], ends[1], (40, 40, 40), 5, cv2.LINE_AA)
    with Writer(path, 30.0, (W, H)) as w:
        for t in range(20):
            img = room.copy()
            cv2.circle(img, (100 + 15 * t, 500), 60, (30, 30, 200), -1)  # something that moves
            w.write(img)
    return path


def test_from_video_and_its_cache(tmp_path, monkeypatch):
    clip, saved = room_video(tmp_path / "room.mp4", 2.5), tmp_path / "camera.json"
    cam = camera.cached(clip, saved)
    assert cam is not None and cam.roll == pytest.approx(2.5, abs=0.3)
    monkeypatch.setattr(camera, "from_video", lambda path: pytest.fail("the clip was read again"))
    assert camera.cached(clip, saved) == cam
    monkeypatch.setattr(camera, "from_video", lambda path: None)
    assert camera.cached(clip, saved, redo=True) is None
    assert json.loads(saved.read_text()) == {"camera": None}
    assert camera.cached(clip, saved) is None
    saved.write_text("not json")
    assert camera.cached(clip, saved) is None


def test_a_video_that_cannot_be_read(tmp_path):
    assert from_video(tmp_path / "missing.mp4") is None


def test_uprights_leave_out_what_is_not_steep():
    img = np.full((H, W), 220, np.uint8)
    cv2.line(img, (100, 100), (105, 700), 30, 5, cv2.LINE_AA)
    cv2.line(img, (200, 800), (500, 780), 30, 5, cv2.LINE_AA)
    d = np.diff(uprights(img), axis=1)[:, 0]
    assert len(d) and (np.abs(d[:, 1]) > np.abs(d[:, 0])).all()
