import numpy as np
import pytest

from oly_coach import video
from oly_coach.types import VideoMeta


def gradient_frames(n=12, size=(120, 160)):
    """Smooth frames whose brightness encodes the frame number (survives H.264 compression)."""
    h, w = size
    ramp = np.tile(np.linspace(0, 60, w, dtype=np.float32), (h, 1))
    return [np.repeat((ramp + 15 * i)[:, :, None], 3, axis=2).astype(np.uint8) for i in range(n)]


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "sub" / "dir" / "clip.mp4"
    frames = gradient_frames()
    with video.Writer(path, 30.0, (160, 120)) as w:
        for f in frames:
            w.write(f)
    return path, frames


def test_writer_creates_parent_folders_and_a_file(clip):
    path, _ = clip
    assert path.exists() and path.stat().st_size > 0


def test_probe(clip):
    path, frames = clip
    meta = video.probe(path)
    assert isinstance(meta, VideoMeta)
    assert meta.path == path
    assert (meta.width, meta.height) == (160, 120)
    assert meta.fps == pytest.approx(30.0, abs=0.01)
    assert meta.n_frames == len(frames)


def test_probe_accepts_a_string_path(clip):
    assert video.probe(str(clip[0])).n_frames == len(clip[1])


def test_frames_round_trip(clip):
    path, frames = clip
    got = list(video.frames(path))
    assert len(got) == len(frames)
    for a, b in zip(got, frames):
        assert a.shape == b.shape and a.dtype == np.uint8
        assert np.abs(a.astype(int) - b.astype(int)).mean() < 4  # lossy, but close
    # frames come back in order: brightness rises by 15 a frame
    means = [f.mean() for f in got]
    assert np.all(np.diff(means) > 10)


def test_frames_is_lazy(clip):
    it = video.frames(clip[0])
    first = next(it)
    assert first.shape == (120, 160, 3)
    it.close()  # releasing early must not raise


@pytest.mark.parametrize("max_side, shape", [(80, (60, 80, 3)), (160, (120, 160, 3)), (1000, (120, 160, 3)), (None, (120, 160, 3))])
def test_frames_max_side_only_ever_shrinks(clip, max_side, shape):
    got = list(video.frames(clip[0], max_side=max_side))
    assert len(got) == len(clip[1]) and all(f.shape == shape for f in got)


def test_frames_max_side_on_a_portrait_clip(tmp_path):
    path = tmp_path / "tall.mp4"
    with video.Writer(path, 24.0, (90, 160)) as w:
        for _ in range(5):
            w.write(np.full((160, 90, 3), 80, np.uint8))
    meta = video.probe(path)
    assert (meta.width, meta.height, meta.n_frames) == (90, 160, 5)
    assert meta.fps == pytest.approx(24.0, abs=0.01)
    assert next(video.frames(path, max_side=80)).shape == (80, 45, 3)


@pytest.mark.parametrize("fps", [25.0, 29.97, 59.94, 120.0])
def test_frame_rate_survives(tmp_path, fps):
    path = tmp_path / "clip.mp4"
    with video.Writer(path, fps, (64, 48)) as w:
        for f in gradient_frames(6, (48, 64)):
            w.write(f)
    meta = video.probe(path)
    assert meta.fps == pytest.approx(fps, abs=0.01) and meta.n_frames == 6


def test_odd_dimensions_are_padded_to_even(tmp_path):
    path = tmp_path / "odd.mp4"
    with video.Writer(path, 30.0, (63, 47)) as w:
        for _ in range(4):
            w.write(np.full((47, 63, 3), 120, np.uint8))
    meta = video.probe(path)
    assert (meta.width, meta.height, meta.n_frames) == (64, 48, 4)


def test_writer_accepts_non_contiguous_frames(tmp_path):
    path = tmp_path / "flipped.mp4"
    frames = gradient_frames(4, (48, 64))
    with video.Writer(path, 30.0, (64, 48)) as w:
        for f in frames:
            w.write(f[:, ::-1])  # a negative-stride view
    got = next(video.frames(path))
    assert got[:, :8].mean() > got[:, -8:].mean()  # the ramp is mirrored


def test_writer_without_context_manager(tmp_path):
    w = video.Writer(tmp_path / "plain.mp4", 30.0, (64, 48))
    for _ in range(3):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.close()
    assert w.path == tmp_path / "plain.mp4" and video.probe(w.path).n_frames == 3


def test_writer_reports_ffmpeg_failure(tmp_path):
    w = video.Writer(tmp_path / "clip.not-a-format", 30.0, (64, 48))
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        w.close()  # ffmpeg cannot pick a container for that extension


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="cannot open video"):
        video.probe(tmp_path / "nope.mp4")
    with pytest.raises(FileNotFoundError, match="cannot open video"):
        next(video.frames(tmp_path / "nope.mp4"))


def test_file_that_is_not_a_video_raises(tmp_path):
    path = tmp_path / "notes.mp4"
    path.write_text("not a video")
    with pytest.raises((FileNotFoundError, ValueError)):
        video.probe(path)


def test_synthetic_squat_clip_is_what_it_says(squat_clip):
    path, centres = squat_clip
    meta = video.probe(path)
    assert (meta.width, meta.height) == (360, 400)
    assert meta.fps == pytest.approx(30.0, abs=0.01) and meta.n_frames == len(centres)
    # the plate goes down by 0.55 m (2.44 radii) and comes back
    assert np.ptp(centres[:, 1]) == pytest.approx(0.55 / 0.45 * 80, abs=1)
    assert centres[0, 1] == centres[-1, 1]
    frame = list(video.frames(path))[int(np.argmax(centres[:, 1]))]
    cx, cy = centres[np.argmax(centres[:, 1])].round().astype(int)
    assert frame[cy, cx + 25].mean() < 60  # the dark plate is where the generator put it
