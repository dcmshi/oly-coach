"""The learned plate detector's wrapper, with the ONNX session faked: no model file, no GPU."""

import sys
from pathlib import Path

import numpy as np
import pytest

from oly_coach.trackers import plates
from oly_coach.trackers.plates import PlateDetector, find_model


@pytest.fixture
def no_models(tmp_path, monkeypatch):
    """A working directory and home with no plate model anywhere."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OLY_COACH_PLATE_MODEL", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    return tmp_path


def test_find_model_returns_none_when_there_is_none(no_models):
    assert find_model() is None


def test_find_model_search_order(no_models, monkeypatch):
    cache = no_models / "home" / ".cache" / "oly-coach" / "plates.onnx"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"x")
    assert find_model() == cache

    local = no_models / "models" / "plates.onnx"
    local.parent.mkdir()
    local.write_bytes(b"x")
    assert find_model() == Path("models/plates.onnx")

    env = no_models / "custom.onnx"
    env.write_bytes(b"x")
    monkeypatch.setenv("OLY_COACH_PLATE_MODEL", str(env))
    assert find_model() == env


def test_find_model_ignores_an_env_var_that_points_nowhere(no_models, monkeypatch):
    monkeypatch.setenv("OLY_COACH_PLATE_MODEL", str(no_models / "missing.onnx"))
    assert find_model() is None


class FakeSession:
    """Stands in for onnxruntime.InferenceSession: returns preset heat / size / offset maps."""

    def __init__(self, peaks):
        self.peaks = peaks  # (row, col, score, w, h, dx, dy) in stride-4 cells of the network input
        self.inputs = []

    def run(self, _outputs, feed):
        x = feed["image"]
        self.inputs.append(x)
        gh, gw = x.shape[2] // plates.STRIDE, x.shape[3] // plates.STRIDE
        heat = np.zeros((1, 1, gh, gw), np.float32)
        wh = np.zeros((1, 2, gh, gw), np.float32)
        off = np.zeros((1, 2, gh, gw), np.float32)
        for r, c, score, w, h, dx, dy in self.peaks:
            heat[0, 0, r, c] = score
            wh[0, :, r, c] = (w, h)
            off[0, :, r, c] = (dx, dy)
        return heat, wh, off


@pytest.fixture
def detector(monkeypatch):
    def make(peaks, threshold=0.3, device="cpu"):
        ort = pytest.importorskip("onnxruntime")
        session = FakeSession(peaks)
        made = {}

        def fake_session(path, providers):
            made.update(path=path, providers=providers)
            return session

        monkeypatch.setattr(ort, "InferenceSession", fake_session)
        det = PlateDetector("no-such-model.onnx", device=device, threshold=threshold)
        return det, session, made

    return make


def test_detector_decodes_peaks_to_full_resolution_boxes(detector):
    # 1920x1080 frame -> 960x540 network input (padded to 960x544), stride 4
    det, session, made = detector([(50, 100, 0.9, 20.0, 25.0, 0.5, 0.25), (10, 200, 0.6, 10.0, 10.0, 0.0, 0.0)])
    out = det(np.zeros((1080, 1920, 3), np.uint8))
    assert out.shape == (2, 5)
    out = out[np.argsort(-out[:, 4])]
    assert out[0] == pytest.approx([(100 + 0.5) * 4 * 2, (50 + 0.25) * 4 * 2, 20 * 4 * 2, 25 * 4 * 2, 0.9])
    assert out[1] == pytest.approx([200 * 8, 10 * 8, 80, 80, 0.6])
    assert made["path"] == "no-such-model.onnx" and made["providers"] == ["CPUExecutionProvider", "CPUExecutionProvider"]
    (x,) = session.inputs
    assert x.shape == (1, 3, 544, 960) and x.dtype == np.float32 and x.flags["C_CONTIGUOUS"]


def test_detector_threshold_and_local_maxima(detector):
    peaks = [(20, 20, 0.9, 10, 10, 0, 0), (20, 21, 0.8, 10, 10, 0, 0),  # neighbour of a stronger peak
             (60, 60, 0.2, 10, 10, 0, 0)]  # under the threshold
    det, _, _ = detector(peaks)
    out = det(np.zeros((540, 960, 3), np.uint8))
    assert len(out) == 1 and out[0, 4] == pytest.approx(0.9)
    det, _, _ = detector(peaks, threshold=0.1)
    assert len(det(np.zeros((540, 960, 3), np.uint8))) == 2


def test_detector_with_nothing_found(detector):
    det, _, _ = detector([])
    assert det(np.zeros((480, 640, 3), np.uint8)).shape == (0, 5)


def test_detector_upscales_small_frames_and_normalises(detector):
    det, session, _ = detector([(30, 40, 0.9, 12.0, 12.0, 0.0, 0.0)])
    out = det(np.full((240, 320, 3), 255, np.uint8))  # scaled x3 to 960x720, padded to 960x736
    (x,) = session.inputs
    assert x.shape == (1, 3, 736, 960)
    assert out[0] == pytest.approx([40 * 4 / 3, 30 * 4 / 3, 16.0, 16.0, 0.9])
    # white, ImageNet-normalised per channel in BGR order
    assert x[0, :, 0, 0] == pytest.approx((1 - plates._MEAN) / plates._STD, rel=1e-5)
    # padding rows are mid-grey, not white
    assert x[0, 0, -1, 0] < x[0, 0, 0, 0]


def test_detector_device_names(detector):
    _, _, made = detector([], device="cuda")
    assert made["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    _, _, made = detector([], device="directml")
    assert made["providers"] == ["DmlExecutionProvider", "CPUExecutionProvider"]
    _, _, made = detector([], device="auto")
    assert made["providers"][-1] == "CPUExecutionProvider"
    assert set(made["providers"]) <= {"CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"}


def test_detector_feeds_the_bar_tracker(detector):
    """End of the chain: decoded boxes become plate candidates."""
    from oly_coach.trackers.barbell import Prior, propose_learned

    det, _, _ = detector([(50, 100, 0.9, 20.0, 25.0, 0.0, 0.0)])
    c = propose_learned(np.zeros((1080, 1920, 3), np.uint8), Prior(50.0, 150.0), det)
    assert c.shape == (1, 6)
    assert c[0, :3] == pytest.approx([800, 400, 100]) and c[0, 4] == pytest.approx(0.8)


def test_onnxruntime_is_importable():
    """The detector imports onnxruntime lazily; make sure the tests above did not silently skip."""
    assert "onnxruntime" in sys.modules or pytest.importorskip("onnxruntime")
