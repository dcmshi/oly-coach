"""2D body + feet keypoints with RTMPose (Halpe-26) through ONNX Runtime."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..types import KEYPOINTS, PoseTrack


def pick_device(device: str = "auto") -> str:
    """Map 'auto' to the best ONNX Runtime provider present, and teach rtmlib about DirectML."""
    import onnxruntime as ort
    from rtmlib.tools import base

    ort.set_default_logger_severity(3)  # hide "some nodes not assigned to the preferred provider" chatter
    settings = base.RTMLIB_SETTINGS["onnxruntime"]
    settings.setdefault("directml", "DmlExecutionProvider")
    if device != "auto":
        return device
    available = ort.get_available_providers()
    for name in ("cuda", "directml", "mps"):
        if settings.get(name) in available:
            return name
    return "cpu"


class PoseEstimator:
    def __init__(self, mode: str = "balanced", device: str = "auto"):
        from rtmlib import BodyWithFeet

        self.device = pick_device(device)
        self.model = BodyWithFeet(mode=mode, backend="onnxruntime", device=self.device, to_openpose=False)

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (P, 26, 2) keypoints and (P, 26) scores for every person found."""
        kpts, scores = self.model(frame)
        return np.asarray(kpts, dtype=float).reshape(-1, len(KEYPOINTS), 2), np.asarray(scores, dtype=float).reshape(
            -1, len(KEYPOINTS)
        )


def _box(k: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, float]:
    good = k[s > 0.3] if (s > 0.3).sum() >= 4 else k
    lo, hi = good.min(axis=0), good.max(axis=0)
    return (lo + hi) / 2, float(np.prod(hi - lo))


def track_lifter(frames: Iterable[np.ndarray], estimator: PoseEstimator, progress=None) -> PoseTrack:
    """Run pose on every frame and follow one person: the lifter.

    The lifter is taken to be the largest confident person in the first frame
    they appear, then followed by nearest box centre so spotters, coaches and
    people walking past do not steal the track.
    """
    xy, conf = [], []
    centre, size = None, None
    for i, frame in enumerate(frames):
        kpts, scores = estimator(frame)
        choice = None
        if len(kpts):
            boxes = [_box(k, s) for k, s in zip(kpts, scores)]
            if centre is None:
                choice = int(np.argmax([area * s.mean() for (_, area), s in zip(boxes, scores)]))
            else:
                d = [np.linalg.norm(c - centre) for c, _ in boxes]
                j = int(np.argmin(d))
                if d[j] < 0.75 * np.sqrt(size):  # reject jumps to a different person
                    choice = j
            if choice is not None:
                centre, size = boxes[choice]
        if choice is None:
            xy.append(np.full((len(KEYPOINTS), 2), np.nan))
            conf.append(np.zeros(len(KEYPOINTS)))
        else:
            xy.append(kpts[choice])
            conf.append(scores[choice])
        if progress:
            progress(i)
    return PoseTrack(xy_px=np.asarray(xy), conf=np.asarray(conf))
