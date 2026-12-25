"""Learned plate detector (CenterNet-style, ONNX). Optional: without a model file the
barbell tracker falls back to classical ellipse fitting.

Train one with training/train_plates.py; it is looked for at, in order:
$OLY_COACH_PLATE_MODEL, ./models/plates.onnx, ~/.cache/oly-coach/plates.onnx.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import cv2
import numpy as np

STRIDE = 4
LONG_SIDE = 960
_MEAN = np.array([0.406, 0.456, 0.485], dtype=np.float32)  # BGR
_STD = np.array([0.225, 0.224, 0.229], dtype=np.float32)


def find_model() -> Path | None:
    candidates = [os.environ.get("OLY_COACH_PLATE_MODEL"), "models/plates.onnx",
                  Path.home() / ".cache" / "oly-coach" / "plates.onnx"]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return None


class PlateDetector:
    def __init__(self, path: str | Path, device: str = "auto", threshold: float = 0.3):
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        available = ort.get_available_providers()
        named = {"cuda": "CUDAExecutionProvider", "directml": "DmlExecutionProvider", "cpu": "CPUExecutionProvider"}
        providers = (
            [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in available]
            if device == "auto" else [named.get(device, "CPUExecutionProvider")]
        )
        self.session = ort.InferenceSession(str(path), providers=[*providers, "CPUExecutionProvider"])
        self.threshold = threshold

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Plates in the frame as rows of (cx, cy, width, height, score), full-resolution pixels."""
        h, w = frame_bgr.shape[:2]
        s = LONG_SIDE / max(h, w)
        img = cv2.resize(frame_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s != 1 else frame_bgr
        ph, pw = (-img.shape[0]) % 32, (-img.shape[1]) % 32
        if ph or pw:
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = ((img.astype(np.float32) / 255 - _MEAN) / _STD).transpose(2, 0, 1)[None]
        outputs = cast("list[np.ndarray]", self.session.run(None, {"image": np.ascontiguousarray(x)}))
        heat, wh, off = (o[0] for o in outputs)
        hm = heat[0]
        peak = (hm == cv2.dilate(hm, np.ones((3, 3), np.uint8))) & (hm > self.threshold)
        ys, xs = np.nonzero(peak)
        out = np.empty((len(ys), 5), dtype=np.float32)
        out[:, 0] = (xs + off[0, ys, xs]) * STRIDE / s
        out[:, 1] = (ys + off[1, ys, xs]) * STRIDE / s
        out[:, 2] = wh[0, ys, xs] * STRIDE / s
        out[:, 3] = wh[1, ys, xs] * STRIDE / s
        out[:, 4] = hm[ys, xs]
        return out
