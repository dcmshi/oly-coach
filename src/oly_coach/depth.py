"""Monocular depth with Depth Anything 3 (Apache-2.0 small/base ONNX exports) on ONNX Runtime."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import cv2
import numpy as np

REPOS = {"small": "onnx-community/depth-anything-v3-small", "base": "onnx-community/depth-anything-v3-base"}
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PATCH = 14


def model_path(size: str = "small") -> Path:
    """Download once into ~/.cache/oly-coach (a real directory: ORT rejects the HF cache's symlinked weights)."""
    from huggingface_hub import snapshot_download

    repo = REPOS[size]
    root = Path.home() / ".cache" / "oly-coach" / repo.split("/")[-1]
    if not (root / "onnx" / "model.onnx_data").exists():
        snapshot_download(repo, local_dir=root, allow_patterns=["onnx/*"])
    return root / "onnx" / "model.onnx"


class DepthEstimator:
    def __init__(self, size: str = "small", device: str = "auto", long_side: int = 518):
        import onnxruntime as ort

        available = ort.get_available_providers()
        wanted = {"cuda": "CUDAExecutionProvider", "directml": "DmlExecutionProvider", "cpu": "CPUExecutionProvider"}
        if device == "auto":
            providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in available]
        else:
            providers = [wanted.get(device, "CPUExecutionProvider")]
        self.session = ort.InferenceSession(str(model_path(size)), providers=[*providers, "CPUExecutionProvider"])
        self.long_side = long_side

    def __call__(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns depth (h, w) and confidence (h, w), both at the model's working resolution.

        Depth is up to an unknown scale; see scene3d for how that is found. The model also gives intrinsics,
        which are not used: for an upright picture its vertical focal length comes out 1.2 times the
        horizontal one, where the same picture on its side gives two alike. That squashed the cloud by 17%.
        """
        h, w = frame_bgr.shape[:2]
        s = self.long_side / max(h, w)
        nh, nw = max(PATCH, round(h * s / PATCH) * PATCH), max(PATCH, round(w * s / PATCH) * PATCH)
        img = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
        x = ((img - _MEAN) / _STD).transpose(2, 0, 1)[None, None]
        outputs = cast("list[np.ndarray]", self.session.run(None, {"pixel_values": np.ascontiguousarray(x)}))
        return outputs[0][0, 0], outputs[1][0, 0]


def backproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """(h, w, 3) camera-frame points: x right, y down, z forward."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], axis=-1)


def edge_mask(depth: np.ndarray, rel: float = 0.04) -> np.ndarray:
    """True where depth is smooth. Depth discontinuities smear into 'flying pixels' when back-projected."""
    gx = np.abs(cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3))
    return (gx + gy) / 8.0 < rel * depth
