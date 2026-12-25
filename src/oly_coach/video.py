"""Video reading and writing via OpenCV (bundles its own FFmpeg, so none is needed on PATH)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Self

import cv2
import numpy as np

from .types import VideoMeta


def probe(path: str | Path) -> VideoMeta:
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        ok, frame = cap.read()  # read one frame: reported size ignores phone rotation metadata
        if not ok:
            raise ValueError(f"video has no decodable frames: {path}")
        h, w = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    return VideoMeta(path=path, fps=float(fps), width=w, height=h, n_frames=n)


def frames(path: str | Path, max_side: int | None = None) -> Iterator[np.ndarray]:
    """Yield BGR frames, optionally downscaled so the long side is <= max_side."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_side:
                h, w = frame.shape[:2]
                s = max_side / max(h, w)
                if s < 1.0:
                    frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            yield frame
    finally:
        cap.release()


class Writer:
    """H.264 MP4 writer. Pipes raw frames to the ffmpeg binary bundled with imageio-ffmpeg."""

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        import subprocess

        import imageio_ffmpeg

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        w, h = size
        self._proc = subprocess.Popen(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                # yuv420p needs even dimensions
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(self.path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        assert self._proc.stdin is not None  # always a pipe: Popen(stdin=PIPE)
        self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        if self._proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
