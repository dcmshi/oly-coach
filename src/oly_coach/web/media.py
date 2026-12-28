"""What the page needs to know about a run's video, and a playable copy for browsers that cannot decode it.

Phones record HEVC with uneven frame times. Two things follow. The page needs the time of every
frame to draw the tracking on the right one: taking frame i to be at i / fps is up to a frame out.
And a browser without HEVC support shows nothing, so on request a copy in H.264 is made with the ffmpeg
that comes with the package. The copy keeps every frame and its time, so the same table fits both.
"""

from __future__ import annotations

import re
import subprocess
import threading
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from .library import PREVIEW

LONG_SIDE = 1280
_FIT = (f"scale=w='if(gt(iw,ih),min({LONG_SIDE},iw),-2)':h='if(gt(iw,ih),-2,min({LONG_SIDE},ih))',"
        "pad=ceil(iw/2)*2:ceil(ih/2)*2")
# Decoding on the graphics chip is faster, but where it is not to be had ffmpeg may stop instead of doing without:
# the one that comes with the package does on a Linux machine without libva. So a second try is made on the processor.
_DECODING = (["-hwaccel", "auto"], [])


def _ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def inspect(video: Path) -> tuple[str, list[int] | None, np.ndarray | None]:
    """(codec name, [width, height] as shown, time in seconds of every frame in display order).
    Reads the container and decodes nothing."""
    done = subprocess.run([_ffmpeg(), "-hide_banner", "-nostdin", "-i", str(video), "-map", "0:v:0", "-c", "copy", "-f", "framecrc", "-"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    stream = done.stderr.split("Output #0")[0]
    named = re.search(r"Stream #0.*?Video: (\w+)", stream)
    pixels = re.search(r"Video: .*?\b(\d{2,5})x(\d{2,5})\b", stream)
    size = [int(pixels.group(1)), int(pixels.group(2))] if pixels else None
    if size and re.search(r"rotation of -?(90|270)\.", stream):  # a phone held upright records on its side
        size.reverse()
    base = re.search(r"^#tb 0: (\d+/\d+)", done.stdout, re.MULTILINE)
    stamps = [line.split(",")[2] for line in done.stdout.splitlines() if line.startswith("0,") and line.count(",") >= 4]
    times = None
    if base and stamps:
        try:
            ticks = np.sort(np.array([int(s) for s in stamps], dtype=np.int64))
        except ValueError:  # NOPTS: a container without frame times
            ticks = np.zeros(0, dtype=np.int64)
        if len(ticks) and (len(ticks) == 1 or np.diff(ticks).max() > 0):
            times = ticks * float(Fraction(base.group(1)))
    return named.group(1) if named else "", size, times


def info(video: Path, n_tracked: int, fps: float) -> dict[str, Any]:
    """The answer to /api/video: codec, frame times, and whether this can be the video the run was made from."""
    codec, size, times = inspect(video)
    out: dict[str, Any] = {"codec": codec, "size": size, "frames": None if times is None else len(times), "times": None, "matches": True}
    if times is not None and n_tracked:
        out["matches"] = bool(abs(len(times) - n_tracked) <= max(3, 0.02 * n_tracked))
        if out["matches"]:
            after = times[-1] + np.arange(1, max(0, n_tracked - len(times)) + 1) / fps
            out["times"] = [round(float(t), 5) for t in np.concatenate([times, after])[:n_tracked]]
    return out


@dataclass
class Job:
    state: str = "working"  # working | ready | failed
    done: int = 0  # frames
    why: str = ""
    process: subprocess.Popen | None = field(default=None, repr=False)
    stopped: bool = False  # the server is stopping: no second try


class Previews:
    """Makes `web_preview.mp4` in run folders, one ffmpeg process per clip, never twice for the same clip."""

    def __init__(self) -> None:
        self._jobs: dict[Path, Job] = {}
        self._lock = threading.Lock()

    @staticmethod
    def ready(run: Path, video: Path | None) -> bool:
        copy = run / PREVIEW
        return copy.is_file() and (video is None or copy.stat().st_mtime >= video.stat().st_mtime)

    def status(self, run: Path, video: Path | None) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(run)
        if job is not None and job.state != "ready":
            return {"state": job.state, "frames": job.done, "why": job.why}
        return {"state": "ready" if self.ready(run, video) else "none", "frames": 0, "why": ""}

    def start(self, run: Path, video: Path) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(run)
            if not (job and job.state == "working") and not self.ready(run, video):
                self._jobs[run] = job = Job()
                threading.Thread(target=self._make, args=(run, video, job), daemon=True).start()
        return self.status(run, video)

    @staticmethod
    def _make(run: Path, video: Path, job: Job) -> None:
        part = run / (PREVIEW + ".part")
        try:
            why = ""
            for decoding in _DECODING:
                if not job.stopped:
                    why = Previews._convert(video, part, decoding, job)
                    if not why:
                        break
            if why:
                raise OSError(why)
            part.replace(run / PREVIEW)
            job.state = "ready"
        except (OSError, ValueError) as e:
            part.unlink(missing_ok=True)
            job.state, job.why = "failed", str(e)

    @staticmethod
    def _convert(video: Path, part: Path, decoding: list[str], job: Job) -> str:
        """Run ffmpeg once. Why it failed; empty if it did not."""
        cmd = [_ffmpeg(), "-y", "-hide_banner", "-nostdin", "-loglevel", "error", "-progress", "pipe:1", *decoding,
               "-i", str(video), "-map", "0:v:0", "-an", "-fps_mode", "passthrough", "-vf", _FIT, "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "22", "-g", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(part)]
        job.done = 0
        job.process = proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                              errors="replace")
        assert proc.stdout is not None  # always a pipe
        said = ""
        for line in proc.stdout:
            if line.startswith("frame="):
                job.done = int(line[6:].strip() or 0)
            elif not re.match(r"\w+=", line):
                said = line.strip()
        return "" if proc.wait() == 0 else said or f"ffmpeg stopped with code {proc.returncode}"

    def stop(self) -> None:
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            job.stopped = True
            if job.process is not None and job.process.poll() is None:
                job.process.terminate()
