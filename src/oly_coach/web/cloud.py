"""A point cloud small enough for the page, taken from a run's viewer recording (`scene.rrd`).

`analyze --cloud` has already done the slow part, the depth of every frame. Here the recording is read
back, thinned, and stood on the floor with the lifter in the middle, in the page's axes: x right and
z toward the camera as filmed, y up. The result is kept as `cloud.bin` next to the recording and
made again when the recording is newer. The format is that of tracks.py, positions in millimetres.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .library import ANALYSIS, CLOUD, SCENE, NotFound
from .tracks import pack

ROOM_POINTS = 60000  # the whole room, once
LIFTING, BETWEEN = 7000, 1200  # points of the lifter and bar in a frame inside a rep (with a second either side), and in any other
REACH_M = 9.0  # nothing further from the lifter than this: far walls are guesswork and only get in the way


def _points(batch) -> tuple[np.ndarray, np.ndarray]:
    """(positions in metres, colours as 0xRRGGBBAA) of a one-row batch of 3D points."""
    xyz, rgba = (batch.column(f"Points3D:{name}").values for name in ("positions", "colors"))
    return xyz.values.to_numpy(zero_copy_only=False).reshape(-1, 3), rgba.to_numpy(zero_copy_only=False).astype(np.uint32)


def _thin(xyz: np.ndarray, rgba: np.ndarray, most: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if len(xyz) > most:
        pick = rng.choice(len(xyz), most, replace=False)
        xyz, rgba = xyz[pick], rgba[pick]
    return xyz, rgba


def read(scene: Path, spans: Sequence[tuple[int, int]] = ()) -> tuple[tuple[np.ndarray, np.ndarray], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """The room's points and, by video frame, the lifter's, thinned and in the recording's own axes.
    `spans` are the first and last frames of the stretches to keep in more detail."""
    from rerun.chunk import RrdReader

    rng = np.random.default_rng(0)
    room, lifter = (np.empty((0, 3)), np.empty(0, np.uint32)), {}
    for chunk in RrdReader(scene).stream():
        path = str(chunk.entity_path)
        if path == "/world/background":
            room = _thin(*_points(chunk.to_record_batch()), ROOM_POINTS, rng)
        elif path == "/world/lifter":
            rows = chunk.to_record_batch()
            for i, frame in enumerate(rows.column("frame").to_pylist()):
                most = LIFTING if any(a <= frame <= b for a, b in spans) else BETWEEN
                lifter[int(frame)] = _thin(*_points(rows.take([i])), most, rng)
    return room, lifter


def message(scene: Path, spans: Sequence[tuple[int, int]] = ()) -> bytes:
    room, lifter = read(scene, spans)
    frames = sorted(lifter)
    seen = [lifter[f][0] for f in frames if len(lifter[f][0])]
    if not seen:
        raise NotFound("the viewer recording has no points of the lifter")
    every = np.concatenate(seen)
    feet = np.array([np.median(every[:, 0]), np.percentile(every[:, 1], 99), np.median(every[:, 2])])

    def place(xyz: np.ndarray) -> np.ndarray:
        return np.clip(np.round((xyz - feet) * [1000, -1000, -1000]), -32767, 32767).astype(np.int16)

    def rgb(rgba: np.ndarray) -> np.ndarray:  # 0xRRGGBBAA to 0xAABBGGRR, which is what a canvas holds
        return rgba.astype(">u4").view(np.uint8).reshape(-1, 4).copy().view("<u4").reshape(-1).astype(np.uint32) | np.uint32(0xFF000000)

    near = np.linalg.norm(room[0] - feet, axis=1) < REACH_M
    counts = [len(lifter[f][0]) for f in frames]
    return pack({}, {
        "room": place(room[0][near]), "room_rgb": rgb(room[1][near]),
        "frames": np.array(frames, np.int32), "first": np.concatenate([[0], np.cumsum(counts)]).astype(np.int32),
        "lifter": place(np.concatenate([lifter[f][0] for f in frames])), "lifter_rgb": rgb(np.concatenate([lifter[f][1] for f in frames])),
    })


def ensure(run: Path) -> Path:
    """The run's `cloud.bin`, made from its recording if it is missing or older than it."""
    out, scene = run / CLOUD, run / SCENE
    if not scene.is_file():
        if out.is_file():
            return out
        raise NotFound(f"this run has no {SCENE}; make one with analyze --cloud")
    if not out.is_file() or out.stat().st_mtime < scene.stat().st_mtime:
        part = out.with_suffix(".part")
        an = json.loads((run / ANALYSIS).read_text(encoding="utf-8"))
        second = round(an["fps"])
        part.write_bytes(message(scene, [(r["start"] - second, r["end"] + second) for r in an["reps"]]))
        part.replace(out)
    return out
