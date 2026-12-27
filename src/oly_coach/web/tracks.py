"""The per-frame data of one run as a single binary message.

A clip has around 1,700 frames of 26 keypoints. As JSON objects that is several megabytes to parse;
here it is a few hundred kilobytes that the page views as typed arrays without copying.

Layout: a uint32 with the length of the header, the header (JSON, padded to a multiple of 4 bytes),
then the arrays one after another, each starting on a multiple of 4 bytes. The header's `arrays` gives each
array's name, type, shape and offset from the end of the header. Pixel positions are int16 in units
of `px_unit` pixels, with -32768 for "not known". All numbers are little-endian.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from .. import body3d, gapfill
from ..kinematics import bar_kinematics
from ..signal import smooth
from ..trackers.barbell import fuse
from ..trackers.pose import only_the_lifter
from ..types import KEYPOINTS, KP, SHAFT_CONF, SKELETON, BarTrack, PoseTrack
from .library import ANALYSIS, NotFound

UNKNOWN = -32768
LOST, HANDS, SHAFT, PLATE = range(4)  # `bar_by`: how the bar was located in a frame


def pack(header: dict[str, Any], arrays: dict[str, np.ndarray]) -> bytes:
    specs, chunks, at = [], [], 0
    for name, a in arrays.items():
        raw = np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        specs.append({"name": name, "type": a.dtype.name, "shape": list(a.shape), "offset": at})
        raw += b"\0" * (-len(raw) % 4)
        chunks.append(raw)
        at += len(raw)
    head = json.dumps({**header, "arrays": specs}).encode()
    head += b" " * (-len(head) % 4)
    return len(head).to_bytes(4, "little") + head + b"".join(chunks)


def unpack(data: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The inverse of `pack`, as the page does it."""
    size = int.from_bytes(data[:4], "little")
    header = json.loads(data[4: 4 + size])
    arrays = {}
    for s in header["arrays"]:
        dtype = np.dtype(s["type"]).newbyteorder("<")
        arrays[s["name"]] = np.frombuffer(data, dtype, int(np.prod(s["shape"])), 4 + size + s["offset"]).reshape(s["shape"])
    return header, arrays


def _px(xy: np.ndarray, unit: float) -> np.ndarray:
    v = np.asarray(xy, dtype=float) / unit
    return np.where(np.isfinite(v) & (np.abs(v) < 32767), np.round(np.nan_to_num(v)), UNKNOWN).astype(np.int16)


def load(run: Path) -> tuple[PoseTrack | None, BarTrack, dict[str, Any]]:
    """(pose, bar, analysis) of a run, with the bar put together the way `analyze` did it."""
    from ..cli import _cached_plates

    try:
        an = json.loads((run / ANALYSIS).read_text(encoding="utf-8"))
        with np.load(run / "tracks.npz") as z:
            pose = only_the_lifter(PoseTrack(z["pose_xy"], z["pose_conf"]), an["fps"]) if "pose_xy" in z else None
            plates = _cached_plates(z)
            bar = None if plates else BarTrack(z["bar_xy"], z["bar_r"], z["bar_conf"], z.get("bar_aspect", None))
    except FileNotFoundError as e:
        raise NotFound(f"this run has no {Path(e.filename).name}") from e
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as e:
        raise NotFound(f"the tracks of this run could not be read ({type(e).__name__}); analyse the clip again with --retrack") from e
    if bar is None:
        if any(n.startswith("Plate gap filling") for n in an.get("notes", [])):  # the analysis used the filled plates
            ask = gapfill.request(plates, an["fps"])
            got = gapfill.answers(run / "gapfill.npz", ask) if ask is not None else None
            if ask is not None and got is not None:
                plates = gapfill.fill(plates, ask, got, an["fps"])[0]
        bar = fuse(plates, pose, an["fps"])
    return pose, bar, an


def _body(run: Path, fps: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The 3D body model's joints, smoothed as for the angles and stood on the floor: x right and z toward the
    camera as filmed, y up, metres. Each stretch of frames is centred on its own, since the lifter moves
    about between reps and the model's distance from the camera is its least certain number."""
    try:
        body = body3d.load(run / "body3d.npz")
    except (body3d.Body3DError, OSError, ValueError, KeyError, zipfile.BadZipFile):
        return {}, {}
    if not len(body.frames):
        return {}, {}
    up = body.up / (np.linalg.norm(body.up) + 1e-12)
    right = np.array([1.0, 0.0, 0.0]) - up[0] * up
    right /= np.linalg.norm(right) + 1e-12
    axes = np.stack([right, up, np.cross(right, up)])  # rows; the third points toward the camera
    joints = body.joints @ axes.T
    at = {n: i for i, n in enumerate(body3d.NAMES)}
    feet = [at[n] for n in ("l_ankle", "r_ankle", "l_toe", "r_toe")]
    hips = [at["l_hip"], at["r_hip"]]
    out = np.empty_like(joints)
    for part in np.split(np.arange(len(joints)), np.flatnonzero(np.diff(body.frames) > 1) + 1):
        j = smooth(joints[part].reshape(len(part), -1), fps).reshape(len(part), -1, 3)
        with np.errstate(invalid="ignore"):
            floor = np.nanpercentile(np.nanmin(j[:, feet, 1], axis=1), 20)
            middle = np.nanmedian(np.nanmean(j[:, feet], axis=1), axis=0)
        out[part] = j - np.array([middle[0], floor, middle[2]])
    across = np.nanmedian(out[:, hips[1]] - out[:, hips[0]], axis=0)
    ahead = np.array([across[2], 0.0, -across[0]])  # up x across: the way the hips face
    toes = np.nanmedian(out[:, at["l_toe"]] - out[:, at["l_ankle"]] + out[:, at["r_toe"]] - out[:, at["r_ankle"]], axis=0)
    ahead *= -1.0 if ahead @ toes < 0 else 1.0
    ahead /= np.linalg.norm(ahead) + 1e-12
    header = {"body": {"names": list(body3d.NAMES), "forward": [round(float(v), 4) for v in ahead], "model": body.model}}
    return header, {"body_frames": body.frames.astype(np.int32), "body_joints": out.astype(np.float32)}


def message(run: Path) -> bytes:
    """What the clip page needs per frame: tracking, bar kinematics and, if there is one, the 3D body model."""
    pose, bar, an = load(run)
    fps, n = float(an["fps"]), len(bar)
    # The same function, scale and direction the analysis used, so the charts agree with the report's numbers.
    k = bar_kinematics(bar, fps, facing=an.get("facing", 1), m_per_px=an["m_per_px"])
    first = int(np.argmax(k.valid))
    path = np.stack([k.x * k.view_aspect * k.facing, -k.y], axis=1) / k.m_per_px
    path += bar.xy_px[first] - path[first]  # the smoothed bar path, back in pixels

    seen = np.isfinite(bar.xy_px).all(axis=1)
    by = np.select([~seen, bar.conf > 0.5, bar.conf >= SHAFT_CONF], [LOST, PLATE, SHAFT], HANDS).astype(np.uint8)
    largest = max(float(np.nanmax(np.abs(a), initial=1.0)) for a in (path, bar.xy_px, *([pose.xy_px] if pose else [])))
    unit = 0.125 if largest < 4000 else 0.5
    arrays = {
        "height": k.y.astype(np.float32), "vy": k.vy.astype(np.float32), "speed": k.speed.astype(np.float32),
        "bar": _px(bar.xy_px, unit), "bar_r": _px(bar.radius_px, unit), "bar_by": by, "path": _px(path, unit),
    }
    if bar.ends_px is not None:
        arrays["ends"] = _px(bar.ends_px.reshape(n, 4), unit)
    if pose is not None:
        arrays["pose"] = _px(pose.xy_px, unit)
        arrays["pose_conf"] = np.round(np.clip(np.nan_to_num(pose.conf), 0, 1) * 255).astype(np.uint8)
    extra, joints = _body(run, fps) if (run / "body3d.npz").is_file() else ({}, {})
    header = {"n": n, "fps": fps, "px_unit": unit, "m_per_px": k.m_per_px, "keypoints": KEYPOINTS,
              "bones": [[KP[a], KP[b]] for a, b in SKELETON], **extra}
    return pack(header, {**arrays, **joints})
