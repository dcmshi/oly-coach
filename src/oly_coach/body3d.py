"""Optional 3D body pass: joint angles that do not depend on where the camera stood.

The 2D angles in `kinematics.joint_angles` are measured in the image, so they are only right
from a true side view. This pass runs a monocular body-mesh model (GEM-X) on the frames inside
lifts and reads knee, hip, ankle, trunk and shin angles from its 3D joints instead.

The model needs PyTorch and several gigabytes of weights, so it lives in its own environment
under `tools/body3d` and is run as a separate program. Nothing here imports it. See
`tools/body3d/README.md` for installing it and for the licences of the model and weights.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import worker as worker_program
from .kinematics import JointAngles
from .signal import fill_gaps, smooth
from .types import PoseTrack

NAMES = ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
         "l_knee", "r_knee", "l_ankle", "r_ankle", "l_toe", "r_toe", "head")
PYTHON_ENV, HOME_ENV = "OLY_COACH_BODY3D_PYTHON", "OLY_COACH_BODY3D_HOME"
PAD_S = 0.75  # seconds of video kept either side of each lift
NOT_INSTALLED = 3  # worker's exit code when its environment or weights are missing
STANDING_FRAMES = 10  # frames of standing straight needed before leans are measured from that posture


class Body3DError(RuntimeError):
    pass


@dataclass
class Body3D:
    """3D joints for some frames of a clip, in the camera's frame (x right, y down, z away), metres."""

    frames: np.ndarray  # (M,) source frame indices, sorted
    joints: np.ndarray  # (M, len(NAMES), 3)
    up: np.ndarray  # (3,) which way is up in that frame
    model: str = ""

    def point(self, name: str) -> np.ndarray:
        return self.joints[:, NAMES.index(name)]


def load(path: str | Path) -> Body3D:
    with np.load(path) as z:
        names = tuple(str(n) for n in z["names"])
        if names != NAMES:
            raise Body3DError(f"{path} has joints {names}, expected {NAMES}")
        frames, joints = z["frames"].astype(int), z["joints"].astype(float)
        if joints.shape != (len(frames), len(NAMES), 3):
            raise Body3DError(f"{path}: joints have shape {joints.shape} for {len(frames)} frames")
        return Body3D(frames, joints, z["up"].astype(float), str(z["model"]) if "model" in z else "")


def _repo() -> Path:
    return Path(__file__).resolve().parents[2]


def find_python() -> Path | None:
    """The 3D environment's interpreter: $OLY_COACH_BODY3D_PYTHON, else the one install.py makes."""
    named = os.environ.get(PYTHON_ENV)
    if named:
        return Path(named) if Path(named).exists() else None
    for root in (Path.cwd(), _repo()):
        for rel in ("tools/body3d/.venv/Scripts/python.exe", "tools/body3d/.venv/bin/python"):
            if (root / rel).exists():
                return root / rel
    return None


def find_worker() -> Path | None:
    for root in (Path.cwd(), _repo()):
        if (root / "tools" / "body3d" / "worker.py").exists():
            return root / "tools" / "body3d" / "worker.py"
    return None


def lift_frames(spans: Sequence[tuple[int, int]], n_frames: int, fps: float, pad_s: float = PAD_S) -> np.ndarray:
    """Frame indices to run the model on: each (start, end) span with some lead-in and follow-through."""
    pad = round(pad_s * fps)
    keep = np.zeros(n_frames, dtype=bool)
    for start, end in spans:
        keep[max(0, start - pad): min(n_frames, end + pad + 1)] = True
    return np.flatnonzero(keep)


def lifter_boxes(pose: PoseTrack, frames: np.ndarray, pad: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """(frames, boxes x0 y0 x1 y1) around the lifter's confident keypoints, for the frames where there are enough."""
    kept, boxes = [], []
    for f in frames:
        ok = (pose.conf[f] > 0.3) & np.isfinite(pose.xy_px[f]).all(axis=1)
        if ok.sum() < 6:
            continue
        lo, hi = pose.xy_px[f][ok].min(axis=0), pose.xy_px[f][ok].max(axis=0)
        grow = pad * (hi - lo)
        kept.append(int(f))
        boxes.append([*(lo - grow), *(hi + grow)])
    return np.array(kept, dtype=int), np.array(boxes, dtype=float).reshape(-1, 4)


def covers(body: Body3D, frames: np.ndarray, at_least: float = 0.9) -> bool:
    """Whether a saved result already has (nearly all of) the frames wanted now."""
    return len(frames) > 0 and bool(np.isin(frames, body.frames).mean() >= at_least)


def run(
    video: str | Path,
    pose: PoseTrack,
    frames: np.ndarray,
    out: Path,
    device: str = "auto",
    say: Callable[[str], None] = print,
    focal: float = 0.0,
) -> Body3D:
    """Run the worker on `frames` of `video` and return its joints. The result is left in `out`. `focal` is the
    camera's focal length in pixels (0: the worker's own guess). It sets how far away the joints are; the
    angles hardly depend on it (1.1 degrees at most between 1650 and 1920 pixels, on two lifts)."""
    python, worker = find_python(), find_worker()
    if python is None or worker is None:
        raise Body3DError("the 3D body environment is not installed (see tools/body3d/README.md), "
                          f"or set {PYTHON_ENV} to its python")
    kept, boxes = lifter_boxes(pose, frames)
    if not len(kept):
        raise Body3DError("the lifter was not seen well enough in the lifts to place a box")
    request = out.with_name(out.stem + ".boxes.npz")
    np.savez(request, frames=kept, boxes=boxes)
    cmd = [str(python), str(worker), "--video", str(video), "--boxes", str(request), "--out", str(out),
           "--device", {"directml": "gpu", "cuda": "gpu"}.get(device, device)]
    if focal:
        cmd += ["--focal-px", f"{focal:g}"]
    try:
        code, why = worker_program.run(cmd, "body3d", say)
    except worker_program.WorkerError as e:
        raise Body3DError(f"could not start the 3D body worker: {e}") from e
    request.unlink(missing_ok=True)
    if code == NOT_INSTALLED:
        raise Body3DError(f"the 3D body environment is incomplete: {why or 'see tools/body3d/README.md'}")
    if code != 0 or not out.exists():
        raise Body3DError(f"the 3D body worker failed ({code}): {why or 'no message'}")
    return load(out)


# ----------------------------------------------------------------------------- angles


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def _interior(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    v1, v2 = _unit(a - b), _unit(c - b)
    return np.degrees(np.arccos(np.clip((v1 * v2).sum(-1), -1.0, 1.0)))


def _forward(body: dict[str, np.ndarray], up: np.ndarray) -> np.ndarray:
    """Unit vector per frame pointing the way the lifter faces, horizontal: across the hips, turned a quarter."""
    across = body["r_hip"] - body["l_hip"]
    across = _unit(across - (across * up).sum(-1, keepdims=True) * up)
    fwd = np.cross(up, across)
    toes = (body["l_toe"] - body["l_ankle"]) + (body["r_toe"] - body["r_ankle"])
    ahead = (toes * fwd).sum(-1)
    return fwd if np.nanmedian(ahead) >= 0 else -fwd  # the toes are in front of the ankles


def _lean(lower: np.ndarray, upper: np.ndarray, fwd: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Lean of lower->upper from vertical in the lifter's own fore-aft plane, + forward."""
    v = _unit(upper - lower)
    return np.degrees(np.arctan2((v * fwd).sum(-1), (v * up).sum(-1)))


def angles(body: Body3D, n_frames: int, fps: float) -> dict[str, np.ndarray]:
    """Joint angles per video frame from the 3D joints: NaN where the model was not run.

    Same definitions as `kinematics.JointAngles`. Knee, hip, ankle and shin are the mean of the
    left and right sides; in the lifts analysed here both legs do the same thing while those
    angles are read. `asymmetry` is the mean left-right knee and hip difference, a check on the model.
    Trunk and shin lean are zeroed on the lifter's standing posture when enough of it was seen; the
    amounts taken off are returned as one-element arrays `neutral_torso` and `neutral_shin`.
    """
    full = np.full((n_frames, len(NAMES), 3), np.nan)
    ok = (body.frames >= 0) & (body.frames < n_frames)
    full[body.frames[ok]] = body.joints[ok]
    have = np.isfinite(full).all(axis=(1, 2))
    filled = fill_gaps(full.reshape(n_frames, -1), max_gap=int(0.2 * fps)).reshape(full.shape)
    j = {name: smooth(filled[:, i], fps) for i, name in enumerate(NAMES)}
    up = _unit(body.up)
    fwd = _forward(j, up)
    side = {s: {"knee": _interior(j[f"{s}_hip"], j[f"{s}_knee"], j[f"{s}_ankle"]),
                "hip": _interior(j[f"{s}_shoulder"], j[f"{s}_hip"], j[f"{s}_knee"]),
                "ankle": _interior(j[f"{s}_knee"], j[f"{s}_ankle"], j[f"{s}_toe"]),
                "shin_lean": _lean(j[f"{s}_ankle"], j[f"{s}_knee"], fwd, up)} for s in "lr"}
    out = {name: (side["l"][name] + side["r"][name]) / 2 for name in ("knee", "hip", "ankle", "shin_lean")}
    mid = lambda a, b: (j[a] + j[b]) / 2  # noqa: E731
    out["torso_lean"] = _lean(mid("l_hip", "r_hip"), mid("l_shoulder", "r_shoulder"), fwd, up)
    out["asymmetry"] = (np.abs(side["l"]["knee"] - side["r"]["knee"]) + np.abs(side["l"]["hip"] - side["r"]["hip"])) / 2
    for v in out.values():
        v[~have] = np.nan
    # Leans are measured from how this lifter stands, not from the model's idea of vertical. The model's
    # shoulder and hip joints do not sit one above the other in a person standing straight, and it is
    # least sure of anything along the line of sight, which is where a lifter filmed from behind leans.
    standing = have & (out["knee"] > 170) & (out["hip"] > 160)
    out["neutral_torso"] = out["neutral_shin"] = np.zeros(1)
    if standing.sum() >= STANDING_FRAMES:
        for name in ("torso_lean", "shin_lean"):
            neutral = float(np.median(out[name][standing]))
            out[name] = out[name] - neutral
            out["neutral_" + name.split("_")[0]] = np.array([neutral])
    return out


def merge(flat: JointAngles, body: Body3D, fps: float) -> JointAngles:
    """`flat` with knee, hip, ankle, trunk and shin taken from the 3D joints wherever the model was run.

    The elbow stays as measured in the image: the bar and plates hide the arms from the model more
    than the legs, and its arm angles have not been checked. `side` is kept because the caller still
    uses it to pick the camera-side keypoints.
    """
    solid = angles(body, len(flat.knee), fps)

    def pick(name: str) -> np.ndarray:
        return np.where(np.isfinite(solid[name]), solid[name], getattr(flat, name))

    return JointAngles(knee=pick("knee"), hip=pick("hip"), elbow=flat.elbow, ankle=pick("ankle"),
                       torso_lean=pick("torso_lean"), shin_lean=pick("shin_lean"), side=flat.side)


def progress_to_stderr(line: str) -> None:
    sys.stderr.write(f"\r{line}   ")
    sys.stderr.flush()
