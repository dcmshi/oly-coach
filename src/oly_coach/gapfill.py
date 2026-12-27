"""Optional pass: follow each plate through the frames where the plate detector lost it.

The detector looks at one frame at a time, so a plate that is blurred in the pull or half
hidden at the catch is missed, and the bar is then placed from the wrists. This pass hands a
confident detection of each plate to a video segmentation model (SAM 2.1), which follows that
one object through the clip, and uses the centre of what it found on the frames no plate was
detected in.

The model needs PyTorch, so it lives in its own environment under `tools/gapfill` and is run
as a separate program. Nothing here imports it. What it returns is not trusted as it stands:
see `fill` for the checks each frame has to pass.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import worker as worker_program
from .types import BarTrack

PYTHON_ENV = "OLY_COACH_GAPFILL_PYTHON"
NOT_INSTALLED = 3  # worker's exit code when its environment or weights are missing
FILLED_CONF = 0.6  # above the 0.5 that counts as "plate seen", below what the detector gives a clear plate
MIN_FRAMES = 5  # frames with no plate at all, below which there is nothing worth filling
PAD_S = 1.0  # seconds followed either side of the frames that need filling
MIN_SHARED = 10  # frames both the detector and the model saw the plate in, needed to compare them
MAX_DISAGREEMENT = 0.25  # plate radii: typical distance between the two where both saw it, above which the model is not used
MAX_APART = 1.0  # plate radii the model's centre may ever sit from the detector's: more is another object
AREA_RANGE = (0.6, 1.5)  # a filled frame's mask area, as a fraction of its area where the detector agreed
SOLIDITY_DROP = 0.06  # how far a frame's solidity (mask area over its convex hull's) may fall below the track's own
MAX_BREAK = 0.6  # plate radii per frame a filled position may be from the nearest detection within three frames


class GapFillError(RuntimeError):
    pass


@dataclass
class Request:
    """What the worker is asked to follow: one row per plate track that needs it."""

    plates: list[int]  # index of each row's plate track
    frames: np.ndarray  # (K,) frame the box is on
    boxes: np.ndarray  # (K, 4) x0 y0 x1 y1 in pixels
    spans: np.ndarray  # (K, 2) first and last frame to follow it over


@dataclass
class Followed:
    """The worker's answer: one row per frame and object it had a mask for."""

    frame: np.ndarray  # (M,)
    object: np.ndarray  # (M,) row of the request
    centre: np.ndarray  # (M, 2) centre of the plate's disc, pixels
    area: np.ndarray  # (M,) pixels squared
    solidity: np.ndarray  # (M,)
    score: np.ndarray  # (M,) the model's own confidence that the object is there, > 0 = yes
    model: str = ""


@dataclass
class Outcome:
    """What `fill` did, for the report."""

    filled: np.ndarray  # (N,) frames that had no plate before and have one now
    wanted: int = 0  # frames that had no plate
    refused: list[str] = field(default_factory=list)  # why a plate's model track was not used at all
    model: str = ""

    def note(self) -> str:
        n = int(self.filled.sum())
        text = (f"Plate gap filling ({self.model or 'SAM 2.1'}): no plate was detected in {self.wanted} frames; "
                f"{n} of them now take the bar position from the plate as followed by a video segmentation model, "
                "where it passed checks on size, shape and agreement with the detector. The rest still follow the wrists.")
        return text + "".join(f" {r}" for r in self.refused)


def _repo() -> Path:
    return Path(__file__).resolve().parents[2]


def find_python() -> Path | None:
    """The environment's interpreter: $OLY_COACH_GAPFILL_PYTHON, else the one install.py makes."""
    named = os.environ.get(PYTHON_ENV)
    if named:
        return Path(named) if Path(named).exists() else None
    for root in (Path.cwd(), _repo()):
        for rel in ("tools/gapfill/.venv/Scripts/python.exe", "tools/gapfill/.venv/bin/python"):
            if (root / rel).exists():
                return root / rel
    return None


def find_worker() -> Path | None:
    for root in (Path.cwd(), _repo()):
        if (root / "tools" / "gapfill" / "worker.py").exists():
            return root / "tools" / "gapfill" / "worker.py"
    return None


def unseen(plates: list[BarTrack]) -> np.ndarray:
    """(N,) frames in which no plate was detected: the ones the bar is placed from the wrists in."""
    return ~np.any([pl.conf > 0.5 for pl in plates], axis=0)


def best_frame(plate: BarTrack) -> int | None:
    """The detection to show the model: confident, slow-moving (so not blurred) and with detections either side."""
    seen = (plate.conf > 0.5) & np.isfinite(plate.xy_px).all(axis=1) & np.isfinite(plate.radius_px)
    if not seen.any():
        return None
    r = float(np.median(plate.radius_px[seen]))
    step = np.full(len(plate), np.inf)
    step[1:-1] = np.linalg.norm(plate.xy_px[2:] - plate.xy_px[:-2], axis=1) / 2
    settled = seen.copy()
    for shift in (1, 2, 3):
        settled[shift:] &= seen[:-shift]
        settled[:-shift] &= seen[shift:]
        settled[:shift] = settled[-shift:] = False
    pool = settled & np.isfinite(step)
    if not pool.any():
        return int(np.argmax(np.where(seen, plate.conf, -1.0)))
    return int(np.argmax(np.where(pool, plate.conf - 0.5 * step / r, -np.inf)))


def box(plate: BarTrack, t: int, pad: float = 0.08) -> np.ndarray:
    """x0 y0 x1 y1 around the plate at frame t: its ellipse, upright, a little larger."""
    x, y = plate.xy_px[t]
    r = float(plate.radius_px[t])
    squash = float(plate.aspect[t]) if plate.aspect is not None and np.isfinite(plate.aspect[t]) else 1.0
    half_w, half_h = r * float(np.clip(squash, 0.3, 1.0)) * (1 + pad), r * (1 + pad)
    return np.array([x - half_w, y - half_h, x + half_w, y + half_h])


def request(plates: list[BarTrack], fps: float) -> Request | None:
    """What to ask for, or None when the detector left nothing worth filling."""
    need = np.flatnonzero(unseen(plates))
    if len(need) < MIN_FRAMES:
        return None
    n, pad = len(plates[0]), round(PAD_S * fps)
    rows, frames, boxes, spans = [], [], [], []
    for i, plate in enumerate(plates):
        t = best_frame(plate)
        if t is None:
            continue
        rows.append(i)
        frames.append(t)
        boxes.append(box(plate, t))
        spans.append([max(0, min(int(need[0]) - pad, t)), min(n - 1, max(int(need[-1]) + pad, t))])
    if not rows:
        return None
    return Request(rows, np.array(frames, dtype=int), np.array(boxes, dtype=float), np.array(spans, dtype=int))


def load(path: str | Path) -> tuple[Followed, np.ndarray, np.ndarray, np.ndarray]:
    """A saved answer and the request (frames, boxes, spans) it answers."""
    with np.load(path) as z:
        got = Followed(z["frame"].astype(int), z["object"].astype(int), z["centre"].astype(float), z["area"].astype(float),
                       z["solidity"].astype(float), z["score"].astype(float), str(z["model"]) if "model" in z else "")
        if not (len(got.frame) == len(got.object) == len(got.centre) == len(got.area) == len(got.solidity) == len(got.score)):
            raise GapFillError(f"{path}: arrays of different lengths")
        return got, z["asked_frames"].astype(int), z["asked_boxes"].astype(float), z["asked_spans"].astype(int)


def answers(path: Path, ask: Request) -> Followed | None:
    """The saved answer in `path` if it is to this same request."""
    if not path.exists():
        return None
    try:
        got, frames, boxes, spans = load(path)
    except (GapFillError, KeyError, ValueError, OSError):
        return None
    same = (frames.shape == ask.frames.shape and np.array_equal(frames, ask.frames) and np.array_equal(spans, ask.spans)
            and np.allclose(boxes, ask.boxes, atol=0.5))
    return got if same else None


def run(video: str | Path, ask: Request, out: Path, device: str = "auto", say: Callable[[str], None] = print) -> Followed:
    """Run the worker on `ask` and return what it followed. The result, with the request, is left in `out`."""
    python, worker = find_python(), find_worker()
    if python is None or worker is None:
        raise GapFillError(f"the gap-filling environment is not installed (see tools/gapfill/README.md), or set {PYTHON_ENV} to its python")
    asked = out.with_name(out.stem + ".request.npz")
    np.savez(asked, frames=ask.frames, boxes=ask.boxes, spans=ask.spans)
    raw = out.with_name(out.stem + ".raw.npz")
    cmd = [str(python), str(worker), "--video", str(video), "--request", str(asked), "--out", str(raw),
           "--device", {"directml": "gpu", "cuda": "gpu"}.get(device, device)]
    try:
        code, why = worker_program.run(cmd, "gapfill", say)
    except worker_program.WorkerError as e:
        raise GapFillError(f"could not start the gap-filling worker: {e}") from e
    finally:
        asked.unlink(missing_ok=True)
    if code == NOT_INSTALLED:
        raise GapFillError(f"the gap-filling environment is incomplete: {why or 'see tools/gapfill/README.md'}")
    if code != 0 or not raw.exists():
        raise GapFillError(f"the gap-filling worker failed ({code}): {why or 'no message'}")
    try:
        with np.load(raw) as z:
            arrays = {k: z[k] for k in ("frame", "object", "centre", "area", "solidity", "score")}
            arrays["model"] = z["model"] if "model" in z else np.array("")
    except (KeyError, ValueError, OSError) as e:
        raise GapFillError(f"the gap-filling worker's result could not be read: {e}") from e
    finally:
        raw.unlink(missing_ok=True)
    np.savez_compressed(out, asked_frames=ask.frames, asked_boxes=ask.boxes, asked_spans=ask.spans, **arrays)
    return load(out)[0]


def _local_median(at: np.ndarray, values: np.ndarray, half: int) -> np.ndarray:
    """For each sample, the median of the samples within `half` frames of it. `at` is sorted."""
    lo, hi = np.searchsorted(at, at - half, "left"), np.searchsorted(at, at + half, "right")
    return np.array([np.median(values[a:b], axis=0) for a, b in zip(lo, hi)])


def _fill_one(plate: BarTrack, got: Followed, row: int, need: np.ndarray, fps: float) -> tuple[BarTrack, np.ndarray, str]:
    """One plate track with the model's frames added where `need` says. Returns it, the frames added, and why not if none."""
    n = len(plate)
    nothing = np.zeros(n, dtype=bool)
    mine = (got.object == row) & (got.frame >= 0) & (got.frame < n) & np.isfinite(got.centre).all(axis=1)
    centre, area = np.full((n, 2), np.nan), np.full(n, np.nan)
    solid, score = np.full(n, np.nan), np.full(n, np.nan)
    f = got.frame[mine]
    centre[f], area[f], solid[f], score[f] = got.centre[mine], got.area[mine], got.solidity[mine], got.score[mine]
    seen = (plate.conf > 0.5) & np.isfinite(plate.xy_px).all(axis=1)
    both = np.flatnonzero(seen & np.isfinite(centre).all(axis=1))
    if len(both) < MIN_SHARED:
        return plate, nothing, "the model lost the plate almost at once"
    r = float(np.median(plate.radius_px[seen]))
    # The detector marks the hub; the model's centre is the middle of the plate's visible outline, which
    # from off side-on sits to one side of it. The difference drifts slowly as the bar travels.
    apart = centre[both] - plate.xy_px[both]
    drift = _local_median(both, apart, half=max(3, round(0.5 * fps)))
    off = float(np.median(np.linalg.norm(apart - drift, axis=1))) / r
    if off > MAX_DISAGREEMENT:
        return plate, nothing, f"the model and the detector disagreed about where the plate was (by {off:.2f} plate radii)"
    # Something that stays put while the plate moves also keeps a smoothly changing distance from it.
    away = float(np.max(np.linalg.norm(drift, axis=1))) / r
    if away > MAX_APART:
        return plate, nothing, f"the model was following something else (up to {away:.1f} plate radii from the plate)"
    everywhere = np.column_stack([np.interp(np.arange(n), both, drift[:, k]) for k in (0, 1)])
    # Judged against this track where the detector agreed with it, not against fixed numbers: a mask
    # started on a blurred frame is a little smaller and less convex all the way through, and still right.
    typical, filled_in = float(np.median(area[both])), float(np.median(solid[both]))
    good = (need & np.isfinite(centre).all(axis=1) & (score > 0) & (solid >= filled_in - SOLIDITY_DROP)
            & (area >= AREA_RANGE[0] * typical) & (area <= AREA_RANGE[1] * typical))
    xy, conf, radius = plate.xy_px.copy(), plate.conf.copy(), plate.radius_px.copy()
    xy[good] = centre[good] - everywhere[good]
    # A filled frame must not break from the plate's own path: where it has detections close by in
    # time, it has to continue them.
    known = np.flatnonzero(seen)
    for t in np.flatnonzero(good):
        near = known[(known >= t - 3) & (known <= t + 3)]
        beside = near[np.argmin(np.abs(near - t))] if len(near) else t
        if len(near) and np.linalg.norm(plate.xy_px[beside] - xy[t]) / abs(beside - t) > MAX_BREAK * r:
            good[t] = False
            xy[t] = plate.xy_px[t]
    conf[good] = FILLED_CONF
    radius[good] = np.interp(np.flatnonzero(good), known, plate.radius_px[known])
    return BarTrack(xy, radius, conf, plate.aspect, shaft_px=plate.shaft_px), good, ""


def fill(plates: list[BarTrack], ask: Request, got: Followed, fps: float) -> tuple[list[BarTrack], Outcome]:
    """The plate tracks with the model's positions written into frames where no plate was detected.

    A model track is used only if it agrees with the detector where both saw the plate, since
    that is the only evidence it stayed on the right object. Within it, a frame is used only if
    the model says the object is there, the mask is about the size it was where the detector
    agreed, it is a filled convex shape (a half-hidden plate is neither, and its centre is not
    the plate's), and it continues the detections next to it. Everything else is left as it was.
    """
    need = unseen(plates)
    out, filled = list(plates), np.zeros(len(need), dtype=bool)
    outcome = Outcome(filled, int(need.sum()), model=got.model)
    for row, i in enumerate(ask.plates):
        out[i], added, why = _fill_one(plates[i], got, row, need, fps)
        filled |= added
        if why:
            outcome.refused.append(f"Plate {i + 1} was left as it was: {why}.")
    return out, outcome
