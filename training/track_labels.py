"""Label the lifted bar's plates through a whole clip from one hand-drawn box per plate, with SAM 2.

    python training/track_labels.py prompts.json --videos path/to/videos --sam path/to/sam2 --checkpoint sam2.1_hiera_base_plus.pt

Zero-shot labels fail where the plate detector does (dark plates, side-on views), so for clips
from other gyms a person draws a box round each plate of the bar in one frame, and SAM 2.1
follows it through the clip. prompts.json maps a clip's file name to its plates:

    {"clip.mp4": {"plates": [{"id": "near", "frame": 60, "box": [534, 18, 888, 390]}], "end": 900}}

Boxes are in pixels of the frame scaled to 960 on its long side. `start`, `end` and `step` limit and
thin the frames. Needs a clone of github.com/facebookresearch/sam2 and one of its checkpoints.

Writes <out>/<clip stem>.npz: `frames`, and per plate `<id>_box` (x0, y0, x1, y1 at the 960 scale,
NaN where not seen) and `<id>_ok`, which is false where the outline is not a whole plate of the size
the neighbouring frames show (half hidden, or lost). build_labels.py turns these into training labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

LONG_SIDE = 960
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def read_clip(path: Path, start: int, end: int | None, step: int) -> tuple[list[int], list[np.ndarray]]:
    cap, idx, out, i = cv2.VideoCapture(str(path)), [], [], 0
    while (end is None or i < end) and cap.grab():
        if i >= start and (i - start) % step == 0:
            ok, f = cap.retrieve()
            if ok:
                s = LONG_SIDE / max(f.shape[:2])
                idx.append(i)
                out.append(cv2.resize(f, (round(f.shape[1] * s), round(f.shape[0] * s)), interpolation=cv2.INTER_AREA))
        i += 1
    cap.release()
    return idx, out


class Frames:
    """What SAM 2 expects of a loaded video, converted one frame at a time to spare memory."""

    def __init__(self, images: list[np.ndarray], size: int):
        self.images, self.size = images, size
        self.mean, self.std = (torch.tensor(v)[:, None, None] for v in (MEAN, STD))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> torch.Tensor:
        img = cv2.resize(cv2.cvtColor(self.images[i], cv2.COLOR_BGR2RGB), (self.size, self.size))
        return (torch.from_numpy(img).permute(2, 0, 1).float() / 255 - self.mean) / self.std


def plate_box(mask: np.ndarray) -> np.ndarray:
    """Bounding box of the plate in a mask that usually has the bar's sleeve stuck to it.

    A plate is tall wherever it is wide enough to matter; a sleeve or a length of bar is thin from top
    to bottom. Opening with an upright line a quarter of the mask's height removes the second only,
    and does not eat an edge-on plate the way a round one would.
    """
    ys = np.flatnonzero(mask.any(1))
    if len(ys) < 8:
        return np.full(4, np.nan)
    k = max(3, int(0.25 * (ys[-1] - ys[0] + 1)))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, 1), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return np.full(4, np.nan)
    x, y, w, h, _ = st[1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))]
    return np.array([x, y, x + w, y + h], float)


def whole(boxes: np.ndarray, half: int = 12, tol: float = 0.12) -> np.ndarray:
    """Frames whose box height is what the best-seen neighbouring frames say it should be."""
    h = boxes[:, 3] - boxes[:, 1]
    ok = np.zeros(len(h), bool)
    for i in np.flatnonzero(np.isfinite(h)):
        near = h[max(0, i - half): i + half + 1]
        ref = np.percentile(near[np.isfinite(near)], 75)  # occlusion only ever makes a plate look smaller
        ok[i] = abs(h[i] / ref - 1) < tol
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("--videos", required=True)
    ap.add_argument("--sam", required=True, help="clone of the sam2 repository")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_b+.yaml")
    ap.add_argument("--out", default="data/tracks")
    ap.add_argument("--only", nargs="*", help="clip names to do; default all that have no output yet")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.sam).resolve()))
    import sam2.sam2_video_predictor as vp
    from sam2.build_sam import build_sam2_video_predictor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = build_sam2_video_predictor(args.config, str(Path(args.checkpoint).resolve()), device=torch.device(dev))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, clip in json.loads(Path(args.prompts).read_text(encoding="utf-8")).items():
        dst = out / (Path(name).stem + ".npz")
        if (name not in args.only) if args.only else dst.exists():
            continue
        frames, images = read_clip(Path(args.videos) / name, clip.get("start", 0), clip.get("end"), clip.get("step", 1))
        h, w = images[0].shape[:2]
        ready = Frames(images, predictor.image_size), h, w
        load, vp.load_video_frames = vp.load_video_frames, lambda _ready=ready, **_: _ready
        result: dict[str, np.ndarray] = {"frames": np.array(frames)}
        with torch.inference_mode(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            state = predictor.init_state(video_path="", offload_video_to_cpu=True, offload_state_to_cpu=True)
            vp.load_video_frames = load
            for at in sorted({p["frame"] for p in clip["plates"]}):  # plates drawn in the same frame go together
                group = [p for p in clip["plates"] if p["frame"] == at]
                t0 = int(np.argmin(np.abs(np.array(frames) - at)))
                predictor.reset_state(state)
                for p in group:
                    predictor.add_new_points_or_box(state, frame_idx=t0, obj_id=p["id"], box=np.array(p["box"], np.float32))
                boxes = {p["id"]: np.full((len(frames), 4), np.nan) for p in group}
                for reverse in (False, True):
                    for t, ids, logits in predictor.propagate_in_video(state, start_frame_idx=t0, reverse=reverse):
                        for k, i in enumerate(ids):
                            boxes[i][t] = plate_box((logits[k, 0] > 0).cpu().numpy())
                for i, b in boxes.items():
                    result[f"{i}_box"], result[f"{i}_ok"] = b, whole(b)
        np.savez_compressed(dst, **result)  # ty: ignore[invalid-argument-type]
        seen = ", ".join(f"{p['id']} {result[p['id'] + '_ok'].mean():.0%}" for p in clip["plates"])
        print(f"{name}: {len(frames)} frames, whole plate in {seen}", flush=True)


if __name__ == "__main__":
    main()
