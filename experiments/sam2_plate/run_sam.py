"""Stage 2: prompt SAM 2.1 with the detector's plate box on one confident frame and
propagate forward and backward through the whole clip.

Usage: python run_sam.py <key> <tiny|small|base_plus|large> [--device cuda|cpu] [--start A --end B]
                         [--prompt FRAME] [--tag NAME]
Writes out/<key>/sam_<model>[_tag].npz (per-frame mask stats + bit-packed masks) and a prompt check image.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

from common import CKPT, OUT, SCALE

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "sam2"))

MODELS = {
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
    "large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
}


class LazyFrames:
    """Stand-in for SAM 2's preloaded frame tensor: decodes one JPEG at a time, so a
    1700-frame clip does not need ~20 GB of RAM for 1024x1024 float frames."""

    def __init__(self, paths: list[Path], size: int):
        self.paths, self.size = paths, size
        self.mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        img = cv2.cvtColor(cv2.imread(str(self.paths[i])), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return (t - self.mean) / self.std


class PeakRSS(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stop = 0, False

    def run(self):
        p = psutil.Process()
        while not self.stop:
            self.peak = max(self.peak, p.memory_info().rss)
            time.sleep(0.25)


def pick_prompt(det, start: int, end: int) -> int:
    """Highest-scoring near-plate detection in the 3 s before the first rep (bar at rest, fully
    visible); else the best anywhere in range."""
    score = det["plate_score"].copy()
    score[:start], score[end:] = 0, 0
    reps = det["reps"]
    if len(reps):
        lo, hi = max(start, int(reps[0, 0]) - 90), min(end, int(reps[0, 0]))
        if score[lo:hi].max(initial=0) > 0.5:
            return lo + int(np.argmax(score[lo:hi]))
    return int(np.argmax(score))


def mask_stats(m: np.ndarray) -> tuple:
    """(area, cx, cy, bx, by, bw, bh, ex, ey, e_major, e_minor, solidity, n_components, largest_fraction)"""
    area = int(m.sum())
    if area == 0:
        return (0, *[np.nan] * 10, 0.0, 0, 0.0)
    ys, xs = np.nonzero(m)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    frac = st[big, cv2.CC_STAT_AREA] / area
    cnts, _ = cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=len)
    hull = cv2.convexHull(c)
    hull_area = max(cv2.contourArea(hull), 1.0)
    sol = st[big, cv2.CC_STAT_AREA] / hull_area
    ex = ey = ea = eb = np.nan
    if len(c) >= 5:
        (ex, ey), (w, h), _ = cv2.fitEllipse(c)
        ea, eb = max(w, h) / 2, min(w, h) / 2
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    return (area, xs.mean(), ys.mean(), (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0 + 1, y1 - y0 + 1,
            ex, ey, ea, eb, float(sol), n - 1, float(frac))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--prompt", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-autocast", action="store_true")
    ap.add_argument("--det", default="det.npz", help="detector file in out/<key>/ (det_far.npz = far-side plate)")
    args = ap.parse_args()

    out = OUT / args.key
    det = np.load(out / args.det)
    paths = sorted((out / "frames").glob("*.jpg"))
    n_all = len(paths)
    start, end = args.start, args.end or n_all
    paths = paths[start:end]
    n = len(paths)
    prompt = args.prompt if args.prompt is not None else pick_prompt(det, start, end)
    cx, cy = det["plate_xy"][prompt] * SCALE
    w, h = det["plate_wh"][prompt] * SCALE
    box = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)
    print(f"{args.key}/{args.model}: frames {start}..{end} ({n}), prompt frame {prompt}, box {np.round(box, 1)}")

    from sam2.build_sam import build_sam2_video_predictor

    dev = torch.device(args.device)
    watch = PeakRSS()
    watch.start()
    t0 = time.time()
    cfg, ckpt = MODELS[args.model]
    predictor = build_sam2_video_predictor(cfg, str(CKPT / ckpt), device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t_load = time.time() - t0

    # build the inference state around lazily decoded frames
    import sam2.sam2_video_predictor as vp

    first = cv2.imread(str(paths[0]))
    H, W = first.shape[:2]
    orig_loader = vp.load_video_frames
    vp.load_video_frames = lambda **kw: (LazyFrames(paths, kw["image_size"]), H, W)
    use_amp = dev.type == "cuda" and not args.no_autocast
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.autocast("cpu", enabled=False)
    masks = np.zeros((n, H, W), dtype=bool)
    obj_score = np.full(n, np.nan)
    done = np.zeros(n, bool)
    with torch.inference_mode(), ctx:
        state = predictor.init_state(video_path="lazy", offload_video_to_cpu=True, offload_state_to_cpu=True)
        vp.load_video_frames = orig_loader
        _, _, logits = predictor.add_new_points_or_box(state, frame_idx=prompt - start, obj_id=1, box=box)
        t1 = time.time()
        for reverse in (False, True):
            for f, _ids, logits in predictor.propagate_in_video(state, start_frame_idx=prompt - start, reverse=reverse):
                masks[f] = (logits[0, 0] > 0).cpu().numpy()
                done[f] = True
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_run = time.time() - t1
        od = state.get("output_dict") or state["output_dict_per_obj"][0]  # layout differs between SAM 2 versions
        for kind in ("cond_frame_outputs", "non_cond_frame_outputs"):
            for f, o in od[kind].items():
                s = o.get("object_score_logits")
                if s is not None:
                    obj_score[f] = float(s.float().flatten()[0])
    watch.stop = True
    n_proc = n + 1  # the prompt frame is processed in both directions
    perf = {
        "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "autocast_bf16": use_amp, "model": args.model, "frames": n, "frame_size": [W, H],
        "load_s": round(t_load, 2), "track_s": round(t_run, 1), "fps": round(n_proc / t_run, 2),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if dev.type == "cuda" else None,
        "peak_rss_gb": round(watch.peak / 2**30, 2), "prompt_frame": int(prompt), "start": start, "end": end,
        "all_frames_done": bool(done.all()),
    }
    print(json.dumps(perf))

    stats = np.array([mask_stats(m) for m in masks], dtype=float)
    name = f"sam_{args.model}{('_' + args.tag) if args.tag else ''}"
    np.savez_compressed(out / f"{name}.npz", stats=stats, obj_score=obj_score, packed=np.packbits(masks, axis=-1),
                        shape=np.array(masks.shape), start=start, prompt=prompt, box=box, perf=json.dumps(perf))

    # prompt sanity image: box (yellow), resulting mask (green), detector centre (red)
    img = cv2.imread(str(paths[prompt - start]))
    cn, _ = cv2.findContours(masks[prompt - start].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cn, -1, (0, 255, 0), 2)
    cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 255), 2)
    cv2.circle(img, (int(cx), int(cy)), 4, (0, 0, 255), -1)
    cv2.imwrite(str(out / f"prompt_{name}.jpg"), img)


if __name__ == "__main__":
    main()
