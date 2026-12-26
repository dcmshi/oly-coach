"""Load time / per-frame time / memory for GEM-X Body Pose on this machine.

    python bench_pose.py --device cuda|cpu [--n 20]

Uses the frames and boxes prepared by prep_2d.py. Reports load time and the
median per-frame time of predictor.predict (crop + DINOv3-H+ backbone + head + SOMA).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

import rocm_shim

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--amp", action="store_true", help="bf16/fp16 autocast around predict (speed test only)")
a = ap.parse_args()

rocm_shim.install()
from gem.inference.pose import load_predictor  # noqa: E402

meta = json.loads((OUT / "meta.json").read_text())
boxes = json.loads((OUT / "boxes.json").read_text())["frames"]
K = torch.tensor(json.loads((OUT / "intrinsics.json").read_text())["intrinsics"], dtype=torch.float32)

t = time.time()
predictor, _ = load_predictor(
    str(HERE / "checkpoints/gemx/body_s240000.ckpt"), task="body", release="body",
    soma_assets=str(HERE / "checkpoints/soma"), device=a.device, hand_mirror=None,
)
print(f"load {time.time() - t:.1f}s")

cap = cv2.VideoCapture(meta["video"])
cap.set(cv2.CAP_PROP_POS_FRAMES, meta["f0"])
times = []
for i in range(a.n):
    ok, bgr = cap.read()
    box = torch.tensor([boxes[str(meta["f0"] + i)]["instances"][0]["bbox"]], dtype=torch.float32)
    t = time.time()
    with torch.autocast(device_type="cuda" if a.device == "cuda" else "cpu", enabled=a.amp):
        pred = predictor.predict(bgr, box, K)
    if a.device == "cuda":
        torch.cuda.synchronize()
    times.append(time.time() - t)
    print(f"frame {i}: {times[-1]:.2f}s", flush=True)
ts = np.array(times)
print(f"first {ts[0]:.2f}s  median(rest) {np.median(ts[1:]):.3f}s  min {ts[1:].min():.3f}s  max {ts[1:].max():.3f}s")
if a.device == "cuda":
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB (reserved {torch.cuda.max_memory_reserved() / 2**30:.2f})")
m = psutil.Process().memory_info()
print(f"peak RSS {getattr(m, 'peak_wset', m.rss) / 2**30:.2f} GiB")
