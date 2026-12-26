"""Overlay the predicted mesh + 3D skeleton (reprojected by the model) on source frames.

    python render_overlay.py [--pose out/pose_gpu.pt] [--frames 263 275 284 290 296 313]

Left panel: source crop. Middle: mesh (painter's-order translucent triangles).
Right: GEM-X skeleton (blue) and the project's RTMPose keypoints (orange dots) for comparison.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gem.motion.frontend.joint_sets import SOMA77_JOINT_NAMES

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ROOT = HERE.parents[1]
J = {n: i for i, n in enumerate(SOMA77_JOINT_NAMES)}
BONES = [("Hips", "Spine1"), ("Spine1", "Spine2"), ("Spine2", "Chest"), ("Chest", "Neck1"), ("Neck1", "Head"), ("Head", "HeadEnd")]
for S in ("Left", "Right"):
    BONES += [("Chest", f"{S}Shoulder"), (f"{S}Shoulder", f"{S}Arm"), (f"{S}Arm", f"{S}ForeArm"), (f"{S}ForeArm", f"{S}Hand"),
              ("Hips", f"{S}Leg"), (f"{S}Leg", f"{S}Shin"), (f"{S}Shin", f"{S}Foot"), (f"{S}Foot", f"{S}ToeBase"), (f"{S}ToeBase", f"{S}ToeEnd")]

ap = argparse.ArgumentParser()
ap.add_argument("--pose", default=str(OUT / "pose_gpu.pt"))
ap.add_argument("--frames", type=int, nargs="+", default=[263, 272, 278, 284, 290, 296, 313])
ap.add_argument("--tag", default="pose")
ap.add_argument("--motion", help="motion_joints.npz: overlay the Body Motion camera-frame result (nearest 30 Hz sample)")
a = ap.parse_args()

meta = json.loads((OUT / "meta.json").read_text())
if a.motion:
    m = np.load(a.motion)
    faces = m["faces"].astype(int)
    boxes = {int(k): v["instances"][0]["bbox"] for k, v in json.loads((OUT / "boxes.json").read_text())["frames"].items()}
    by_frame = {}
    for fid in a.frames:
        i = int(np.argmin(np.abs(m["src_frame"] - fid)))
        uvj = m["joints_cam"][i] @ m["K"][i].T
        by_frame[fid] = {"instances": [{"intrinsics": torch.tensor(m["K"][i]), "vertices_camera": torch.tensor(m["verts_cam"][i]),
                                        "keypoints_2d": torch.tensor(uvj[:, :2] / uvj[:, 2:3]), "bbox": torch.tensor(boxes[fid])}]}
else:
    d = torch.load(a.pose, weights_only=False)
    faces = d["topology"]["body"].numpy().astype(int)
    by_frame = {f["frame_id"]: f for f in d["frames"]}
z = np.load(ROOT / "runs/w1d2/PXL_20251017_005210921.TS/tracks.npz")
cap = cv2.VideoCapture(meta["video"])
tiles = []
for fid in a.frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
    ok, img = cap.read()
    fr = by_frame[fid]
    inst = fr["instances"][0]
    K = inst["intrinsics"].numpy()
    V = inst["vertices_camera"].numpy()
    uv = (V @ K.T)
    uv = uv[:, :2] / uv[:, 2:3]
    # mesh: far-to-near translucent triangles shaded by normal
    tri = V[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    shade = 0.35 + 0.65 * np.abs(n[:, 2])
    order = np.argsort(-tri[:, :, 2].mean(1))
    layer = img.copy()
    for t in order:
        c = shade[t]
        cv2.fillConvexPoly(layer, np.round(uv[faces[t]]).astype(np.int32), (int(235 * c), int(170 * c), int(60 * c)), lineType=cv2.LINE_AA)
    mesh = cv2.addWeighted(layer, 0.65, img, 0.35, 0)
    sk = img.copy()
    k2 = inst["keypoints_2d"].numpy()
    for p, q in BONES:
        left = "Left" in p + q
        cv2.line(sk, tuple(np.round(k2[J[p]]).astype(int)), tuple(np.round(k2[J[q]]).astype(int)),
                 (255, 120, 20) if not left else (255, 220, 60), 5, cv2.LINE_AA)
    for (x, y), c in zip(z["pose_xy"][fid], z["pose_conf"][fid]):
        if c > 0.3:
            cv2.circle(sk, (int(x), int(y)), 8, (0, 120, 255), -1, cv2.LINE_AA)
            cv2.circle(sk, (int(x), int(y)), 8, (255, 255, 255), 2, cv2.LINE_AA)
    cx, cy, s = inst["bbox"].numpy()
    s *= 1.15
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(img.shape[1], cx + s / 2)), int(min(img.shape[0], cy + s / 2))
    row = []
    for im in (img, mesh, sk):
        c = im[y0:y1, x0:x1]
        c = cv2.resize(c, (int(c.shape[1] * 640 / c.shape[0]), 640))
        row.append(c)
    w = min(r.shape[1] for r in row)
    row = np.hstack([r[:, :w] for r in row])
    name = next((k for k, v in meta["events"].items() if v == fid), "")
    cv2.putText(row, f"frame {fid} {name}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(row, f"frame {fid} {name}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    p = OUT / f"overlay_{a.tag}_{fid}.jpg"
    cv2.imwrite(str(p), row, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", p)
