"""Forward kinematics for a saved GEM-X Body Motion result -> joints/vertices as arrays.

    python motion_fk.py [--input out/motion_gpu.pt] [--output out/motion_joints.npz]

Writes camera-frame and world-frame joints (77 SOMA joints), camera-frame vertices,
intrinsics, faces, and the source-video frame index of every normalized 30 Hz sample.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import rocm_shim

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--input", default=str(HERE / "out/motion_gpu.pt"))
ap.add_argument("--output", default=str(HERE / "out/motion_joints.npz"))
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

rocm_shim.install()
from gem.motion.geometry import MotionGeometry  # noqa: E402

d = torch.load(a.input, weights_only=False)
geo = MotionGeometry(str(HERE / "checkpoints/soma"), device=a.device)
out = {}
for key, params in (("cam", d["pred_soma_params_incam"]), ("world", d["pred_soma_params_global"]),
                    ("world_raw", d["raw_predictions"]["pred_soma_params_global"]),
                    ("cam_raw", d["raw_predictions"]["pred_soma_params_incam"])):
    res = geo(params)
    out[f"joints_{key}"] = res["joints"][0].numpy()
    if key == "cam":
        out["verts_cam"] = res["vertices"][0].numpy().astype(np.float32)
src = d["video"]["source"]
t = d["frame_times"][0].numpy()
out["src_frame"] = (src["requested_start"] + (t - t[0])) * src["fps"]
out["K"] = d["conditions"]["K_fullimg"][0].numpy()
out["R_w2c"] = d["camera"]["R_w2c"].numpy()
out["faces"] = geo.faces.numpy()
np.savez(a.output, **out)
for k, v in out.items():
    print(k, v.shape)
jw = out["joints_world"]
print("world extent per axis (head - mean foot), median:", np.round(np.median(jw[:, 7] - (jw[:, 69] + jw[:, 74]) / 2, axis=0), 3))
print("R_w2c[0]:\n", np.round(out["R_w2c"][0], 3))
