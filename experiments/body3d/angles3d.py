"""Joint angles from GEM-X 3D joints, compared with the project's 2D angles.

    python angles3d.py [--pose out/pose_gpu.pt] [--tag pose]

Angle definitions (own geometry, same conventions as oly_coach.kinematics.JointAngles):
  knee  = interior angle hip-knee-ankle            (180 = straight)
  hip   = interior angle shoulder-hip-knee         (180 = straight)
  trunk = lean of hip->shoulder from vertical, + = forward (signed, in the lifter's
          sagittal plane); `trunk_abs` is the unsigned 3D inclination.
"Vertical" for the single-image model is an ASSUMPTION: the camera is held level,
so up = -Y of the camera frame (OpenCV: x right, y down, z forward). A second
estimate, up = normal of a plane fitted to the predicted foot joints over the clip,
is reported to show how much that assumption matters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gem.motion.frontend.joint_sets import SOMA77_JOINT_NAMES

OUT = Path(__file__).resolve().parent / "out"
J = {n: i for i, n in enumerate(SOMA77_JOINT_NAMES)}
SIDES = {"l": "Left", "r": "Right"}


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def interior(a, b, c):
    v1, v2 = unit(a - b), unit(c - b)
    return np.degrees(np.arccos(np.clip((v1 * v2).sum(-1), -1, 1)))


def smooth(x, fps, cutoff=6.0):
    from scipy.signal import butter, filtfilt

    b, a = butter(2, cutoff / (fps / 2))
    return filtfilt(b, a, x, axis=0)


def ground_up(j3d):
    """Up vector from a plane through the foot joints (ankle is excluded: it sits above the sole)."""
    names = [f"{s}{n}" for s in SIDES.values() for n in ("ToeBase", "ToeEnd")]
    pts = np.concatenate([j3d[:, J[n]] for n in names])
    heel_like = np.concatenate([j3d[:, J[f"{s}Foot"]] for s in SIDES.values()])
    c = pts.mean(0)
    _, sv, vt = np.linalg.svd(pts - c)
    n = vt[-1]
    if n[1] > 0:  # camera y is down
        n = -n
    return n, sv, heel_like


def angles(j3d, up):
    out = {}
    pelvis_axis = unit(j3d[:, J["RightLeg"]] - j3d[:, J["LeftLeg"]])  # lifter's left -> right
    fwd = unit(np.cross(up, pelvis_axis))  # right-handed: up x right... sign fixed below
    # In an OpenCV camera frame with up=-y, forward = cross(right, up) is wrong-handed; pick the
    # sign so that the toes are ahead of the ankles.
    toe = j3d[:, J["LeftToeBase"]] - j3d[:, J["LeftFoot"]] + j3d[:, J["RightToeBase"]] - j3d[:, J["RightFoot"]]
    if np.median((toe * fwd).sum(-1)) < 0:
        fwd = -fwd
    for s, S in SIDES.items():
        sh, hip, knee, ank = (j3d[:, J[f"{S}{n}"]] for n in ("Arm", "Leg", "Shin", "Foot"))
        out[f"knee_{s}"] = interior(hip, knee, ank)
        out[f"hip_{s}"] = interior(sh, hip, knee)
        t = unit(sh - hip)
        out[f"trunk_{s}"] = np.degrees(np.arctan2((t * fwd).sum(-1), (t * up).sum(-1)))
        out[f"trunk_abs_{s}"] = np.degrees(np.arccos(np.clip((t * up).sum(-1), -1, 1)))
    # how far the camera is from a pure side view: angle between the optical axis and the pelvis axis
    cam_z = np.array([0.0, 0.0, 1.0])
    horiz = lambda v: unit(v - (v * up).sum(-1, keepdims=True) * up)  # noqa: E731
    cosang = np.abs((horiz(pelvis_axis) * horiz(cam_z[None])).sum(-1))
    out["off_side_on_deg"] = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default=str(OUT / "pose_gpu.pt"))
    ap.add_argument("--tag", default="pose")
    ap.add_argument("--motion", help="motion_joints.npz from motion_fk.py: use GEM-X Body Motion world joints instead")
    ap.add_argument("--raw-world", action="store_true", help="with --motion: joints before contact/IK post-processing")
    a = ap.parse_args()

    meta = json.loads((OUT / "meta.json").read_text())
    fps = meta["fps"]
    a2 = np.load(OUT / "angles2d.npz")
    if a.motion:
        m = np.load(a.motion)
        jw = m["joints_world_raw" if a.raw_world else "joints_world"].astype(float)
        frames = a2["frames"][(a2["frames"] >= np.ceil(m["src_frame"][0])) & (a2["frames"] <= np.floor(m["src_frame"][-1]))]
        # normalized 30 Hz samples -> the project's integer source frames
        j3d = np.stack([[np.interp(frames, m["src_frame"], jw[:, j, c]) for c in range(3)] for j in range(jw.shape[1])])
        j3d = j3d.transpose(2, 0, 1)
        k2d = np.zeros((len(frames), 77, 2))
        up_cam = np.array([0.0, 1.0, 0.0])  # GEM world frame is gravity-aligned, y up
        # What camera tilt does the model imply? Rotation taking world joints onto camera joints.
        jc = m["joints_cam"].astype(float)
        ups = []
        for A, B in zip(jw, jc):
            A0, B0 = A - A.mean(0), B - B.mean(0)
            U, _, Vt = np.linalg.svd(B0.T @ A0)
            R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt  # world -> camera
            ups.append(R @ up_cam)
        ups = np.array(ups)
        mean_up = unit(ups.mean(0))
        print(f"model's gravity 'up' expressed in the camera frame: {np.round(mean_up, 3)} -> camera is "
              f"{np.degrees(np.arccos(np.clip(-mean_up[1], -1, 1))):.1f} deg from level "
              f"(per-frame spread {np.degrees(np.arccos(np.clip(ups @ mean_up, -1, 1))).std():.1f} deg)")
        up_gnd, tilt = up_cam, 0.0
    else:
        d = torch.load(a.pose, weights_only=False)
        frames = np.array([f["frame_id"] for f in d["frames"]])
        j3d = np.stack([f["instances"][0]["joints_camera"].numpy() for f in d["frames"]]).astype(float)
        k2d = np.stack([f["instances"][0]["keypoints_2d"].numpy() for f in d["frames"]]).astype(float)
        up_cam = np.array([0.0, -1.0, 0.0])
        up_gnd, sv, _ = ground_up(j3d)
        tilt = np.degrees(np.arccos(np.clip(up_cam @ up_gnd, -1, 1)))
        print(f"ground-plane up (foot joints) = {np.round(up_gnd, 3)}, {tilt:.1f} deg from camera-up; singular values {np.round(sv, 2)}")
    sel = np.isin(a2["frames"], frames)
    a2 = {k: a2[k][sel] for k in a2.files}

    raw = angles(j3d, up_cam)
    j3s = smooth(j3d, fps)
    sm = angles(j3s, up_cam)
    gnd = angles(j3s, up_gnd)
    assert (a2["frames"] == frames).all()

    ev = meta["events"]
    rows = []
    print(f"\ncamera is ~{np.median(sm['off_side_on_deg']):.0f} deg off side-on (median; range "
          f"{sm['off_side_on_deg'].min():.0f}-{sm['off_side_on_deg'].max():.0f})")
    print(f"\n{'event':14s} {'frame':>5s} | {'knee 2D L/R':>13s} {'knee 3D L/R':>13s} | {'hip 2D L/R':>13s} {'hip 3D L/R':>13s} | "
          f"{'trunk 2D L/R':>13s} {'trunk 3D L/R':>13s} {'trunk 3D gnd':>13s}")
    for name in ("liftoff", "peak_velocity", "catch", "recovery_end"):
        i = int(np.where(frames == ev[name])[0][0])
        f2 = lambda k: f"{a2[k + '_l'][i]:6.1f}/{a2[k + '_r'][i]:6.1f}"  # noqa: E731
        f3 = lambda k, src=sm: f"{src[k + '_l'][i]:6.1f}/{src[k + '_r'][i]:6.1f}"  # noqa: E731
        print(f"{name:14s} {ev[name]:5d} | {f2('knee')} {f3('knee')} | {f2('hip')} {f3('hip')} | {f2('trunk')} {f3('trunk')} {f3('trunk', gnd)}")
        rows.append({"event": name, "frame": ev[name],
                     **{f"{k}_{s}_2d": float(a2[f"{k}_{s}"][i]) for k in ("knee", "hip", "trunk") for s in "lr"},
                     **{f"{k}_{s}_3d": float(sm[f"{k}_{s}"][i]) for k in ("knee", "hip", "trunk") for s in "lr"},
                     **{f"trunk_{s}_3d_ground": float(gnd[f"trunk_{s}"][i]) for s in "lr"}})

    # Jitter: lifter is set and still before liftoff, and standing after recovery.
    def jitter(lo, hi, label):
        m = (frames >= lo) & (frames <= hi)
        print(f"\njitter over frames {lo}-{hi} ({label}, n={m.sum()}): std of frame-to-frame differences / std about mean, deg")
        res = {}
        for k in ("knee_l", "knee_r", "hip_l", "hip_r", "trunk_l", "trunk_r"):
            r3, s3, r2 = raw[k][m], sm[k][m], a2[k][m]
            res[k] = {"3d_raw_diff_std": float(np.std(np.diff(r3))), "3d_raw_std": float(np.std(r3)),
                      "3d_smooth_diff_std": float(np.std(np.diff(s3))), "2d_diff_std": float(np.std(np.diff(r2))),
                      "2d_std": float(np.std(r2))}
            print(f"  {k:8s} 3D raw {np.std(np.diff(r3)):5.2f} / {np.std(r3):5.2f}   3D smoothed {np.std(np.diff(s3)):5.2f}   "
                  f"2D (already smoothed) {np.std(np.diff(r2)):5.2f} / {np.std(r2):5.2f}")
        return res

    jit = {"set_before_liftoff": jitter(int(frames[0]), ev["liftoff"] - 8, "set position, before liftoff"),
           "standing_after_recovery": jitter(ev["recovery_end"], int(frames[-1]), "standing, after recovery")}

    # bone-length consistency (a per-frame model re-estimates the body every frame)
    print("\nbone length over the clip, m (mean +- std):")
    bones = {}
    for S in SIDES.values():
        for a_, b_, nm in ((f"{S}Leg", f"{S}Shin", "thigh"), (f"{S}Shin", f"{S}Foot", "shank")):
            L = np.linalg.norm(j3d[:, J[a_]] - j3d[:, J[b_]], axis=-1)
            bones[f"{S}_{nm}"] = [float(L.mean()), float(L.std())]
            print(f"  {S:5s} {nm:6s} {L.mean():.3f} +- {L.std():.4f}")
    i_end = int(np.where(frames == ev["recovery_end"])[0][0])
    feet = (j3d[i_end, J["LeftToeBase"]] + j3d[i_end, J["RightToeBase"]]) / 2
    print(f"head-top above toes along 'up' at recovery end: {((j3d[i_end, J['HeadEnd']] - feet) @ up_cam):.2f} m "
          f"(project's plate-scaled stature estimate: see analysis.json)")

    np.savez(OUT / f"angles3d_{a.tag}.npz", frames=frames, **{f"raw_{k}": v for k, v in raw.items()},
             **{f"sm_{k}": v for k, v in sm.items()}, **{f"gnd_{k}": v for k, v in gnd.items()}, k2d=k2d)
    (OUT / f"summary_{a.tag}.json").write_text(json.dumps(
        {"events": rows, "jitter": jit, "bones": bones, "ground_up": up_gnd.tolist(), "ground_tilt_deg": float(tilt),
         "off_side_on_deg_median": float(np.median(sm["off_side_on_deg"]))}, indent=1))

    # ---- plot
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = (frames - ev["liftoff"]) / fps
    C2, C3 = "#b3541e", "#1f5fa8"
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    for r, (k, lab) in enumerate((("knee", "knee angle (180 = straight)"), ("hip", "hip angle (180 = straight)"),
                                  ("trunk", "trunk lean from vertical (+ fwd)"))):
        for c, s in enumerate("lr"):
            ax = axes[r, c]
            ax.plot(t, a2[f"{k}_{s}"], color=C2, lw=1.8, label="2D image-plane (current)")
            ax.plot(t, raw[f"{k}_{s}"], color=C3, lw=0.8, alpha=0.45, label="3D raw per-frame")
            ax.plot(t, sm[f"{k}_{s}"], color=C3, lw=1.8, label="3D, 6 Hz low-pass")
            if k == "trunk" and not a.motion:
                ax.plot(t, gnd[f"{k}_{s}"], color=C3, lw=1.2, ls="--", label="3D, ground-plane vertical")
            for name in ("liftoff", "peak_velocity", "catch", "recovery_end"):
                x = (ev[name] - ev["liftoff"]) / fps
                ax.axvline(x, color="0.6", lw=0.8, ls=":")
                if r == 0:
                    ax.text(x, 1.02, name.replace("_", " "), transform=ax.get_xaxis_transform(), fontsize=7, ha="center", color="0.35")
            ax.set_ylabel(f"{lab}, deg" if c == 0 else "")
            ax.set_title(("left" if s == "l" else "right") + " side", fontsize=9, loc="left", pad=14 if r == 0 else 4)
            ax.grid(alpha=0.25)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    axes[2, 0].set_xlabel("time from liftoff, s")
    axes[2, 1].set_xlabel("time from liftoff, s")
    fig.suptitle(f"Rep 1 clean, camera ~{np.median(sm['off_side_on_deg']):.0f} deg off side-on: 2D image-plane vs GEM-X 3D angles ({a.tag})", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"angles_2d_vs_3d_{a.tag}.png", dpi=130)
    print("wrote", OUT / f"angles_2d_vs_3d_{a.tag}.png")


if __name__ == "__main__":
    main()
