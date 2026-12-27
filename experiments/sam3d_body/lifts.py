"""Run SAM 3D Body on lifts that already have a GEM-X result and compare the two.

    uv run --no-sync python experiments/sam3d_body/lifts.py --clip NAME VIDEO RUN_DIR [--clip ...]

RUN_DIR is a finished `oly-coach analyze --body3d` folder (tracks.npz, analysis.json, body3d.npz);
it is only read. SAM 3D Body's joints and the plots go to experiments/sam3d_body/out/NAME.*. There
is no ground truth here, so this reports consistency: how far the models are apart, how steady each
is from frame to frame, how well each one's joints land on the 2D keypoints when projected, and the
trunk lean each gives next to one read from foreshortening in the image (see `foreshortened_lean`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from oly_coach import body3d, video  # noqa: E402
from oly_coach.kinematics import facing_direction, joint_angles  # noqa: E402
from oly_coach.signal import fill_gaps, smooth  # noqa: E402
from oly_coach.types import KP, PoseTrack  # noqa: E402

BONES = {"thigh": ("hip", "knee"), "shank": ("knee", "ankle")}
ON_IMAGE = [f"{s}_{j}" for j in ("shoulder", "hip", "knee", "ankle") for s in "lr"]


def foreshortened_lean(pose: PoseTrack, fps: float, standing: np.ndarray) -> np.ndarray:
    """Trunk lean from how much shorter the hip-to-shoulder height is in the image than when standing.

    With a level camera the vertical is in the image plane whichever way the lifter faces, so the
    vertical extent of the trunk is its length times the cosine of its lean. Unsigned, blind to small
    leans, and thrown off by a lifter who moves towards the lens or rounds the back.
    """
    y = {}
    for j in ("shoulder", "hip"):
        both = np.stack([np.where(pose.conf[:, KP[f"{s}_{j}"]] > 0.3, pose.xy_px[:, KP[f"{s}_{j}"], 1], np.nan) for s in "lr"], axis=1)
        y[j] = smooth(fill_gaps(both, max_gap=int(0.2 * fps)), fps).mean(axis=1)
    extent = y["hip"] - y["shoulder"]
    return np.degrees(np.arccos(np.clip(extent / np.nanmedian(extent[standing]), -1, 1)))


def side_mean(body: body3d.Body3D, *joints: str) -> np.ndarray:
    return np.mean([body3d._interior(*(body.point(f"{s}_{j}") for j in joints)) for s in "lr"], axis=0)


def steadiness(body: body3d.Body3D, a: dict[str, np.ndarray]) -> dict[str, float]:
    """Raw angles against their smoothed course, one-frame steps, and how constant the bones are."""
    out: dict[str, float] = {}
    ahead = np.diff(body.frames) == 1
    for name, joints in (("knee", ("hip", "knee", "ankle")), ("hip", ("shoulder", "hip", "knee"))):
        raw = side_mean(body, *joints)
        off = raw - a[name][body.frames]
        out[f"{name}_jitter"], out[f"{name}_worst_off"] = float(np.nanstd(off)), float(np.nanmax(np.abs(off)))
        out[f"{name}_off_over_10"] = int((np.abs(off) > 10).sum())
        out[f"{name}_worst_step"] = float(np.abs(np.diff(raw))[ahead].max())
    for bone, (p, q) in BONES.items():
        length = np.concatenate([np.linalg.norm(body.point(f"{s}_{p}") - body.point(f"{s}_{q}"), axis=1) for s in "lr"])
        out[f"{bone}_cm"], out[f"{bone}_sd_cm"] = 100 * float(length.mean()), 100 * float(length.std())
    out["asymmetry"] = float(np.nanmean(a["asymmetry"]))
    return out


def on_image(path: Path, body: body3d.Body3D, pose: PoseTrack, size: tuple[int, int]) -> dict[str, float]:
    """Median distance between projected 3D joints and the 2D keypoints, in % of the lifter's height in the image."""
    with np.load(path) as z:
        focal = float(z["focal_px"])
    out = {}
    tall = np.nanpercentile([np.nanmax(xy[c > 0.3, 1]) - np.nanmin(xy[c > 0.3, 1]) for xy, c in zip(pose.xy_px[body.frames], pose.conf[body.frames])], 95)
    for j in ("shoulder", "hip", "knee", "ankle"):
        d = []
        for s in "lr":
            p = body.point(f"{s}_{j}")
            uv = p[:, :2] / p[:, 2:] * focal + np.array(size) / 2
            seen = pose.conf[body.frames, KP[f"{s}_{j}"]] > 0.5
            d.append(np.linalg.norm(uv - pose.xy_px[body.frames, KP[f"{s}_{j}"]], axis=1)[seen])
        out[j] = 100 * float(np.median(np.concatenate(d))) / float(tall)
    return out


def compare(name: str, src: Path, run: Path, python: Path, device: str) -> None:
    meta = video.probe(src)
    with np.load(run / "tracks.npz", allow_pickle=True) as z:
        pose = PoseTrack(z["pose_xy"], z["pose_conf"])
    info = json.loads((run / "analysis.json").read_text(encoding="utf-8"))
    n, fps = len(pose.conf), meta.fps
    gem = body3d.load(run / "body3d.npz")
    saved = HERE / "out" / f"{name}.npz"
    if not (saved.exists() and body3d.covers(body3d.load(saved), gem.frames)):
        body3d.find_worker, body3d.find_python = (lambda: HERE / "worker.py"), (lambda: python)
        body3d.run(src, pose, gem.frames, saved, device, body3d.progress_to_stderr)
        sys.stderr.write("\n")
    sam = body3d.load(saved)
    a = {"GEM-X": body3d.angles(gem, n, fps), "SAM 3D": body3d.angles(sam, n, fps)}
    bodies = {"GEM-X": gem, "SAM 3D": sam}
    flat = joint_angles(pose, fps, facing_direction(pose), pose.side())
    standing = np.isfinite(a["SAM 3D"]["knee"]) & (a["SAM 3D"]["knee"] > 170) & (a["SAM 3D"]["hip"] > 160)
    cosine = foreshortened_lean(pose, fps, standing) if standing.sum() >= 10 else np.full(n, np.nan)

    print(f"\n## {name}: {info['lift']}, {len(gem.frames)} frames asked of SAM 3D, {len(np.setdiff1d(gem.frames, sam.frames))} lost, "
          f"{int(standing.sum())} frames standing")
    for model, body in bodies.items():
        s = steadiness(body, a[model])
        print(f"{model:7s} neutral trunk {a[model]['neutral_torso'][0]:+.1f} shin {a[model]['neutral_shin'][0]:+.1f}; "
              + ", ".join(f"{k} {v:.1f}" for k, v in s.items()))
        path = run / "body3d.npz" if model == "GEM-X" else saved
        print(f"{'':7s} joints off the 2D keypoints, % of height: "
              + ", ".join(f"{j} {v:.1f}" for j, v in on_image(path, body, pose, (meta.width, meta.height)).items()))
    print("| rep | event | frame | " + " | ".join(f"{q} {m}" for q in ("knee", "hip", "trunk", "shin") for m in ("GEM", "SAM", "2D")) + " | trunk by foreshortening |")
    print("|" + "---|" * 16)
    for rep in info["reps"]:
        events = {k: v for k, v in rep["events"].items() if k in ("bottom", "liftoff", "peak_velocity", "catch", "jerk_dip_bottom", "jerk_catch")}
        inside = slice(rep["start"], rep["end"] + 1)
        events["deepest"] = rep["start"] + int(np.nanargmin(a["SAM 3D"]["knee"][inside]))
        for event, f in events.items():
            cells = []
            for q in ("knee", "hip", "torso_lean", "shin_lean"):
                cells += [f"{a['GEM-X'][q][f]:.0f}", f"{a['SAM 3D'][q][f]:.0f}", f"{getattr(flat, q)[f]:.0f}"]
            print(f"| {rep['index']} | {event} | {f} | " + " | ".join(cells) + f" | {cosine[f]:.0f} |")
        line = []
        for q in ("knee", "hip", "torso_lean", "shin_lean"):
            x, y = a["GEM-X"][q][inside], a["SAM 3D"][q][inside]
            ok = np.isfinite(x) & np.isfinite(y)
            line.append(f"{q} differ {np.abs(x - y)[ok].mean():.1f} (SAM-GEM {(y - x)[ok].mean():+.1f}, r {np.corrcoef(x[ok], y[ok])[0, 1]:.3f})")
        print(f"rep {rep['index']}: " + "; ".join(line))
    plot(name, info, a, flat, cosine, fps)


def plot(name: str, info: dict, a: dict, flat, cosine: np.ndarray, fps: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reps = info["reps"]
    fig, axes = plt.subplots(3, len(reps), figsize=(4.2 * len(reps), 8), sharey="row", squeeze=False)
    for col, rep in enumerate(reps):
        f = np.arange(rep["start"], rep["end"] + 1)
        t = (f - f[0]) / fps
        for row, q in enumerate(("knee", "hip", "torso_lean")):
            ax = axes[row, col]
            ax.plot(t, a["GEM-X"][q][f], color="#c2410c", label="GEM-X")
            ax.plot(t, a["SAM 3D"][q][f], color="#1d4ed8", label="SAM 3D Body")
            ax.plot(t, getattr(flat, q)[f], color="#9ca3af", lw=1, label="image (2D)")
            if q == "torso_lean":
                ax.plot(t, cosine[f], color="#111827", lw=1, ls=":", label="foreshortening")
            ax.set_title(f"rep {rep['index']}" if row == 0 else "")
            ax.grid(alpha=0.25)
            if col == 0:
                ax.set_ylabel(f"{q.replace('_', ' ')} (deg)")
        axes[2, col].set_xlabel("s")
    axes[2, 0].legend(fontsize=8)
    fig.suptitle(f"{name}: {info['lift'].replace('_', ' ')}")
    fig.tight_layout()
    fig.savefig(HERE / "out" / f"{name}.png", dpi=80)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clip", nargs=3, action="append", required=True, metavar=("NAME", "VIDEO", "RUN_DIR"))
    ap.add_argument("--python", type=Path, default=HERE.parent / ".venv-sam3d" / "Scripts" / "python.exe")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    for name, src, run in args.clip:
        compare(name, Path(src), Path(run), args.python, args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
