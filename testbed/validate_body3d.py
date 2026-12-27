"""Check the joint angles (2D and the --body3d pass) against marker motion capture.

    uv run python testbed/validate_body3d.py data/validation/rehab24-6 --out runs/validate_body3d

Uses REHAB24-6 (Zenodo record 13305826, CC BY-NC 4.0): people doing bodyweight squats, filmed at
30 fps by two cameras in the corners of the room while 16 mocap cameras tracked 41 markers. The
folder given must hold `videos.zip`, `3d_joints.zip` and `Segmentation.csv` from that record. The
data is for local checking only; nothing from it belongs in the repository.

For each squat recording and camera this runs the pose tracker and the 3D body worker over the
labelled repetitions, computes knee, hip, ankle, trunk-lean and shin-lean angles three ways (from
the image, from the 3D body model, from the mocap joints, all with this project's own angle
definitions) and reports the error of the first two against the third, by how the person stood
to the camera. Tracks and 3D joints are kept under --out, so a rerun only recomputes the table.

Another body model can be scored the same way: give a worker with the command line and output of
tools/body3d/worker.py as --worker, its interpreter as --worker-python, and a --tag of its own to
keep its joints and its report apart from the default model's.

What this does not cover: a barbell, plates in front of the body, Olympic lifts, a phone held
low. It is a check that the angles are right for an unloaded squat seen from the side, the
half-profile and the front.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oly_coach import body3d, video
from oly_coach.kinematics import facing_direction, joint_angles
from oly_coach.types import PoseTrack

SQUAT = "6"
TAG = "body3d"  # cache name of the default body model's joints
CAMERAS = ("17", "18")
ANGLES = ("knee", "hip", "ankle", "torso_lean", "shin_lean", "torso_lean_raw", "shin_lean_raw")
# our joint -> the dataset's skeleton joint (joints_names.txt)
MOCAP = {"l_shoulder": 7, "r_shoulder": 12, "l_elbow": 8, "r_elbow": 13, "l_wrist": 9, "r_wrist": 14,
         "l_hip": 16, "r_hip": 21, "l_knee": 17, "r_knee": 22, "l_ankle": 18, "r_ankle": 23,
         "l_toe": 19, "r_toe": 24, "head": 5}  # fmt: skip
# how the person stands to camera 18, from how they stand to camera 17 (Segmentation.txt)
OTHER_VIEW = {"front": "profile", "half-profile": "half-profile", "profile": "front", "side": "front"}


def reps_by_video(folder: Path, exercise: str) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(folder / "Segmentation.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            if row["exercise_id"] == exercise:
                out[row["video_id"]].append(row)
    return out


def find_member(z: zipfile.ZipFile, *parts: str) -> str | None:
    """The archive member whose name contains every part (names differ between the archives)."""
    for name in z.namelist():
        if not name.endswith("/") and all(p.lower() in name.lower() for p in parts):
            return name
    return None


def truth(folder: Path, vid: str) -> body3d.Body3D:
    """The mocap joints of a recording at 30 fps, as if they were the body model's output."""
    with zipfile.ZipFile(folder / "3d_joints.zip") as z:
        name = find_member(z, vid + "-30fps")
        if name is None:
            raise FileNotFoundError(f"no 30 fps mocap joints for {vid}")
        joints = np.load(io.BytesIO(z.read(name))).astype(float)[..., :3]  # stored as x, y, z, 1
    picked = joints[:, [MOCAP[n] for n in body3d.NAMES]]
    # vertical is the axis along which the head sits furthest above the ankles
    rise = np.nanmedian(picked[:, body3d.NAMES.index("head")] - picked[:, body3d.NAMES.index("l_ankle")], axis=0)
    up = np.zeros(3)
    up[int(np.argmax(np.abs(rise)))] = np.sign(rise[int(np.argmax(np.abs(rise)))])
    return body3d.Body3D(np.arange(len(picked)), picked, up, "mocap")


def extract(folder: Path, vid: str, cam: str, to: Path) -> Path | None:
    with zipfile.ZipFile(folder / "videos.zip") as z:
        name = find_member(z, vid, "camera" + cam) or find_member(z, vid, cam)
        if name is None:
            return None
        dest = to / f"{vid}-cam{cam}{Path(name).suffix}"
        if not dest.exists():
            dest.write_bytes(z.read(name))
        return dest


def tracked(src: Path, cache: Path, device: str) -> PoseTrack:
    if cache.exists():
        with np.load(cache) as z:
            return PoseTrack(z["xy"], z["conf"])
    from oly_coach.trackers.pose import PoseEstimator, track_lifter

    pose = track_lifter(video.frames(src), PoseEstimator(device=device))
    np.savez_compressed(cache, xy=pose.xy_px, conf=pose.conf)
    return pose


def with_raw(a: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """`angles()` output plus the leans as they were before the standing posture was taken off."""
    return {**a, "torso_lean_raw": a["torso_lean"] + a["neutral_torso"][0], "shin_lean_raw": a["shin_lean"] + a["neutral_shin"][0]}


def best_lag(a: np.ndarray, b: np.ndarray, most: int = 15) -> int:
    """Frames to shift `a` later so it lines up with `b` (both knee angles), by correlation."""
    best, at = -2.0, 0
    for lag in range(-most, most + 1):
        x, y = (a[: len(a) - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[: len(b) + lag])
        n = min(len(x), len(y))
        ok = np.isfinite(x[:n]) & np.isfinite(y[:n])
        if ok.sum() > 30:
            r = float(np.corrcoef(x[:n][ok], y[:n][ok])[0, 1])
            if r > best:
                best, at = r, lag
    return at


def shifted(x: np.ndarray, lag: int, n: int) -> np.ndarray:
    out = np.full(n, np.nan)
    src = np.arange(n) - lag
    ok = (src >= 0) & (src < len(x))
    out[ok] = x[src[ok]]
    return out


def errors(est: np.ndarray, ref: np.ndarray) -> dict[str, float] | None:
    ok = np.isfinite(est) & np.isfinite(ref)
    if ok.sum() < 30:
        return None
    d = est[ok] - ref[ok]
    return {"n": int(ok.sum()), "mae": float(np.abs(d).mean()), "bias": float(d.mean()),
            "r": float(np.corrcoef(est[ok], ref[ok])[0, 1])}


def one(folder: Path, out: Path, vid: str, cam: str, rows: list[dict[str, str]], device: str,
        most: int = 0, tag: str = TAG) -> list[dict]:
    """One recording and camera: angle errors inside the labelled squats, separately for each way the
    person stood to the camera (they turn part-way through a recording)."""
    src = extract(folder, vid, cam, out / "videos")
    if src is None:
        print(f"{vid} cam{cam}: no video in the archive")
        return []
    fps = video.probe(src).fps
    pose = tracked(src, out / f"{vid}-cam{cam}.pose.npz", device)
    n = len(pose.conf)
    good = [r for r in rows if r["mocap_erroneous"] == "0"]
    by_view: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in good:
        view = r["cam17_orientation"] if cam == "17" else OTHER_VIEW[r["cam17_orientation"]]
        by_view[view].append((int(r["first_frame"]), int(r["last_frame"])))
    if most:  # spread over the recording
        by_view = {v: [s[i] for i in sorted(set(np.linspace(0, len(s) - 1, min(most, len(s))).round().astype(int)))]
                   for v, s in by_view.items()}
    if not by_view:
        return []
    frames = body3d.lift_frames([s for spans in by_view.values() for s in spans], n, fps)
    saved = out / f"{vid}-cam{cam}.{tag}.npz"
    body = body3d.load(saved) if saved.exists() else None
    if body is None or not body3d.covers(body, frames):
        body = body3d.run(src, pose, frames, saved, device, body3d.progress_to_stderr)
        sys.stderr.write("\n")

    ref = with_raw(body3d.angles(truth(folder, vid), n, fps))
    lag = best_lag(ref["knee"], body3d.angles(body, n, fps)["knee"])  # mocap and video may start apart
    ref = {name: shifted(ref[name], lag, n) for name in ANGLES}
    results = []
    for view, spans in by_view.items():
        # as the analysis would see a clip filmed from this one view
        mine = np.isin(body.frames, body3d.lift_frames(spans, n, fps))
        solid = with_raw(body3d.angles(body3d.Body3D(body.frames[mine], body.joints[mine], body.up, body.model), n, fps))
        inside = np.zeros(n, dtype=bool)
        for a, b in spans:
            inside[a : b + 1] = True
        part = PoseTrack(pose.xy_px[inside], pose.conf[inside])
        flat2 = joint_angles(pose, fps, facing_direction(part), part.side())
        # the image angles are not zeroed on standing, so their leans are only compared with the raw mocap leans
        flat = {name: getattr(flat2, name.removesuffix("_raw")) if not name.endswith("_lean") else np.full(n, np.nan)
                for name in ANGLES}
        res: dict = {"video": vid, "camera": cam, "view": view, "fps": fps, "frames": int(inside.sum()),
                     "reps": len(spans), "lag_frames": lag,
                     "standing_offset": {"torso": float(solid["neutral_torso"][0]), "shin": float(solid["neutral_shin"][0])},
                     "angles": {}, "bottom": {}}  # fmt: skip
        for name in ANGLES:
            r = np.where(inside, ref[name], np.nan)
            res["angles"][name] = {"3d": errors(solid[name], r), "2d": errors(flat[name], r)}
            # the deepest point of each squat, which is where the analysis reads these angles
            d3, d2 = [], []
            for a, b in spans:
                if not np.isfinite(ref["knee"][a : b + 1]).any():
                    continue
                f = a + int(np.nanargmin(ref["knee"][a : b + 1]))
                d3.append(solid[name][f] - ref[name][f])
                d2.append(flat[name][f] - ref[name][f])
            res["bottom"][name] = {"3d": [float(x) for x in d3], "2d": [float(x) for x in d2]}
        results.append(res)
    return results


def pooled(results: list[dict], view: str | None) -> dict[str, dict[str, dict[str, float]]]:
    """Frame-weighted error per angle and method over the recordings seen from `view` (None = all)."""
    table: dict[str, dict[str, dict[str, float]]] = {}
    for name in ANGLES:
        table[name] = {}
        for how in ("2d", "3d"):
            got = [r["angles"][name][how] for r in results if (view is None or r["view"] == view) and r["angles"][name][how]]
            if not got:
                continue
            w = np.array([g["n"] for g in got], dtype=float)
            deep = np.array([x for r in results if view is None or r["view"] == view for x in r["bottom"][name][how]])
            deep = deep[np.isfinite(deep)]
            table[name][how] = {
                "mae": float((w * [g["mae"] for g in got]).sum() / w.sum()),
                "bias": float((w * [g["bias"] for g in got]).sum() / w.sum()),
                "r": float(np.median([g["r"] for g in got])),
                "bottom_mae": float(np.abs(deep).mean()) if len(deep) else float("nan"),
                "bottom_bias": float(deep.mean()) if len(deep) else float("nan"),
                "bottom_n": len(deep),
            }
    return table


def to_markdown(results: list[dict]) -> str:
    lines = ["# Joint angles against motion capture (REHAB24-6 squats)", ""]
    views = sorted({r["view"] for r in results})
    for view in [*views, None]:
        some = [r for r in results if view is None or r["view"] == view]
        title = f"Seen from the {view}" if view else "All views"
        lines += [f"## {title}", "",
                  f"{len(some)} recordings, {sum(r['reps'] for r in some)} squats, {sum(r['frames'] for r in some)} frames.", "",
                  "| Angle | Method | Mean abs. error | Bias | r | At the bottom: abs. error | At the bottom: bias |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for name, by in pooled(results, view).items():
            for how, e in by.items():
                lines.append(f"| {name.replace('_', ' ')} | {how.upper()} | {e['mae']:.1f}° | {e['bias']:+.1f}° | "
                             f"{e['r']:.2f} | {e['bottom_mae']:.1f}° | {e['bottom_bias']:+.1f}° |")
        lines.append("")
    lines += ["Bias is estimate minus mocap. r is the median over recordings. Trunk and shin lean are measured from",
              "each person's standing posture in both the 3D estimate and the mocap, as in the analysis; the `raw` rows",
              "are the same leans from true vertical, which is how the image (2D) angles are measured.", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, help="folder with videos.zip, 3d_joints.zip and Segmentation.csv")
    ap.add_argument("--out", type=Path, default=Path("runs/validate_body3d"))
    ap.add_argument("--exercise", default=SQUAT, help="exercise id in Segmentation.csv (6 = squats)")
    ap.add_argument("--cameras", nargs="+", default=list(CAMERAS), choices=CAMERAS)
    ap.add_argument("--videos", nargs="+", help="only these recordings, e.g. PM_008")
    ap.add_argument("--reps", type=int, default=0, help="at most this many squats per recording, spread evenly (0 = all)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--worker", type=Path, help="score this worker instead of tools/body3d/worker.py (needs its own --tag)")
    ap.add_argument("--worker-python", type=Path, help="interpreter for --worker (default: the tools/body3d environment)")
    ap.add_argument("--tag", default=TAG, help="name the joints and the report are kept under")
    args = ap.parse_args()
    if (args.worker or args.worker_python) and args.tag == TAG:
        ap.error("--worker needs a --tag, so the default model's cached joints are left alone")
    if args.worker:
        body3d.find_worker = lambda: args.worker
    if args.worker_python:
        body3d.find_python = lambda: args.worker_python

    (args.out / "videos").mkdir(parents=True, exist_ok=True)
    results = []
    for vid, rows in sorted(reps_by_video(args.data, args.exercise).items()):
        if args.videos and vid not in args.videos:
            continue
        for cam in args.cameras:
            print(f"{vid} cam{cam}")
            try:
                res = one(args.data, args.out, vid, cam, rows, args.device, args.reps, args.tag)
            except (body3d.Body3DError, FileNotFoundError) as e:
                print(f"  skipped: {e}")
                continue
            for r in res:
                results.append(r)
                k = r["angles"]["knee"]
                print(f"  {r['view']}: {r['reps']} squats, lag {r['lag_frames']}, knee MAE 2D "
                      f"{k['2d']['mae'] if k['2d'] else float('nan'):.1f} / 3D {k['3d']['mae'] if k['3d'] else float('nan'):.1f}")
    if not results:
        print("nothing was compared")
        return 1
    report = "validation" if args.tag == TAG else f"validation-{args.tag}"
    (args.out / f"{report}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    md = to_markdown(results)
    (args.out / f"{report}.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
