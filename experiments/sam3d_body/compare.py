"""GEM-X and SAM 3D Body side by side against motion capture (REHAB24-6 squats).

    uv run --no-sync python experiments/sam3d_body/compare.py data/validation/rehab24-6 --out runs/validate_body3d

Reads the joints testbed/validate_body3d.py has cached for both models (tags `body3d` and `sam3d`),
scores them with that script's own code, and prints the two next to each other by view, with the
left-right difference, the frames lost, the frame-to-frame jitter, and a bootstrap over recordings
of how much the error differs. Last comes the trunk lean at the bottom next to one read from the 2D
keypoints alone, by how much shorter the trunk is in the image than when standing. Nothing is run
here; a missing cache is an error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "testbed"), str(Path(__file__).resolve().parent)]

import validate_body3d as check  # noqa: E402
from lifts import foreshortened_lean  # noqa: E402

from oly_coach import body3d, video  # noqa: E402
from oly_coach.types import PoseTrack  # noqa: E402

VIEWS = ("profile", "half-profile", "front", None)


def refuse(*_args, **_kwargs):
    raise SystemExit("a cached result is missing: run testbed/validate_body3d.py for both models first")


def quality(out: Path, vid: str, cam: str, tag: str, frames: np.ndarray, n: int, fps: float) -> dict[str, float]:
    """Left-right difference inside the lifts, frames lost, and jitter: raw minus smoothed knee angle."""
    body = body3d.load(out / f"{vid}-cam{cam}.{tag}.npz")
    mine = np.isin(body.frames, frames)
    body = body3d.Body3D(body.frames[mine], body.joints[mine], body.up, body.model)
    a = body3d.angles(body, n, fps)
    raw = body3d._interior(body.point("l_hip"), body.point("l_knee"), body.point("l_ankle"))
    raw_r = body3d._interior(body.point("r_hip"), body.point("r_knee"), body.point("r_ankle"))
    jitter = (raw + raw_r) / 2 - a["knee"][body.frames]
    step = np.abs(np.diff((raw + raw_r) / 2))[np.diff(body.frames) == 1]
    return {"asym": float(np.nanmean(a["asymmetry"])), "asked": len(frames), "lost": int(len(frames) - mine.sum()),
            "jitter": float(np.nanstd(jitter)), "worst_step": float(step.max())}


def trunk_at_bottom(data: Path, out: Path, vid: str, cam: str, rows: list[dict[str, str]], reps: int, tags) -> list[dict]:
    """Error of the trunk lean at the bottom of each squat, each method zeroed on the same standing frames."""
    with np.load(out / f"{vid}-cam{cam}.pose.npz") as z:
        pose = PoseTrack(z["xy"], z["conf"])
    n, fps = len(pose.conf), 30.0
    views: dict[str, list[tuple[int, int]]] = {}
    for r in rows:
        if r["mocap_erroneous"] == "0":
            view = r["cam17_orientation"] if cam == "17" else check.OTHER_VIEW[r["cam17_orientation"]]
            views.setdefault(view, []).append((int(r["first_frame"]), int(r["last_frame"])))
    ref = check.with_raw(body3d.angles(check.truth(data, vid), n, fps))
    found = []
    for view, spans in views.items():
        spans = [spans[i] for i in sorted(set(np.linspace(0, len(spans) - 1, min(reps, len(spans))).round().astype(int)))]
        frames = body3d.lift_frames(spans, n, fps)
        lean, standing = {}, np.zeros(n, dtype=bool)
        for tag in tags:
            b = body3d.load(out / f"{vid}-cam{cam}.{tag}.npz")
            mine = np.isin(b.frames, frames)
            a = check.with_raw(body3d.angles(body3d.Body3D(b.frames[mine], b.joints[mine], b.up, b.model), n, fps))
            lean[tag] = a["torso_lean_raw"]
            standing = np.isfinite(a["knee"]) & (a["knee"] > 165) & (a["hip"] > 155)  # by the last model given
        if standing.sum() < 10:
            continue
        lean["image"] = foreshortened_lean(pose, fps, standing)
        true = ref["torso_lean_raw"] - np.nanmedian(ref["torso_lean_raw"][standing])
        for a, b in spans:
            if np.isfinite(ref["knee"][a : b + 1]).any():
                f = a + int(np.nanargmin(ref["knee"][a : b + 1]))
                found.append({"view": view, "true": true[f], **{
                    k: x[f] - (np.nanmedian(x[standing]) if k != "image" else 0.0) - true[f] for k, x in lean.items()}})
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/validate_body3d"))
    ap.add_argument("--reps", type=int, default=3, help="squats per view and recording, as given to validate_body3d.py")
    ap.add_argument("--tags", nargs=2, default=("body3d", "sam3d"))
    args = ap.parse_args()
    body3d.run = refuse

    results: dict[str, list[dict]] = {t: [] for t in args.tags}
    extra: dict[str, list[dict]] = {t: [] for t in args.tags}
    trunk: list[dict] = []
    truth: list[float] = []  # left-right difference of the mocap on the frames the models were run on
    for vid, rows in sorted(check.reps_by_video(args.data, check.SQUAT).items()):
        for cam in check.CAMERAS:
            for tag in args.tags:
                results[tag] += check.one(args.data, args.out, vid, cam, rows, "auto", args.reps, tag)
            trunk += trunk_at_bottom(args.data, args.out, vid, cam, rows, args.reps, args.tags)
            src = args.out / "videos" / f"{vid}-cam{cam}.mp4"
            with np.load(args.out / f"{vid}-cam{cam}.pose.npz") as z:
                n = len(z["conf"])
            frames = body3d.load(args.out / f"{vid}-cam{cam}.{args.tags[1]}.npz").frames
            truth.append(float(np.nanmean(body3d.angles(check.truth(args.data, vid), n, 30.0)["asymmetry"][frames])))
            for tag in args.tags:
                extra[tag].append(quality(args.out, vid, cam, tag, frames, n, video.probe(src).fps))

    a, b = args.tags
    for view in VIEWS:
        some = [r for r in results[a] if view is None or r["view"] == view]
        print(f"\n### {view or 'all views'}: {sum(r['reps'] for r in some)} squats, {sum(r['frames'] for r in some)} frames")
        print(f"| angle | MAE {a} | MAE {b} | bias {a} | bias {b} | bottom bias {a} | bottom bias {b} | bottom abs {a} | bottom abs {b} |")
        print("|---|---|---|---|---|---|---|---|---|")
        pa, pb = check.pooled(results[a], view), check.pooled(results[b], view)
        for name in check.ANGLES:
            x, y = pa[name]["3d"], pb[name]["3d"]
            print(f"| {name} | {x['mae']:.1f} | {y['mae']:.1f} | {x['bias']:+.1f} | {y['bias']:+.1f} | {x['bottom_bias']:+.1f} | "
                  f"{y['bottom_bias']:+.1f} | {x['bottom_mae']:.1f} | {y['bottom_mae']:.1f} |")

    print("\n### difference in absolute error, new minus old, by bootstrap over the nine recordings (negative = new is better)")
    rng = np.random.default_rng(0)
    vids = sorted({r["video"] for r in results[a]})
    for name in check.ANGLES:
        def per(tag: str, vid: str, deep: bool, name: str = name) -> float:
            got = [r for r in results[tag] if r["video"] == vid]
            if deep:
                return float(np.mean([abs(x) for r in got for x in r["bottom"][name]["3d"] if np.isfinite(x)]))
            return float(np.average([r["angles"][name]["3d"]["mae"] for r in got], weights=[r["angles"][name]["3d"]["n"] for r in got]))
        line = f"{name:15s}"
        for deep in (False, True):
            d = np.array([per(b, v, deep) - per(a, v, deep) for v in vids])
            boot = d[rng.integers(0, len(d), (4000, len(d)))].mean(axis=1)
            line += f"  {'bottom' if deep else 'all   '} {d.mean():+5.1f} [{np.percentile(boot, 2.5):+5.1f}, {np.percentile(boot, 97.5):+5.1f}] better in {(d < 0).sum()}/{len(d)}"
        print(line)

    print("\n### quality")
    print(f"left-right difference of the mocap itself: {np.mean(truth):.1f} deg")
    for tag in args.tags:
        e = extra[tag]
        print(f"{tag}: left-right {np.mean([q['asym'] for q in e]):.1f} deg, lost {sum(q['lost'] for q in e)} of {sum(q['asked'] for q in e)} frames, "
              f"knee jitter {np.mean([q['jitter'] for q in e]):.2f} deg (std of raw minus smoothed), largest one-frame knee step {max(q['worst_step'] for q in e):.1f} deg")

    print("\n### trunk lean at the bottom, all methods zeroed on the same standing frames: bias (absolute error)")
    print("| view | squats | mocap lean | " + " | ".join([*args.tags, "foreshortening in the image"]) + " |\n|---|---|---|---|---|---|")
    for view in VIEWS:
        some = [t for t in trunk if view is None or t["view"] == view]
        cells = [f"{np.nanmean([t[k] for t in some]):+.1f} ({np.nanmean([abs(t[k]) for t in some]):.1f})" for k in (*args.tags, "image")]
        print(f"| {view or 'all'} | {len(some)} | {np.mean([t['true'] for t in some]):.0f} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
