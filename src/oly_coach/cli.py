"""Command line entry point: `oly-coach analyze video.mp4`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import report, video
from .analysis import analyse
from .meta import parse_name
from .types import LIFTS, BarTrack, PoseTrack


def _progress(label: str, total: int):
    start = time.time()

    def tick(i: int) -> None:
        if i % 10 == 0 or i == total - 1:
            rate = (i + 1) / max(1e-6, time.time() - start)
            sys.stderr.write(f"\r{label}: {i + 1}/{total} frames ({rate:.1f} fps)   ")
            sys.stderr.flush()
            if i == total - 1:
                sys.stderr.write("\n")

    return tick


def analyze(args: argparse.Namespace) -> int:
    src = Path(args.video)
    meta = video.probe(src)
    out = Path(args.out) if args.out else Path("runs") / src.stem
    out.mkdir(parents=True, exist_ok=True)
    print(f"{src.name}: {meta.width}x{meta.height}, {meta.fps:.1f} fps, {meta.n_frames} frames -> {out}")

    cache = out / "tracks.npz"
    pose: PoseTrack | None = None
    if cache.exists() and not args.retrack:
        z = np.load(cache)
        bar = BarTrack(z["bar_xy"], z["bar_r"], z["bar_conf"], z.get("bar_aspect", None))
        if "pose_xy" in z:
            pose = PoseTrack(z["pose_xy"], z["pose_conf"])
        print(f"using cached tracks ({cache}); pass --retrack to recompute")
    else:
        if not args.no_pose:
            from .trackers.pose import PoseEstimator, track_lifter

            est = PoseEstimator(mode=args.pose_model, device=args.device)
            print(f"pose: RTMPose ({args.pose_model}) on {est.device}")
            pose = track_lifter(video.frames(src), est, _progress("pose", meta.n_frames))
        from .trackers.barbell import background_model, track_bar
        from .trackers.plates import PlateDetector, find_model

        model = None if args.classical else find_model()
        detector = PlateDetector(model, args.device) if model else None
        print(f"bar: {'learned plate detector (' + str(model) + ')' if model else 'classical ellipse fitting'}")
        bar = track_bar(video.frames(src), pose, meta.height, _progress("bar ", meta.n_frames),
                        background=background_model(src, detector=detector), fps=meta.fps, detector=detector)
        arrays: dict[str, np.ndarray] = {"bar_xy": bar.xy_px, "bar_r": bar.radius_px, "bar_conf": bar.conf}
        if bar.aspect is not None:
            arrays["bar_aspect"] = bar.aspect
        if pose is not None:
            arrays |= {"pose_xy": pose.xy_px, "pose_conf": pose.conf}
        # numpy's stub has `allow_pickle: bool` next to **kwds, so any **dict of arrays is rejected
        np.savez_compressed(cache, **arrays)  # ty: ignore[invalid-argument-type]

    clip = parse_name(src)
    lift = args.lift or clip.lift
    res = analyse(bar, meta.fps, pose, lift=lift, height_m=args.height_cm / 100 if args.height_cm else None)
    if clip.recognised:
        label = f"From the file name: {clip.exercise}" + (f", set {clip.set_number}" if clip.set_number else "")
        label += f", {clip.load_text} ({clip.load_kg:.1f} kg)." if clip.load_kg else "."
        if clip.lift is None and not args.lift:
            label += " There is no dedicated analysis for this exercise yet, so the lift type below was guessed."
        res.analysis.notes.insert(0, label)
    md, js = report.write(res, out, title=src.name)

    from .viz.plots import summary_figure

    fig = summary_figure(res, out / "bar_path.png", title=f"{src.name} - {res.analysis.lift.replace('_', ' ')}")
    written = [md, js, fig]
    if not args.no_video:
        from .viz.overlay import render

        written.append(render(video.frames(src), out / "overlay.mp4", meta.fps, res, bar, pose))
    if args.cloud:
        from .viz.scene3d import log_scene

        written.append(log_scene(src, out / "scene.rrd", res, bar, pose, every=args.cloud_every, device=args.device,
                                 spawn=args.show))

    if getattr(args, "quiet", False):
        print(f"  {res.analysis.lift}: {len(res.analysis.reps)} reps -> {out}")
        return 0
    print()
    print(report.to_markdown(res, src.name))
    print("wrote:")
    for p in written:
        print(f"  {p}")
    return 0


def batch(args: argparse.Namespace) -> int:
    """Analyse every video under a folder, using file names for the lift type, and write an index."""
    import json
    import traceback

    root = Path(args.folder)
    out_root = Path(args.out) if args.out else Path("runs") / root.name
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv", ".avi"))
    if args.match:
        files = [p for p in files if args.match.lower() in str(p.relative_to(root)).lower()]
    files = files[: args.limit] if args.limit else files
    rows = []
    for i, src in enumerate(files, 1):
        rel = src.relative_to(root)
        clip = parse_name(src)
        out = out_root / rel.with_suffix("")
        print(f"\n[{i}/{len(files)}] {rel}")
        if clip.recognised and clip.lift is None:
            rows.append((rel, clip, None, "skipped: no analysis for this exercise yet"))
            print("  skipped: no analysis for this exercise yet")
            continue
        try:
            if not (out / "analysis.json").exists() or args.retrack:
                analyze(argparse.Namespace(
                    video=str(src), out=str(out), lift=None, height_cm=args.height_cm, device=args.device,
                    pose_model=args.pose_model, no_pose=False, no_video=args.no_video, retrack=args.retrack,
                    cloud=False, cloud_every=2, show=False, quiet=True, classical=False))
            rows.append((rel, clip, json.loads((out / "analysis.json").read_text(encoding="utf-8")), ""))
        except Exception as e:  # noqa: BLE001 - one bad clip should not stop a whole session
            traceback.print_exc()
            rows.append((rel, clip, None, f"failed: {type(e).__name__}: {e}"))

    lines = [f"# {root.name}", "", "| clip | lift | load | reps | peak speed (m/s) | flags | notes |", "|---|---|---|---|---|---|---|"]
    for rel, clip, d, problem in rows:
        if d is None:
            lines.append(f"| {rel.as_posix()} | {clip.exercise} | {clip.load_text} |  |  |  | {problem} |")
            continue
        speeds = [r["metrics"].get("peak_velocity_mps", r["metrics"].get("peak_concentric_velocity_mps",
                  r["metrics"].get("jerk_peak_velocity_mps"))) for r in d["reps"]]
        flags = sorted({f["code"] for r in d["reps"] for f in r["findings"] if f["severity"] in ("warn", "fault")})
        note = "UNRELIABLE" if any(n.startswith("UNRELIABLE") for n in d["notes"]) else ""
        lines.append(f"| [{rel.as_posix()}](<{rel.with_suffix('').as_posix()}/report.md>) | {d['lift'].replace('_', ' ')} | "
                     f"{clip.load_text} | {len(d['reps'])} | {', '.join(f'{v:.2f}' for v in speeds if v is not None)} | "
                     f"{', '.join(flags)} | {note} |")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out_root / 'index.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="oly-coach", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="track the lifter and bar in a video and write feedback")
    a.add_argument("video")
    a.add_argument("--lift", choices=LIFTS, help="skip auto-detection of the lift type")
    a.add_argument("--height-cm", type=float, help="lifter's height; improves body measurements at oblique angles")
    a.add_argument("--out", help="output directory (default runs/<video name>)")
    a.add_argument("--device", default="auto", help="auto | directml | cuda | cpu")
    a.add_argument("--pose-model", default="balanced", choices=("lightweight", "balanced", "performance"))
    a.add_argument("--no-pose", action="store_true", help="bar only; skips body checks")
    a.add_argument("--no-video", action="store_true", help="skip the annotated overlay video")
    a.add_argument("--retrack", action="store_true", help="ignore cached tracks")
    a.add_argument("--classical", action="store_true", help="do not use the learned plate detector even if present")
    a.add_argument("--cloud", action="store_true", help="also build a 3D point-cloud recording (scene.rrd) for Rerun")
    a.add_argument("--cloud-every", type=int, default=2, help="use every Nth frame for the point cloud")
    a.add_argument("--show", action="store_true", help="open the Rerun viewer when the recording is ready")
    a.set_defaults(fn=analyze, quiet=False)
    b = sub.add_parser("batch", help="analyse every video under a folder; lift types come from the file names")
    b.add_argument("folder")
    b.add_argument("--out", help="output root (default runs/<folder name>)")
    b.add_argument("--match", help="only files whose path contains this text")
    b.add_argument("--limit", type=int, help="stop after this many files")
    b.add_argument("--height-cm", type=float)
    b.add_argument("--device", default="auto")
    b.add_argument("--pose-model", default="balanced", choices=("lightweight", "balanced", "performance"))
    b.add_argument("--no-video", action="store_true")
    b.add_argument("--retrack", action="store_true")
    b.set_defaults(fn=batch)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
