"""Command line entry point: `oly-coach analyze video.mp4`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import report, video
from .analysis import analyse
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
        from .trackers.barbell import track_bar

        bar = track_bar(video.frames(src), pose, meta.height, _progress("bar ", meta.n_frames))
        arrays = {"bar_xy": bar.xy_px, "bar_r": bar.radius_px, "bar_conf": bar.conf}
        if bar.aspect is not None:
            arrays["bar_aspect"] = bar.aspect
        if pose is not None:
            arrays |= {"pose_xy": pose.xy_px, "pose_conf": pose.conf}
        np.savez_compressed(cache, **arrays)

    res = analyse(bar, meta.fps, pose, lift=args.lift, height_m=args.height_cm / 100 if args.height_cm else None)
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

    print()
    print(report.to_markdown(res, src.name))
    print("wrote:")
    for p in written:
        print(f"  {p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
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
    a.add_argument("--cloud", action="store_true", help="also build a 3D point-cloud recording (scene.rrd) for Rerun")
    a.add_argument("--cloud-every", type=int, default=2, help="use every Nth frame for the point cloud")
    a.add_argument("--show", action="store_true", help="open the Rerun viewer when the recording is ready")
    a.set_defaults(fn=analyze)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
