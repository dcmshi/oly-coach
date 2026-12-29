"""Command line entry point: `oly-coach analyze video.mp4`."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

from . import camera, liftclass, report, segment, video
from .analysis import analyse
from .meta import parse_name
from .trackers.barbell import fuse
from .trackers.pose import only_the_lifter
from .types import LIFTS, BarTrack, PoseTrack
from .web.library import remember_video

CLASSIFIER_MIN_PROB = 0.6  # below this the learned lift classifier is not trusted over the rule-based guess
_CLASSIFIER_NOTE = "Lift type from the pose classifier: "


class NoPlate(Exception):
    """No plate was detected in the whole clip."""


class Unsupported(Exception):
    """The classifier recognised an exercise there is no analysis for (raised only for `batch`)."""

    def __init__(self, exercise: str, prob: float):
        super().__init__(f"{exercise} ({prob:.2f})")
        self.exercise, self.prob = exercise, prob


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


def _track_settings(args: argparse.Namespace) -> tuple[dict[str, str], Path | None]:
    """What decides the tracks, as stored next to them, and the plate model to use.

    The device is left out: it changes how fast the models run, not which models.
    """
    from .trackers.plates import find_model

    model = None if args.classical else find_model()
    return {"pose": "none" if args.no_pose else args.pose_model,
            "bar": f"plate detector {model.name}" if model else "classical"}, model


def _cache_mismatch(z, want: dict[str, str]) -> str:
    """Why cached tracks cannot stand in for a run with settings `want`; empty if they can."""
    if "settings" in z:
        have = json.loads(str(z["settings"]))
    else:  # cached before settings were stored: all that can be told is whether pose was tracked
        have = dict(want)
        if ("pose_xy" in z) == (want["pose"] == "none"):
            have["pose"] = "tracked" if "pose_xy" in z else "none"
    return ", ".join(f"{k} was {have.get(k)}, now {v}" for k, v in want.items() if have.get(k) != v)


def _cached_plates(z) -> list[BarTrack]:
    """The plate tracks saved with a clip's tracks, in order; empty if it was cached before they were kept."""
    plates = []
    while f"plate{len(plates)}_xy" in z:
        i = len(plates)
        plates.append(BarTrack(z[f"plate{i}_xy"], z[f"plate{i}_r"], z[f"plate{i}_conf"], z.get(f"plate{i}_aspect", None),
                               shaft_px=z.get("shaft", None)))
    return plates


def _bar_out_of_date(cache: Path, bar: str) -> bool:
    """Whether a clip's cached bar track needs redoing: it was cached by a version that did not keep the
    plate tracks apart, or made by a plate tracker other than `bar`, the one this run would use."""
    if not cache.exists():
        return False
    try:
        with np.load(cache) as z:
            return "plate0_xy" not in z or ("settings" in z and json.loads(str(z["settings"])).get("bar") != bar)
    except (OSError, ValueError, zipfile.BadZipFile):
        return False


def _classify(args: argparse.Namespace, pose: PoseTrack | None, fps: float) -> tuple[str, float] | None:
    """The learned classifier's (class, probability), or None without a model, a usable pose, or permission."""
    if pose is None or args.no_classifier:
        return None
    path = liftclass.find_model()
    if path is None:
        return None
    try:
        return liftclass.LiftClassifier(path).predict(pose, fps)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as e:
        print(f"lift classifier ignored ({path}): {e}")
        return None


def analyze(args: argparse.Namespace) -> int:
    src = Path(args.video)
    meta = video.probe(src)
    focal = getattr(args, "focal_px", None)
    camera.check_focal(focal or 0.0, meta.width, meta.height)
    out = Path(args.out) if args.out else Path("runs") / src.stem
    out.mkdir(parents=True, exist_ok=True)
    print(f"{src.name}: {meta.width}x{meta.height}, {meta.fps:.1f} fps, {meta.n_frames} frames -> {out}")

    cache = out / "tracks.npz"
    pose: PoseTrack | None = None
    bar: BarTrack | None = None
    settings, model = _track_settings(args)
    plates: list[BarTrack] = []
    if cache.exists() and not args.retrack:
        with np.load(cache) as z:
            # with --retrack-bar the bar is tracked again whatever made the cached one, so only the pose has to match
            changed = _cache_mismatch(z, {"pose": settings["pose"]} if getattr(args, "retrack_bar", False) else settings)
            if changed:
                print(f"cached tracks do not match this run ({changed}); retracking")
            else:
                if "pose_xy" in z:
                    pose = only_the_lifter(PoseTrack(z["pose_xy"], z["pose_conf"]), meta.fps)
                plates = _cached_plates(z)
                if getattr(args, "retrack_bar", False):
                    print(f"using the cached pose ({cache}); tracking the bar again")
                elif plates:
                    bar = fuse(plates, pose, meta.fps)
                    print(f"using cached tracks ({cache}); pass --retrack to recompute")
                else:  # cached before the plates were kept apart: the bar as it was fused then
                    bar = BarTrack(z["bar_xy"], z["bar_r"], z["bar_conf"], z.get("bar_aspect", None))
                    print(f"using cached tracks ({cache}) from an older version; pass --retrack-bar to bring the bar up to date")
    if bar is None:
        from .trackers.barbell import background_model, track_plates
        from .trackers.plates import PlateDetector

        detector = PlateDetector(model, args.device) if model else None
        if not args.no_pose and pose is None:
            from .trackers.pose import PoseEstimator, track_lifter

            est = PoseEstimator(mode=args.pose_model, device=args.device)
            print(f"pose: RTMPose ({args.pose_model}) on {est.device}")
            pose = only_the_lifter(track_lifter(video.frames(src), est, _progress("pose", meta.n_frames), detector=detector,
                                                n_frames=meta.n_frames), meta.fps)
        print(f"bar: {'learned plate detector (' + str(model) + ')' if model else 'classical ellipse fitting'}")
        plates = track_plates(video.frames(src), pose, meta.height, _progress("bar ", meta.n_frames),
                              background=background_model(src, detector=detector), detector=detector)
        bar = fuse(plates, pose, meta.fps)
        arrays: dict[str, np.ndarray] = {"bar_xy": bar.xy_px, "bar_r": bar.radius_px, "bar_conf": bar.conf,
                                         "settings": np.array(json.dumps(settings))}
        if bar.aspect is not None:
            arrays["bar_aspect"] = bar.aspect
        for i, pl in enumerate(plates):  # kept so that a later pass can work on the plates and fuse again
            arrays |= {f"plate{i}_xy": pl.xy_px, f"plate{i}_r": pl.radius_px, f"plate{i}_conf": pl.conf}
            if pl.aspect is not None:
                arrays[f"plate{i}_aspect"] = pl.aspect
        if plates and plates[0].shaft_px is not None:
            arrays["shaft"] = plates[0].shaft_px
        if pose is not None:
            arrays |= {"pose_xy": pose.xy_px, "pose_conf": pose.conf}
        # numpy's stub has `allow_pickle: bool` next to **kwds, so any **dict of arrays is rejected
        np.savez_compressed(cache, **arrays)  # ty: ignore[invalid-argument-type]

    # lift type: --lift, then the file name, then the learned classifier, then the rule-based guess
    clip = parse_name(src)
    lift, source, guess = args.lift or clip.lift, "auto-detected", None
    if args.lift:
        source = "--lift"
    elif clip.lift:
        source = "file name"
    elif not clip.recognised:
        guess = _classify(args, pose, meta.fps)
        if guess and guess[1] < CLASSIFIER_MIN_PROB:
            source += f"; classifier unsure: {guess[0].replace('_', ' ')} {guess[1]:.2f}"
            guess = None
        elif guess and guess[0] in LIFTS:
            lift, source = guess[0], f"classifier, {guess[1]:.2f}"
        elif guess:
            if getattr(args, "skip_unsupported", False):
                raise Unsupported(*guess)
            source += f"; classifier: {guess[0]} {guess[1]:.2f}, which has no analysis"
    height = args.height_cm / 100 if args.height_cm else None
    filled = None
    if getattr(args, "fill_gaps", False):
        filled = _fill_gaps(src, out, plates, pose, meta.fps, args.device, args.retrack)
        if filled is not None:
            bar = filled[0]
    if not (np.isfinite(bar.radius_px) & (bar.conf > 0.3)).any():
        # Without one plate there is no scale and no bar path worth the name; say so instead of failing deeper down.
        raise NoPlate("no plate was found anywhere in this clip, so the bar could not be tracked or measured. "
                      "Check that full-size plates are in view; a front view, where the plates are edge-on, does not work.")
    tilt = camera.cached(src, out / "camera.json", redo=args.retrack, focal=focal)
    lens = tilt or camera.Camera(meta.width, meta.height, focal=camera.given_focal(out / "camera.json"))  # taken as level
    res = analyse(bar, meta.fps, pose, lift=lift, height_m=height, camera=tilt)
    if guess and lift and not res.analysis.reps:
        # The classifier can be confidently wrong. If its lift is nowhere in the bar path, see what the rules find.
        rules = analyse(bar, meta.fps, pose, lift=None, height_m=height, camera=tilt)
        if rules.analysis.reps and rules.analysis.lift != lift:
            rules.analysis.notes.insert(0, f"The pose classifier read this as a {lift.replace('_', ' ')} ({guess[1]:.2f}), "
                                           "but no such lift was found in the bar path, so the lift type was guessed.")
            source = f"auto-detected; classifier's {lift.replace('_', ' ')} {guess[1]:.2f} found no reps"
            res, guess = rules, None
    pressed = bool(guess and lift == "jerk" and pose is not None and segment.pressed_out(pose, res.analysis.reps))
    if pressed:  # the classifier learnt both as one class; the knees after the drive tell them apart
        lift, source = "push_press", source + ", a push press by the knees"
        res = analyse(bar, meta.fps, pose, lift=lift, height_m=height, camera=tilt)
    body = None
    if getattr(args, "body3d", False):
        body = _body3d(src, out, res, pose, meta.fps, args.device, args.retrack, lens.focal)
        if body is not None:
            notes = res.analysis.notes[:1] if res.analysis.notes[:1] and res.analysis.notes[0].startswith("The pose classifier read") else []
            res = analyse(bar, meta.fps, pose, lift=res.analysis.lift, height_m=height, body3d=body, camera=tilt)
            res.analysis.notes[:0] = notes
    if guess and lift:
        if pressed:
            res.analysis.notes.insert(0, "The classifier does not tell a push press from a jerk. The knees stayed straight "
                                         "after the drive, so this is taken as a push press.")
        res.analysis.notes.insert(0, f"{_CLASSIFIER_NOTE}{guess[0].replace('_', ' ')} ({guess[1]:.2f}).")
    elif guess:
        res.analysis.notes.insert(0, f"The pose classifier reads this as a {guess[0]} ({guess[1]:.2f}). There is no "
                                     "dedicated analysis for this exercise yet, so the lift type below was guessed.")
    if filled is not None:
        res.analysis.notes.append(filled[1].note())
    if tilt is None and res.analysis.horizontal.get("quality") != "left_out":
        res.analysis.notes.append("The room shows too few uprights to tell whether the camera was level, so it was taken to be. A phone "
                                  "rolled by 2° moves the bar about 4 cm forward or back between the floor and overhead.")
    if clip.recognised:
        label = f"From the file name: {clip.exercise}" + (f", set {clip.set_number}" if clip.set_number else "")
        label += f", {clip.load_text} ({clip.load_kg:.1f} kg)." if clip.load_kg else "."
        if clip.lift is None and not args.lift:
            label += " There is no dedicated analysis for this exercise yet, so the lift type below was guessed."
        res.analysis.notes.insert(0, label)
    md, js = report.write(res, out, title=src.name)
    remember_video(out, src)  # for `serve`, which plays it

    from .viz.plots import summary_figure

    fig = summary_figure(res, out / "bar_path.png", title=f"{src.name} - {res.analysis.lift.replace('_', ' ')}")
    written = [md, js, fig]
    if not getattr(args, "no_keyframes", False):
        from .viz.keyframes import contact_sheet

        written.append(contact_sheet(video.frames(src), out / "keyframes.jpg", res, bar, pose))
    if getattr(args, "review", False):
        written += _review(out, getattr(args, "review_model", None))
    if not args.no_video:
        from .viz.overlay import render

        written.append(render(video.frames(src), out / "overlay.mp4", meta.fps, res, bar, pose))
    if args.cloud:
        from .viz.scene3d import log_scene

        if body is None and (out / "body3d.npz").exists():  # from an earlier run with --body3d: shown, not measured from
            from . import body3d as body3d_pass

            try:
                body = body3d_pass.load(out / "body3d.npz")
            except (body3d_pass.Body3DError, OSError, ValueError, KeyError, zipfile.BadZipFile):
                body = None
        written.append(log_scene(src, out / "scene.rrd", res, bar, pose, every=args.cloud_every, device=args.device,
                                 spawn=args.show, body3d=body, title=src.name, camera=lens))

    if getattr(args, "quiet", False):
        print(f"  {res.analysis.lift} ({source}): {len(res.analysis.reps)} reps -> {out}")
        return 0
    print(f"lift: {res.analysis.lift.replace('_', ' ')} ({source})")
    print()
    print(report.to_markdown(res, src.name))
    print("wrote:")
    for p in written:
        print(f"  {p}")
    return 0


def _fill_gaps(src: Path, out: Path, plates: list[BarTrack], pose: PoseTrack | None, fps: float, device: str, redo: bool):
    """Run (or reuse) the plate gap-filling pass: (the bar fused again, what was done), or None. Never fails the analysis."""
    from . import gapfill

    if not plates:
        print("plate gap filling skipped: these tracks were cached without separate plate tracks; pass --retrack-bar")
        return None
    ask = gapfill.request(plates, fps)
    if ask is None:
        print("plate gap filling skipped: a plate was detected in nearly every frame")
        return None
    saved = out / "gapfill.npz"
    try:
        got = None if redo else gapfill.answers(saved, ask)
        if got is not None:
            print(f"using cached plate gap filling ({saved})")
        else:
            print(f"plate gap filling over {int((ask.spans[:, 1] - ask.spans[:, 0] + 1).sum())} frames (this takes a few minutes)")
            got = gapfill.run(src, ask, saved, device, _to_stderr)
            sys.stderr.write("\n")
    except gapfill.GapFillError as e:
        print(f"plate gap filling skipped: {e}")
        return None
    better, outcome = gapfill.fill(plates, ask, got, fps)
    print(f"plate gap filling: {int(outcome.filled.sum())} of {outcome.wanted} frames without a plate filled")
    return fuse(better, pose, fps), outcome


def _to_stderr(line: str) -> None:
    sys.stderr.write(f"\r{line}   ")
    sys.stderr.flush()


def _body3d(src: Path, out: Path, res, pose: PoseTrack | None, fps: float, device: str, redo: bool, focal: float):
    """Run (or reuse) the 3D body pass over the frames inside lifts. A failure never fails the analysis."""
    from . import body3d

    if pose is None or not res.analysis.reps:
        print("3D body pass skipped: it needs pose and at least one rep")
        return None
    frames = body3d.lift_frames([(r.start, r.end) for r in res.analysis.reps], len(pose.conf), fps)
    saved = out / "body3d.npz"
    try:
        if saved.exists() and not redo:
            body = body3d.load(saved)
            if body3d.covers(body, frames):
                print(f"using cached 3D body joints ({saved})")
                return body
        print(f"3D body pass on {len(frames)} frames (this takes a few minutes)")
        body = body3d.run(src, pose, frames, saved, device, body3d.progress_to_stderr, focal)
        sys.stderr.write("\n")
        return body
    except body3d.Body3DError as e:
        print(f"3D body pass skipped: {e}")
        return None


def _review(out: Path, model: str | None) -> list[Path]:
    """Ask a vision model to check the keyframe sheet. A failed review never fails the analysis."""
    from . import review

    try:
        path = review.review_run(out, model)
    except review.ReviewError as e:
        print(f"review skipped: {e}")
        return []
    verdict = json.loads((out / "review.json").read_text(encoding="utf-8"))["review"]
    bad = review.problems(verdict)
    print(f"review: {'disagrees (' + '; '.join(bad) + ')' if bad else 'agrees with the analysis'}")
    return [path]


def review_cmd(args: argparse.Namespace) -> int:
    """Review runs that already exist: a run folder, or every run folder under a root."""
    root = Path(args.run)
    runs = [root] if (root / "analysis.json").exists() else sorted(p.parent for p in root.rglob("analysis.json"))
    if not runs:
        print(f"no analysed runs under {root}")
        return 1
    done = 0
    for out in runs:
        if (out / "review.json").exists() and not args.again:
            print(f"{out}: already reviewed (pass --again to redo)")
            continue
        print(f"{out}:")
        done += len(_review(out, args.model))
    return 0 if done or all((r / "review.json").exists() for r in runs) else 1


IN_PROCESS_ENV = "OLY_COACH_IN_PROCESS"  # set to 1 to analyse a batch's clips in the batch's own process
CRASH_LOG = "crash.log"
_EXIT_NAMES = {3221225477: "access violation", 3221225725: "stack overflow", 3221226505: "stack buffer overrun",
               -11: "segmentation fault", 139: "segmentation fault", -9: "killed", 137: "killed"}


class ClipError(Exception):
    """What `analyze` raised in a clip's own process, as text."""


class Crashed(Exception):
    """A clip's analysis took its process down (a fault in native code, or the system killed it)."""


def _child_command(job: Path) -> list[str]:
    return [sys.executable, "-m", "oly_coach.cli", "_clip", str(job)]


def _analyze_apart(ns: argparse.Namespace, tries: int = 2) -> None:
    """Run `analyze` for one clip in a process of its own, so that a crash there costs that clip and not the batch.

    A fault in a native library cannot be caught from Python; it ends the process. The child
    writes where it was to `crash.log` in the clip's folder. Such faults have been intermittent,
    so the clip is tried once more before it is given up on. Raises what `analyze` raised, or
    `Crashed`.
    """
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        with tempfile.TemporaryDirectory() as tmp:
            job, result = Path(tmp) / "job.json", Path(tmp) / "result.json"
            job.write_text(json.dumps({"args": vars(ns), "result": str(result)}), encoding="utf-8")
            code = subprocess.run(_child_command(job), env={**os.environ, "PYTHONUNBUFFERED": "1"}, check=False).returncode
            answer = json.loads(result.read_text(encoding="utf-8")) if result.exists() else None
        if answer is not None:
            (out / CRASH_LOG).unlink(missing_ok=True)
            if "unsupported" in answer:
                raise Unsupported(*answer["unsupported"])
            if "error" in answer:
                raise ClipError(answer["error"])
            return
        what = _EXIT_NAMES.get(code, "the process ended early")
        print(f"  the analysis crashed ({what}, exit code {code})" + ("; trying once more" if attempt < tries else ""))
    raise Crashed(f"crashed ({what}, exit code {code}); where it was is in {out / CRASH_LOG}")


def _clip(args: argparse.Namespace) -> int:
    """Hidden command: analyse the one clip described in a job file written by `batch`."""
    import faulthandler
    import traceback

    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    ns = argparse.Namespace(**job["args"])
    answer: dict = {"ok": True}
    with (Path(ns.out) / CRASH_LOG).open("w", encoding="utf-8") as log:
        faulthandler.enable(log, all_threads=True)
        try:
            analyze(ns)
        except Unsupported as e:
            answer = {"unsupported": [e.exercise, e.prob]}
        except Exception as e:  # noqa: BLE001 - reported to the batch, which carries on
            traceback.print_exc()
            answer = {"error": f"{type(e).__name__}: {e}"}
        faulthandler.disable()
    Path(job["result"]).write_text(json.dumps(answer), encoding="utf-8")
    return 0


def batch(args: argparse.Namespace) -> int:
    """Analyse every video under a folder, using file names for the lift type, and write an index."""
    import traceback

    root = Path(args.folder)
    out_root = Path(args.out) if args.out else Path("runs") / root.name
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv", ".avi"))
    if args.match:
        files = [p for p in files if args.match.lower() in str(p.relative_to(root)).lower()]
    files = files[: args.limit] if args.limit else files
    rows = []
    crashed = 0
    run_clip = analyze if args.in_process or os.environ.get(IN_PROCESS_ENV) == "1" else _analyze_apart
    bar_now = _track_settings(argparse.Namespace(no_pose=False, pose_model=args.pose_model, classical=False))[0]["bar"]
    for i, src in enumerate(files, 1):
        rel = src.relative_to(root)
        clip = parse_name(src)
        out = out_root / rel.with_suffix("")
        print(f"\n[{i}/{len(files)}] {rel}")
        if clip.recognised and clip.lift is None:
            rows.append((rel, clip.exercise, clip, None, "skipped: no analysis for this exercise yet"))
            print("  skipped: no analysis for this exercise yet")
            continue
        try:
            stale = args.update_tracks and _bar_out_of_date(out / "tracks.npz", bar_now)
            unfinished = (out / CRASH_LOG).exists()  # left by a run that crashed or was stopped in this clip
            if not (out / "analysis.json").exists() or args.retrack or args.retrack_bar or args.again or stale or unfinished:
                run_clip(argparse.Namespace(
                    video=str(src), out=str(out), lift=None, height_cm=args.height_cm, device=args.device,
                    pose_model=args.pose_model, no_pose=False, no_video=args.no_video, retrack=args.retrack,
                    retrack_bar=args.retrack_bar or stale,
                    no_keyframes=args.no_keyframes,
                    cloud=False, cloud_every=2, show=False, quiet=True, classical=False,
                    no_classifier=args.no_classifier, skip_unsupported=True,
                    review=args.review, review_model=args.review_model, body3d=args.body3d,
                    fill_gaps=args.fill_gaps, focal_px=args.focal_px))
            d = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
            rows.append((rel, clip.exercise, clip, d, ""))
        except Unsupported as e:
            rows.append((rel, f"{e.exercise} (classifier, {e.prob:.2f})", clip, None,
                         "skipped: no analysis for this exercise yet"))
            print(f"  skipped: the classifier reads this as a {e.exercise} ({e.prob:.2f}); no analysis for it yet")
        except Crashed as e:
            crashed += 1
            print(f"  failed: {e}")
            rows.append((rel, clip.exercise, clip, None, f"failed: {e}"))
        except Exception as e:  # noqa: BLE001 - one bad clip should not stop a whole session
            if isinstance(e, ClipError):
                print(f"  failed: {e}")  # its traceback was printed by the clip's own process
            else:
                traceback.print_exc()
            rows.append((rel, clip.exercise, clip, None, f"failed: {e}" if isinstance(e, ClipError) else f"failed: {type(e).__name__}: {e}"))

    lines = [f"# {root.name}", "", "| clip | lift | load | reps | peak speed (m/s) | flags | notes |", "|---|---|---|---|---|---|---|"]
    for rel, exercise, clip, d, problem in rows:
        if d is None:
            lines.append(f"| {rel.as_posix()} | {exercise} | {clip.load_text} |  |  |  | {problem} |")
            continue
        learned = [re.search(r"\((\d\.\d+)\)\.$", n) for n in d["notes"] if n.startswith(_CLASSIFIER_NOTE)]
        origin = f" (classifier, {learned[0].group(1)})" if learned and learned[0] else ""
        speeds = [r["metrics"].get("peak_velocity_mps", r["metrics"].get("peak_concentric_velocity_mps",
                  r["metrics"].get("jerk_peak_velocity_mps"))) for r in d["reps"]]
        flags = sorted({f["code"] for r in d["reps"] for f in r["findings"] if f["severity"] in ("warn", "fault")})
        note = "UNRELIABLE" if any(n.startswith("UNRELIABLE") for n in d["notes"]) else ""
        reviewed = out_root / rel.with_suffix("") / "review.json"
        if reviewed.exists():
            from . import review

            bad = review.problems(json.loads(reviewed.read_text(encoding="utf-8"))["review"])
            note = "; ".join(filter(None, [note, "review: " + ("; ".join(bad) if bad else "agrees")]))
        lines.append(f"| [{rel.as_posix()}](<{rel.with_suffix('').as_posix()}/report.md>) | {d['lift'].replace('_', ' ')}{origin} | "
                     f"{clip.load_text} | {_rep_count(d['reps'])} | {', '.join(f'{v:.2f}' for v in speeds if v is not None)} | "
                     f"{', '.join(flags)} | {note} |")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out_root / 'index.md'}")
    if crashed:
        print(f"{crashed} clip(s) crashed and were left as they were. Run the same command again to redo them; "
              "the clips that finished are not redone.")
    return 1 if crashed else 0


def _rep_count(reps: list[dict]) -> str:
    """Completed reps for the index, with failed attempts named apart."""
    failed = sum(bool(r.get("failed")) for r in reps)
    return f"{len(reps) - failed}" + (f" + {failed} failed" if failed else "")


def view(args: argparse.Namespace) -> int:
    """Open a run's viewer recording: clip, point cloud, body model and coaching side by side."""
    target = Path(args.run)
    scene = target if target.suffix == ".rrd" else target / "scene.rrd"
    if not scene.exists():
        print(f"{scene} does not exist. Build it with: oly-coach analyze <video> --cloud --out {target}"
              "  (add --body3d for the body model)", file=sys.stderr)
        return 1
    return subprocess.run(_viewer_command(scene), check=False).returncode


def _viewer_command(scene: Path) -> list[str]:
    return [sys.executable, "-m", "rerun", str(scene)]


def serve_cmd(args: argparse.Namespace) -> int:
    """Browse finished runs, and start new ones, in the web UI."""
    from .web.server import serve

    return serve(args.folder, args.videos, args.port, args.open)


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
    a.add_argument("--focal-px", type=float, help="the camera's focal length in pixels of the video (default: 0.86 of its longer side). Kept with the clip; 0 forgets it")
    a.add_argument("--device", default="auto", help="auto | directml | cuda | cpu")
    a.add_argument("--pose-model", default="balanced", choices=("lightweight", "balanced", "performance"))
    a.add_argument("--no-pose", action="store_true", help="bar only; skips body checks")
    a.add_argument("--no-video", action="store_true", help="skip the annotated overlay video")
    a.add_argument("--no-keyframes", action="store_true", help="skip the contact sheet of each rep's key frames")
    a.add_argument("--retrack", action="store_true", help="ignore cached tracks")
    a.add_argument("--retrack-bar", action="store_true", help="track the bar again but keep the cached pose")
    a.add_argument("--classical", action="store_true", help="do not use the learned plate detector even if present")
    a.add_argument("--no-classifier", action="store_true", help="do not use the learned lift classifier even if present")
    a.add_argument("--cloud", action="store_true", help="also build a 3D point-cloud recording (scene.rrd) for Rerun")
    a.add_argument("--cloud-every", type=int, default=2, help="use every Nth frame for the point cloud")
    a.add_argument("--show", action="store_true", help="open the Rerun viewer when the recording is ready")
    a.add_argument("--fill-gaps", action="store_true",
                   help="follow the plates through frames the detector missed with a video segmentation model (needs tools/gapfill)")
    a.add_argument("--body3d", action="store_true",
                   help="read leg and trunk angles from a 3D body model (needs the tools/body3d environment)")
    a.add_argument("--review", action="store_true",
                   help="send keyframes.jpg to a vision model via OpenRouter to check the reps (needs OPENROUTER_API_KEY)")
    a.add_argument("--review-model", help="OpenRouter model id for --review")
    a.set_defaults(fn=analyze, quiet=False)
    b = sub.add_parser("batch", help="analyse every video under a folder; lift types come from the file names")
    b.add_argument("folder")
    b.add_argument("--out", help="output root (default runs/<folder name>)")
    b.add_argument("--match", help="only files whose path contains this text")
    b.add_argument("--limit", type=int, help="stop after this many files")
    b.add_argument("--height-cm", type=float)
    b.add_argument("--focal-px", type=float, help="the camera's focal length in pixels of the video (default: 0.86 of its longer side). Kept with the clip; 0 forgets it")
    b.add_argument("--device", default="auto")
    b.add_argument("--pose-model", default="balanced", choices=("lightweight", "balanced", "performance"))
    b.add_argument("--no-video", action="store_true")
    b.add_argument("--no-keyframes", action="store_true")
    b.add_argument("--retrack", action="store_true")
    b.add_argument("--retrack-bar", action="store_true", help="track the bar again but keep each clip's cached pose")
    b.add_argument("--update-tracks", action="store_true",
                   help="track the bar again only in clips whose tracks were cached by an older version")
    b.add_argument("--again", action="store_true", help="analyse clips that already have results again, from their cached tracks")
    b.add_argument("--no-classifier", action="store_true")
    b.add_argument("--fill-gaps", action="store_true", help="also run the plate gap-filling pass on each clip")
    b.add_argument("--body3d", action="store_true", help="also run the 3D body pass on each clip")
    b.add_argument("--review", action="store_true", help="also review each clip's keyframes via OpenRouter")
    b.add_argument("--review-model")
    b.add_argument("--in-process", action="store_true",
                   help="analyse every clip in this process instead of one process per clip (a crash then ends the batch)")
    b.set_defaults(fn=batch)
    v = sub.add_parser("view", help="open a run's viewer: clip, point cloud, body model and coaching side by side")
    v.add_argument("run", help="a run folder made with analyze --cloud, or a scene.rrd file")
    v.set_defaults(fn=view)
    s = sub.add_parser("serve", help="browse finished runs in a web page on this machine, and analyse more clips from it")
    s.add_argument("folder", nargs="?", default="runs", help="a folder of runs, as written by batch, or a single run folder (default runs)")
    s.add_argument("--videos", help="a folder of clips, laid out like the runs: to analyse from the page, and for runs that do not record their video")
    s.add_argument("--port", type=int, help="port on 127.0.0.1 (default: the first free one from 8421)")
    s.add_argument("--open", action="store_true", help="open the page in the default browser")
    s.set_defaults(fn=serve_cmd)
    c = sub.add_parser("_clip")  # what batch starts for each clip; not for use by hand
    c.add_argument("job")
    c.set_defaults(fn=_clip)
    r = sub.add_parser("review", help="check finished runs with a vision model via OpenRouter (needs OPENROUTER_API_KEY)")
    r.add_argument("run", help="a run folder, or a folder of run folders")
    r.add_argument("--model", help="OpenRouter model id (default: $OLY_COACH_REVIEW_MODEL, else the built-in default)")
    r.add_argument("--again", action="store_true", help="redo runs that already have a review")
    r.set_defaults(fn=review_cmd)
    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except (NoPlate, camera.BadFocal) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
