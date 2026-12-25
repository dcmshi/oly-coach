"""Regression test bed: run oly-coach over real clips and score it against what a human saw.

    uv run python testbed/run.py                       # testbed/manifest.json -> testbed/out/
    uv run python testbed/run.py --limit 5 --retrack

For every clip in the manifest this
  1. tracks the lifter and bar exactly as `oly-coach analyze` does (it calls the CLI), unless
     tracks are already cached under the output folder;
  2. classifies the lift from the tracks alone, ignoring the file name ("detected");
  3. counts reps, analysing the clip as the lift the manifest says it is (so a wrong
     classification is not counted a second time as a wrong rep count);
  4. records plate visibility, the UNRELIABLE flag and timings.
It then writes scorecard.md and scorecard.json with the totals.

This is not a pytest suite and is not run in CI: it needs your own footage, and with pose
enabled it needs the pose model and is much faster on a GPU. See testbed/README.md.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------- manifest


def load_manifest(path: Path) -> list[dict[str, Any]]:
    """Entries as {"video", "lift", "reps", "notes"}; relative video paths are relative to the manifest."""
    from oly_coach.types import LIFTS

    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data["clips"] if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError(f"{path}: expected a JSON list of clips")
    out = []
    for i, e in enumerate(entries):
        if not isinstance(e, dict) or not e.get("video"):
            raise ValueError(f"{path}: entry {i} has no \"video\"")
        lift, reps = e.get("lift"), e.get("reps")
        if lift is not None and lift not in LIFTS:
            raise ValueError(f"{path}: entry {i} ({e['video']}): lift must be null or one of {', '.join(LIFTS)}")
        if reps is not None and (isinstance(reps, bool) or not isinstance(reps, int) or reps < 0):
            raise ValueError(f"{path}: entry {i} ({e['video']}): reps must be null or a whole number")
        video = Path(e["video"]).expanduser()
        if not video.is_absolute():
            video = path.parent / video
        out.append({"video": video, "lift": lift, "reps": reps, "notes": e.get("notes") or "",
                    "height_cm": e.get("height_cm")})
    return out


def clip_dir(out_root: Path, video: Path) -> Path:
    """A stable folder per clip: readable name plus a hash of the full path, so same-named clips do not collide."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", video.stem).strip("_")[:60] or "clip"
    digest = hashlib.sha1(str(video.resolve()).lower().encode("utf-8")).hexdigest()[:8]
    return out_root / "clips" / f"{stem}-{digest}"


# --------------------------------------------------------------------- one clip


def ensure_tracks(video: Path, out: Path, opts: argparse.Namespace) -> tuple[float, bool]:
    """Track the clip through the CLI unless tracks.npz is cached. Returns (seconds spent, whether it was cached)."""
    from oly_coach import cli

    if (out / "tracks.npz").exists() and not opts.retrack:
        return 0.0, True
    out.mkdir(parents=True, exist_ok=True)
    argv = ["analyze", str(video), "--out", str(out), "--device", opts.device, "--pose-model", opts.pose_model]
    argv += ["--retrack"] if opts.retrack else []
    argv += ["--no-pose"] if opts.no_pose else []
    argv += ["--classical"] if opts.classical else []
    argv += [] if opts.video else ["--no-video"]
    start = time.perf_counter()
    # The CLI prints the whole report; keep that in a log next to the outputs. Progress stays on stderr.
    with (out / "run.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        code = cli.main(argv)
    if code != 0:
        raise RuntimeError(f"oly-coach analyze exited with code {code}")
    return time.perf_counter() - start, False


def load_tracks(out: Path):
    """The cached tracks, read the way cli.analyze reads them."""
    from oly_coach.types import BarTrack, PoseTrack

    z = np.load(out / "tracks.npz")
    bar = BarTrack(z["bar_xy"], z["bar_r"], z["bar_conf"], z.get("bar_aspect"))
    pose = PoseTrack(z["pose_xy"], z["pose_conf"]) if "pose_xy" in z else None
    return bar, pose


def _visibility(bar, reps) -> tuple[float, float | None]:
    """Fraction of frames with a plate actually detected: over the clip, and inside the reps."""
    seen = bar.conf > 0.5
    in_rep = np.zeros(len(bar), dtype=bool)
    for r in reps:
        in_rep[r.start: r.end + 1] = True
    return float(seen.mean()) if len(seen) else 0.0, float(seen[in_rep].mean()) if in_rep.any() else None


def evaluate_clip(entry: dict[str, Any], out_root: Path, opts: argparse.Namespace) -> dict[str, Any]:
    """Run one clip and compare it with the manifest. Never raises: failures are recorded in the row."""
    from oly_coach import video as video_io
    from oly_coach.analysis import analyse
    from oly_coach.meta import parse_name

    video: Path = entry["video"]
    out = clip_dir(out_root, video)
    row: dict[str, Any] = {
        "video": str(video), "name": video.name, "out": str(out), "status": "ok", "error": "",
        "expected_lift": entry["lift"], "expected_reps": entry["reps"], "notes": entry["notes"],
        "name_lift": parse_name(video).lift,
        "detected_lift": None, "lift_ok": None, "reps": None, "reps_blind": None, "rep_error": None, "reps_ok": None,
        "analysed_as": None, "unreliable": None, "plate_visible": None, "plate_visible_in_reps": None,
        "visibility_note": "", "view_aspect": None, "has_pose": None, "frames": None, "fps": None,
        "track_s": None, "analyse_s": None, "cached": None,
    }
    try:
        if not video.exists():
            row.update(status="missing", error="video file not found")
            return row
        meta = video_io.probe(video)
        row.update(frames=meta.n_frames, fps=round(meta.fps, 3))
        row["track_s"], row["cached"] = ensure_tracks(video, out, opts)
        bar, pose = load_tracks(out)
        height_cm = entry.get("height_cm") or opts.height_cm
        height_m = height_cm / 100 if height_cm else None

        start = time.perf_counter()
        blind = analyse(bar, meta.fps, pose, lift=None, height_m=height_m)
        expected = entry["lift"]
        scored = blind
        if expected is not None and expected != blind.analysis.lift:
            scored = analyse(bar, meta.fps, pose, lift=expected, height_m=height_m)
        row["analyse_s"] = time.perf_counter() - start

        an = scored.analysis
        row.update(
            detected_lift=blind.analysis.lift, reps_blind=len(blind.analysis.reps),
            analysed_as=an.lift, reps=len(an.reps), has_pose=pose is not None,
            unreliable=any(n.startswith("UNRELIABLE") for n in an.notes),
            view_aspect=round(bar.view_aspect(), 3),
        )
        row["plate_visible"], row["plate_visible_in_reps"] = _visibility(bar, an.reps)
        row["visibility_note"] = next((n for n in an.notes if n.startswith(("UNRELIABLE", "A plate was visible"))), "")
        if expected is not None:
            row["lift_ok"] = blind.analysis.lift == expected
        if entry["reps"] is not None:
            row["rep_error"] = len(an.reps) - entry["reps"]
            row["reps_ok"] = row["rep_error"] == 0
        (out / "testbed.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    except Exception as e:  # noqa: BLE001 - one bad clip must not stop the run
        row.update(status="failed", error=f"{type(e).__name__}: {e}")
        with contextlib.suppress(OSError):
            out.mkdir(parents=True, exist_ok=True)
            (out / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
    return row


# -------------------------------------------------------------------- scorecard


def _rate(hits: int, total: int) -> float | None:
    return hits / total if total else None


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals over the run. A clip that failed or is missing counts as a miss wherever it had an expectation."""
    ran = [r for r in rows if r["status"] == "ok"]
    with_lift = [r for r in rows if r["expected_lift"] is not None]
    with_reps = [r for r in rows if r["expected_reps"] is not None]
    rep_errors = [abs(r["rep_error"]) for r in with_reps if r["rep_error"] is not None]
    per_lift = {}
    for lift in sorted({r["expected_lift"] for r in with_lift}):
        mine = [r for r in with_lift if r["expected_lift"] == lift]
        mine_reps = [r for r in mine if r["expected_reps"] is not None]
        errs = [abs(r["rep_error"]) for r in mine_reps if r["rep_error"] is not None]
        per_lift[lift] = {
            "clips": len(mine),
            "lift_correct": sum(bool(r["lift_ok"]) for r in mine),
            "rep_labelled": len(mine_reps),
            "rep_exact": sum(bool(r["reps_ok"]) for r in mine_reps),
            "rep_mae": float(np.mean(errs)) if errs else None,
        }
    confusion = Counter((r["expected_lift"], r["detected_lift"] or r["status"]) for r in with_lift)
    return {
        "clips": len(rows),
        "ran": len(ran),
        "failed": sum(r["status"] == "failed" for r in rows),
        "missing": sum(r["status"] == "missing" for r in rows),
        "lift_labelled": len(with_lift),
        "lift_correct": sum(bool(r["lift_ok"]) for r in with_lift),
        "lift_accuracy": _rate(sum(bool(r["lift_ok"]) for r in with_lift), len(with_lift)),
        "rep_labelled": len(with_reps),
        "rep_exact": sum(bool(r["reps_ok"]) for r in with_reps),
        "rep_exact_rate": _rate(sum(bool(r["reps_ok"]) for r in with_reps), len(with_reps)),
        "rep_mae": float(np.mean(rep_errors)) if rep_errors else None,
        "rep_mae_clips": len(rep_errors),
        "unreliable": sum(bool(r["unreliable"]) for r in ran),
        "mean_plate_visible_in_reps": (
            float(np.mean([r["plate_visible_in_reps"] for r in ran if r["plate_visible_in_reps"] is not None]))
            if any(r["plate_visible_in_reps"] is not None for r in ran) else None),
        "track_s": float(sum(r["track_s"] or 0.0 for r in rows)),
        "analyse_s": float(sum(r["analyse_s"] or 0.0 for r in rows)),
        "per_lift": per_lift,
        "confusion": [{"expected": e, "detected": d, "clips": n} for (e, d), n in sorted(confusion.items())],
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _cell(text: Any) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def to_markdown(rows: list[dict[str, Any]], totals: dict[str, Any], header: dict[str, Any]) -> str:
    t = totals
    lines = [
        "# oly-coach test bed scorecard", "",
        f"Run {header['started']} - manifest `{header['manifest']}` - {header['settings']}", "",
        "## Totals", "",
        "| measure | value | over |", "|---|---|---|",
        f"| lift type accuracy | {_pct(t['lift_accuracy'])} | {t['lift_correct']}/{t['lift_labelled']} clips with an expected lift |",
        f"| rep count exact match | {_pct(t['rep_exact_rate'])} | {t['rep_exact']}/{t['rep_labelled']} clips with an expected count |",
        f"| mean absolute rep error | {'n/a' if t['rep_mae'] is None else format(t['rep_mae'], '.2f')} | "
        f"{t['rep_mae_clips']} clips that ran and have an expected count |",
        f"| flagged UNRELIABLE | {t['unreliable']} | {t['ran']} clips that ran |",
        f"| mean plate visibility inside reps | {_pct(t['mean_plate_visible_in_reps'])} | clips with at least one rep |",
        f"| failed / missing | {t['failed']} / {t['missing']} | {t['clips']} clips |",
        f"| time | {t['track_s']:.0f} s tracking, {t['analyse_s']:.1f} s analysis | |",
        "",
        "Lift type is judged on what the tracks alone say (the file name is not used). Reps are counted with the clip",
        "analysed as the lift the manifest gives, so a wrong lift type is not also counted as a wrong rep count; the",
        "`blind` column is the count under the detected lift. A clip that failed or is missing counts as a miss.",
    ]
    if t["per_lift"]:
        lines += ["", "## By lift", "", "| lift | clips | lift correct | reps exact | rep MAE |", "|---|---|---|---|---|"]
        for lift, p in t["per_lift"].items():
            mae = "n/a" if p["rep_mae"] is None else f"{p['rep_mae']:.2f}"
            lines.append(f"| {lift} | {p['clips']} | {p['lift_correct']}/{p['clips']} | "
                         f"{p['rep_exact']}/{p['rep_labelled']} | {mae} |")
    wrong = [c for c in t["confusion"] if c["expected"] != c["detected"]]
    if wrong:
        lines += ["", "## Lift type confusions", "", "| expected | detected | clips |", "|---|---|---|"]
        lines += [f"| {c['expected']} | {c['detected']} | {c['clips']} |" for c in wrong]

    lines += ["", "## Clips", "",
              "| # | clip | expected | detected | lift | reps exp | reps | blind | err | plate in reps | plate overall | "
              "pose | flags | track s | notes |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    mark = {True: "ok", False: "**WRONG**", None: ""}
    for i, r in enumerate(rows, 1):
        flags = [f for f, on in (("UNRELIABLE", r["unreliable"]),
                                 ("oblique", r["view_aspect"] is not None and r["view_aspect"] < 0.85)) if on]
        notes = "; ".join(x for x in (r["status"] if r["status"] != "ok" else "", r["error"], r["notes"]) if x)
        err = "" if r["rep_error"] is None else ("ok" if r["rep_error"] == 0 else f"**{r['rep_error']:+d}**")
        track = "" if r["track_s"] is None else ("cached" if r["cached"] else f"{r['track_s']:.1f}")
        cells = [
            i, r["name"], r["expected_lift"] or "", r["detected_lift"] or "", mark[r["lift_ok"]],
            "" if r["expected_reps"] is None else r["expected_reps"], "" if r["reps"] is None else r["reps"],
            "" if r["reps_blind"] is None else r["reps_blind"], err,
            "" if r["plate_visible_in_reps"] is None else _pct(r["plate_visible_in_reps"]),
            "" if r["plate_visible"] is None else _pct(r["plate_visible"]),
            {True: "yes", False: "no", None: ""}[r["has_pose"]], ", ".join(flags), track, notes,
        ]
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="See testbed/README.md.")
    p.add_argument("--manifest", type=Path, default=HERE / "manifest.json",
                   help="JSON list of {video, lift, reps, notes} (default: testbed/manifest.json)")
    p.add_argument("--out", type=Path, default=HERE / "out", help="output folder (default: testbed/out)")
    p.add_argument("--limit", type=int, help="only the first N clips")
    p.add_argument("--match", help="only clips whose path contains this text (case-insensitive)")
    p.add_argument("--retrack", action="store_true", help="ignore cached tracks and track every clip again")
    p.add_argument("--no-pose", action="store_true", help="bar only: no pose model (much weaker; for smoke tests)")
    p.add_argument("--classical", action="store_true", help="do not use the learned plate detector even if present")
    p.add_argument("--video", action="store_true", help="also render overlay.mp4 for each clip that is tracked")
    p.add_argument("--device", default="auto", help="auto | directml | cuda | cpu")
    p.add_argument("--pose-model", default="balanced", choices=("lightweight", "balanced", "performance"))
    p.add_argument("--height-cm", type=float, help="lifter's height, for clips whose entry has no height_cm")
    return p


def main(argv: list[str] | None = None) -> int:
    opts = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    if not opts.manifest.exists():
        print(f"manifest not found: {opts.manifest}\n"
              "Copy testbed/manifest.example.json to testbed/manifest.json, or build one with\n"
              "  uv run python testbed/make_manifest.py <folder of videos>", file=sys.stderr)
        return 2
    try:
        entries = load_manifest(opts.manifest)
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"bad manifest: {e}", file=sys.stderr)
        return 2
    if opts.match:
        entries = [e for e in entries if opts.match.lower() in str(e["video"]).lower()]
    if opts.limit:
        entries = entries[: opts.limit]

    started = datetime.now().isoformat(timespec="seconds")
    settings = ", ".join(s for s in (
        "bar only (no pose)" if opts.no_pose else f"pose {opts.pose_model}",
        "classical plate tracking" if opts.classical else "learned plate detector if present",
        f"device {opts.device}", "retrack" if opts.retrack else "") if s)
    rows = []
    for i, entry in enumerate(entries, 1):
        print(f"[{i}/{len(entries)}] {entry['video'].name}", flush=True)
        row = evaluate_clip(entry, opts.out, opts)
        rows.append(row)
        if row["status"] != "ok":
            print(f"    {row['status']}: {row['error']}")
            continue
        lift = "" if row["lift_ok"] is None else (" ok" if row["lift_ok"] else f" WRONG (expected {row['expected_lift']})")
        reps = "" if row["rep_error"] is None else (" ok" if row["reps_ok"] else f" WRONG (expected {row['expected_reps']})")
        print(f"    lift {row['detected_lift']}{lift}; reps {row['reps']}{reps}"
              + ("; UNRELIABLE" if row["unreliable"] else "")
              + ("" if row["cached"] else f"; tracked in {row['track_s']:.1f} s"))

    totals = summarise(rows)
    header = {"started": started, "manifest": str(opts.manifest), "settings": settings}
    opts.out.mkdir(parents=True, exist_ok=True)
    (opts.out / "scorecard.json").write_text(
        json.dumps({**header, "totals": totals, "clips": rows}, indent=2, default=float), encoding="utf-8")
    (opts.out / "scorecard.md").write_text(to_markdown(rows, totals, header), encoding="utf-8")
    print(f"\nlift type {_pct(totals['lift_accuracy'])} ({totals['lift_correct']}/{totals['lift_labelled']}), "
          f"reps exact {_pct(totals['rep_exact_rate'])} ({totals['rep_exact']}/{totals['rep_labelled']}), "
          f"rep MAE {'n/a' if totals['rep_mae'] is None else format(totals['rep_mae'], '.2f')}, "
          f"{totals['failed']} failed, {totals['missing']} missing")
    print(f"wrote {opts.out / 'scorecard.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
