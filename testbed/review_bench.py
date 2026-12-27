"""Build a benchmark for the keyframe reviewers: sheets with planted errors, so the truth is known.

    uv run python testbed/review_bench.py runs/session --videos path/to/session --out runs/review_bench

Takes finished runs whose analysis is right (check that first, with `check_truth.py`) and writes,
for each clip it picks, the correct sheet and one or two altered ones to
<out>/<clip id>/<variant>/ as keyframes.jpg + analysis.json:

    correct     the analysis as it is
    missed      one real rep taken out
    invented    a rep added over a stretch where no lift happens, with the event spacing of a real one
    wrong_lift  another lift type declared, reps as they are
    shifted     one rep whose events are squeezed into its first part, so that the "catch" of a pull shows
                the bar at the hips, the "bottom" of a squat a lifter still near the top, the "catch" of
                a jerk the dip

The truth goes to <out>/truth.json in the format `compare_reviewers.py` reads, with two more
fields: `kind` (the variant) and `rep` (the rep the error was planted in, where it is in one).
<out>/sources.json says which run each clip id stands for. Nothing is tracked again: the bar and
pose come from each run's tracks.npz, the frames from the video, and the run folders are only read.

LOOK AT THE SHEETS before using them. Leave out what a careful person could not judge, or a
"correct" clip whose events are off, with --drop (e.g. --drop c07 c12/invented); the same
arguments always build the same benchmark.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oly_coach import video
from oly_coach.analysis import Result
from oly_coach.cli import _cached_plates
from oly_coach.kinematics import BarKinematics, bar_kinematics
from oly_coach.trackers.barbell import fuse
from oly_coach.trackers.pose import only_the_lifter
from oly_coach.types import LIFTS, BarTrack, LiftAnalysis, PoseTrack, RepAnalysis
from oly_coach.viz.keyframes import contact_sheet, wanted

PLANTED = ("missed", "invented", "wrong_lift", "shifted")
CALLED = {"back_squat": "front_squat", "front_squat": "back_squat", "snatch": "clean", "clean": "snatch",
          "clean_and_jerk": "snatch", "jerk": "push_press", "push_press": "jerk"}
VIDEO_TYPES = (".mp4", ".mov", ".webm", ".mkv", ".avi")
# Notes that say what the lift is or what was thrown away would give a planted error away. Only these are kept,
# in every variant alike.
NEUTRAL_NOTES = ("Camera is about", "Scale check", "A plate was visible", "The bar reached the top edge")

Reps = list[dict[str, Any]]


# ------------------------------------------------------------------ planting


def renumbered(reps: Reps) -> Reps:
    return [r | {"index": i} for i, r in enumerate(sorted(reps, key=lambda r: r["start"]), 1)]


def from_floor(rep: dict[str, Any]) -> bool:
    return "liftoff" in rep["events"]


def missed(reps: Reps, rng: random.Random) -> tuple[Reps, int] | None:
    """One rep taken out: (the rest, the number it had). A lift from the floor where there is one, as it is the plainer miss."""
    if len(reps) < 2:
        return None
    out = rng.choice([r for r in reps if from_floor(r)] or reps)
    return renumbered([r for r in reps if r is not out]), out["index"]


def busy(y: np.ndarray, reps: Reps, fps: float) -> np.ndarray:
    """Frames that belong to a real rep: from just before it to a second after the bar is back where it started."""
    mask = np.zeros(len(y), bool)
    for r in reps:
        lifted = float(np.nanmax(y[r["start"]: r["end"] + 1]) - y[r["start"]])
        back = np.flatnonzero(y[r["end"]:] < y[r["start"]] + 0.15 * lifted)
        down = r["end"] + (int(back[0]) if len(back) else len(y))
        if "bottom" in r["events"]:  # a squat ends where it began
            down = r["end"]
        mask[max(0, r["start"] - int(0.7 * fps)): down + int(fps)] = True
    return mask


def invented(reps: Reps, y: np.ndarray, fps: float, rng: random.Random) -> tuple[Reps, int] | None:
    """A rep added where nothing is lifted: (all reps, its number). Half the time where the bar track moves most
    (picking up, walking, re-racking), which is what fools a program, and half the time anywhere (resting)."""
    if not reps:
        return None
    model = rng.choice([r for r in reps if from_floor(r)] or reps)
    length = model["end"] - model["start"]
    taken = busy(y, reps, fps)
    free = [s for s in range(0, len(y) - length - 1, 5) if not taken[s: s + length + 1].any()]
    if not free:
        return None
    liveliest = max(free, key=lambda s: float(np.ptp(y[s: s + length + 1])))
    start = liveliest if rng.random() < 0.5 else rng.choice(free)
    by = start - model["start"]
    fake = {"index": 0, "start": start, "end": start + length, "events": {k: v + by for k, v in model["events"].items()}}
    out = renumbered([*reps, fake])
    return out, next(r["index"] for r in out if r["start"] == start)


def wrong_lift(lift: str, reps: Reps) -> tuple[str, Reps] | None:
    """(another lift, the reps as the program would give them for it)."""
    if lift != "clean_and_jerk":
        return CALLED[lift], reps
    if not all(from_floor(r) for r in reps):  # a jerk on its own has no place in a snatch analysis
        return None
    pulls = [r | {"events": {k: v for k, v in r["events"].items() if not k.startswith("jerk_")}} for r in reps]
    return CALLED[lift], [r | {"end": r["events"]["recovery_end"]} for r in pulls]


def shifted(reps: Reps, rng: random.Random) -> tuple[Reps, int] | None:
    """One rep with its events squeezed towards its start, still in order: (all reps, its number)."""
    if not reps:
        return None
    rep = rng.choice(reps)
    ev = rep["events"]
    if "bottom" in ev:  # the bottom lands a third of the way down
        first, late, lands = "descent_start", "bottom", ev["descent_start"] + round((ev["bottom"] - ev["descent_start"]) / 3)
    elif from_floor(rep):  # the catch lands where the bar passes the hips
        first, late, lands = "liftoff", "catch", ev["peak_velocity"]
    else:
        first, late, lands = "jerk_dip_start", "jerk_catch", ev["jerk_dip_bottom"]
    if ev[late] <= lands:
        return None
    squeeze = (lands - ev[first]) / (ev[late] - ev[first])
    after = {k: v for k, v in ev.items() if from_floor(rep) and k.startswith("jerk_")}  # a jerk after the clean stays put
    events = {k: ev[first] + round((v - ev[first]) * squeeze) for k, v in ev.items() if k not in after} | after
    moved = rep | {"events": events, "end": max(events.values())}
    return [moved if r is rep else r for r in reps], rep["index"]


def plant(kind: str, lift: str, reps: Reps, y: np.ndarray, fps: float, rng: random.Random) -> tuple[str, Reps, dict[str, Any]] | None:
    """(declared lift, reps, truth) of one variant, or None where this clip does not lend itself to it."""
    sure = {"lift": lift, "real": [True] * len(reps), "missed": 0, "kind": kind}
    if kind == "correct":
        return lift, reps, sure
    if kind == "wrong_lift":
        other = wrong_lift(lift, reps)
        return (*other, sure) if other else None
    if kind == "missed":
        got = missed(reps, rng)
        return (lift, got[0], sure | {"real": [True] * len(got[0]), "missed": 1}) if got else None
    got = invented(reps, y, fps, rng) if kind == "invented" else shifted(reps, rng)
    if got is None:
        return None
    return lift, got[0], sure | {"real": [kind != "invented" or r["index"] != got[1] for r in got[0]], "rep": got[1]}


# ------------------------------------------------------------------ reading runs, writing sheets


def usable(analysis: dict[str, Any]) -> bool:
    """Runs to build on: a lift with an analysis, two or more reps, none of them a failed attempt, the bar tracked."""
    reps = analysis.get("reps", [])
    return (analysis.get("lift") in LIFTS and len(reps) >= 2 and not any(r.get("failed") for r in reps)
            and not any(n.startswith("UNRELIABLE") for n in analysis.get("notes", [])))


def pick(runs: dict[str, str], count: int) -> list[str]:
    """`count` of the runs (name -> lift), shared out evenly over the lifts and, within a lift, spread over the list."""
    by_lift: dict[str, list[str]] = {}
    for name, lift in sorted(runs.items()):
        by_lift.setdefault(lift, []).append(name)
    share = dict.fromkeys(by_lift, 0)
    while sum(share.values()) < min(count, len(runs)):
        lift = min((x for x in share if share[x] < len(by_lift[x])), key=lambda x: (share[x], -len(by_lift[x]), x))
        share[lift] += 1
    out = []
    for lift in sorted(by_lift):
        names, n = by_lift[lift], share[lift]
        out += [names[int((i + 0.5) * len(names) / n)] for i in range(n)]
    return out


def find_video(videos: Path, run: str) -> Path | None:
    return next((p for ext in VIDEO_TYPES if (p := videos / (run + ext)).exists()), None)


def tracks(run: Path, fps: float) -> tuple[BarTrack, PoseTrack | None, BarKinematics]:
    with np.load(run / "tracks.npz") as z:
        pose = only_the_lifter(PoseTrack(z["pose_xy"], z["pose_conf"]), fps) if "pose_xy" in z else None
        plates = _cached_plates(z)
        bar = fuse(plates, pose, fps) if plates else BarTrack(z["bar_xy"], z["bar_r"], z["bar_conf"], z.get("bar_aspect", None))
    return bar, pose, bar_kinematics(bar, fps)


def result(lift: str, reps: Reps, fps: float, k: BarKinematics) -> Result:
    made = [RepAnalysis(r["index"], r["start"], r["end"], dict(r["events"])) for r in reps]
    return Result(LiftAnalysis(lift, fps, k.m_per_px, k.facing, made), k, None, None)


def grab(path: Path, need: set[int]) -> dict[int, np.ndarray]:
    got: dict[int, np.ndarray] = {}
    for t, frame in enumerate(video.frames(path)):
        if t in need:
            got[t] = frame
        if t >= max(need):
            break
    return got


def build(runs: Path, videos: Path, out: Path, clips: int, planted: int, seed: int, drop: Iterable[str] = (),
          leave: Iterable[str] = ()) -> dict[str, Any]:
    """Write the benchmark; returns its truth. `leave` names runs not to use."""
    found = {p.parent.relative_to(runs).as_posix(): json.loads(p.read_text(encoding="utf-8")) for p in runs.rglob("analysis.json")}
    good = {name: a["lift"] for name, a in found.items()
            if name not in set(leave) and usable(a) and (runs / name / "tracks.npz").exists() and find_video(videos, name)}
    chosen, dropped = pick(good, clips), set(drop)
    truth: dict[str, Any] = {}
    sources: dict[str, str] = {}
    used: Counter[tuple[str, str]] = Counter()  # (lift, kind) -> how many so far, so that every lift gets every kind
    total: Counter[str] = Counter()
    for i, name in enumerate(chosen):
        clip, analysis = f"c{i + 1:02d}", found[name]
        path = find_video(videos, name)
        assert path is not None  # `good` only holds runs whose video was found
        lift, fps = analysis["lift"], float(analysis["fps"])
        reps: Reps = [{k: r[k] for k in ("index", "start", "end", "events")} for r in analysis["reps"]]
        bar, pose, k = tracks(runs / name, fps)
        variants = {"correct": plant("correct", lift, reps, k.y, fps, random.Random(0))}
        share = (i + 1) * planted // len(chosen) - i * planted // len(chosen)
        for kind in sorted(PLANTED, key=lambda x: (used[lift, x], total[x], PLANTED.index(x))):
            if len(variants) > share:
                break
            made = plant(kind, lift, reps, k.y, fps, random.Random(f"{seed}/{clip}/{kind}"))
            if made:
                variants[kind] = made
                used[lift, kind] += 1
                total[kind] += 1
        keep = {v: x for v, x in variants.items() if x and clip not in dropped and f"{clip}/{v}" not in dropped}
        if not keep:
            continue
        results = {v: result(x[0], x[1], fps, k) for v, x in keep.items()}
        frames = grab(path, {t for res in results.values() for t in wanted(res, len(bar.xy_px))})
        notes = [n for n in analysis.get("notes", []) if n.startswith(NEUTRAL_NOTES)]
        sources[clip] = name
        for v, (called, its_reps, its_truth) in keep.items():
            folder = out / clip / v
            folder.mkdir(parents=True, exist_ok=True)
            blank = np.zeros((1, 1, 3), np.uint8)  # contact_sheet counts frames and only looks at the ones it wants
            contact_sheet((frames.get(t, blank) for t in range(max(frames) + 1)), folder / "keyframes.jpg", results[v], bar, pose)
            (folder / "analysis.json").write_text(
                json.dumps({"lift": called, "fps": fps, "reps": its_reps, "notes": notes}, indent=1), encoding="utf-8")
            truth[f"{clip}/{v}"] = its_truth
        print(f"{clip}  {lift:15s} {len(reps)} reps: {', '.join(keep)}")
    if not truth:
        return truth
    (out / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    (out / "sources.json").write_text(json.dumps(sources, indent=1), encoding="utf-8")
    return truth


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", help="folder of finished runs whose analyses are right")
    ap.add_argument("--videos", required=True, help="folder of the videos, laid out like the runs")
    ap.add_argument("--out", default="runs/review_bench", help="where to write the benchmark (keep it out of git)")
    ap.add_argument("--clips", type=int, default=30)
    ap.add_argument("--planted", type=int, help="altered sheets in all (default 1.5 per clip, so 40%% of the sheets are correct)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop", nargs="*", default=[], metavar="ID", help="clips (c07) or variants (c12/invented) to leave out")
    ap.add_argument("--fresh-from", metavar="SOURCES", help="sources.json of an earlier benchmark: use none of its clips, "
                                                            "to test on new ones what was tuned on the old")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if (out / "truth.json").exists():
        print(f"{out} already holds a benchmark; delete it or choose another --out")
        return 1
    planted = round(1.5 * args.clips) if args.planted is None else args.planted
    truth = build(Path(args.runs), Path(args.videos), out, args.clips, planted, args.seed, args.drop,
                  json.loads(Path(args.fresh_from).read_text(encoding="utf-8")).values() if args.fresh_from else ())
    if not truth:
        print("nothing to build on: no usable run (tracks.npz, two or more reps) with its video")
        return 1
    kinds = Counter(t["kind"] for t in truth.values())
    print(f"\n{len(truth)} sheets in {out}: " + ", ".join(f"{n} {k}" for k, n in kinds.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
