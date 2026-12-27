"""Measure the bar's height with every scale variant and compare them (see README.md).

    uv run python experiments/scale_calibration/evaluate.py <runs> --height-cm 175 [--focal 1.0]

Needs out/rooms.json from calibrate_rooms.py. Writes out/lifts.json (one row per lift) and prints tables.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from geometry import (
    ANKLE,
    Camera,
    R,
    body,
    fit_without_room,
    from_lifter,
    plates_as_ruler,
    quiet_median,
    standing,
    steady,
)

from oly_coach.kinematics import bar_kinematics
from oly_coach.trackers.barbell import stature_px
from oly_coach.types import BarTrack, PoseTrack

sys.path.insert(0, str(Path(__file__).parents[2] / "testbed"))
from check_scale import FLOOR_M, OVERHEAD, SHOE_M, G, falls

APART = 1.41  # m between the middles of the two plate stacks: 1.31 between the collars plus one stack of plates
DRIVE = {"snatch": ("liftoff", "peak_height"), "clean_and_jerk": ("liftoff", "peak_height"), "clean": ("liftoff", "peak_height"),
         "jerk": ("jerk_dip_bottom", "jerk_peak_height"), "push_press": ("jerk_dip_bottom", "jerk_peak_height"),
         "back_squat": ("bottom", "ascent_end"), "front_squat": ("bottom", "ascent_end")}


def med(x: np.ndarray, at: slice) -> np.ndarray | float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x[at], axis=0)


def mid_foot(pose: PoseTrack, cam: Camera, c: float) -> np.ndarray:
    """(N,) level distance to the middle of the feet, from heels and toes about 3 cm off the floor."""
    d = []
    for s in "lr":
        for k in ("heel", "big_toe"):
            up = cam.slopes(pose.point(f"{s}_{k}"))[1]
            d.append((0.03 - c) / np.where(up < -0.05, up, np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(d, axis=0)


def heights(run: Path, room: dict, height: float, zoom: float) -> tuple[dict[str, np.ndarray], dict, dict]:
    """For each variant the bar's height (m) in every frame, on whatever zero the variant has; plus what was fitted."""
    got = json.loads((run / "analysis.json").read_text(encoding="utf-8"))
    with np.load(run / "tracks.npz") as z:
        t = {k: z[k] for k in z.files}
    pose, bar, conf, fps = PoseTrack(t["pose_xy"], t["pose_conf"]), t["bar_xy"], t["bar_conf"], got["fps"]
    y = -bar[:, 1]
    size = tuple(room["size"])
    fits = sorted(room["fits"], key=lambda r: abs(r["f"] - 1650 * zoom))
    fit = fits[0]
    cam = Camera(1650 * zoom, fit["pitch"], fit["roll"], size)
    reps = [r["events"] for r in got["reps"]]
    top = OVERHEAD[got["lift"]][1] if got["lift"] in OVERHEAD else None
    lifts = [e for e in reps if "liftoff" in e and top and top in e]

    head, ankle = body(pose, cam)
    c, c_sd, d = from_lifter(pose, cam, height)
    d = steady(d, fps)
    out = {"plate": y * (R / quiet_median(t["bar_r"][conf > 0.3])), "height": y * height / stature_px(pose)}
    # the same single scale, but read while the lifter stands at the distance the lift is done at
    up = standing(head, ankle)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        px = np.nanmean([pose.point(f"{s}_ankle")[:, 1] for s in "lr"], axis=0) - pose.point("head")[:, 1]
    out["height, upright frames"] = y * (1 - ANKLE) * height / quiet_median(px[up])
    # and read during the lifts themselves, where the lifter is where the bar is: once for the clip, and rep by rep
    at_lift = [during(px, r["start"], r["end"], fps) for r in got["reps"]]
    out["height, at the lift"] = y * (1 - ANKLE) * height / quiet_median(np.array(at_lift))
    if lifts:
        out["height, at lockout"] = y * (1 - ANKLE) * height / quiet_median(np.concatenate([px[max(0, e[top] - 3): e[top] + 4] for e in lifts]))
    middle = np.array([(r["start"] + r["end"]) / 2 for r in got["reps"]])
    ok = np.isfinite(at_lift)
    if ok.any():
        mine = np.argmin(np.abs(np.arange(len(y))[:, None] - np.where(ok, middle, np.inf)[None]), axis=1)
        out["height, rep by rep"] = y * (1 - ANKLE) * height / np.array(at_lift)[mine]
    slope = cam.slopes(bar)[1]
    out["room, at the ankles"] = c + d * slope
    flat = Camera(cam.f, 0.0, 0.0, size)  # the same without the tilt: what is the tilt itself worth?
    c0, _, d0 = from_lifter(pose, flat, height)
    out["taken as level"] = c0 + steady(d0, fps) * flat.slopes(bar)[1]
    # and with one scale for the clip: the camera's height in pixels at the ankles' distance is how far they are
    # below the middle of the picture, so the lifter's size where they lift follows from their size where they stand
    ankles = size[1] / 2 + (px + pose.point("head")[:, 1] - size[1] / 2)
    lifting = np.zeros(len(y), bool)
    for r in got["reps"]:
        lifting[r["start"]: r["end"] + 1] = True
    lower = quiet_median(ankles[lifting]) - size[1] / 2
    stood = quiet_median((px / (ankles - size[1] / 2))[up])
    out["level, one scale"] = y * (1 - ANKLE) * height / (stood * lower)
    info_ratio = stood * lower / quiet_median(px[up])
    m = steady(mid_foot(pose, cam, c), fps)
    out["room, mid-foot"] = c + m * slope
    info = {"cam_height": c, "cam_sd": c_sd, "distance": quiet_median(d), "distance_mid": quiet_median(m), "pitch": fit["pitch"],
            "roll": fit["roll"], "nearer_when_lifting": info_ratio, "m_per_px": (1 - ANKLE) * height / (stood * lower), "at_lift_over_stature": quiet_median(np.array(at_lift)) / (1 - ANKLE) / stature_px(pose), "lift": got["lift"], "fps": fps}

    plates = [(t[f"plate{q}_xy"], t[f"plate{q}_r"], t[f"plate{q}_conf"] > 0.5) for q in (0, 1) if f"plate{q}_xy" in t]
    r_floor = r_top = np.nan
    if lifts:
        low = np.concatenate([np.arange(max(0, e["liftoff"] - 10), e["liftoff"] + 1) for e in lifts])
        high = np.concatenate([np.arange(max(0, e[top] - 3), min(len(y), e[top] + 4)) for e in lifts])
        r_floor = quiet_median(t["bar_r"])
        if plates:
            near = max(plates, key=lambda p: quiet_median(p[1][p[2]]))
            r_top = r_floor * quiet_median(near[1][high]) / quiet_median(near[1][low])
        rows = {"ankle": med((pose.point("l_ankle") + pose.point("r_ankle")) / 2, np.flatnonzero(up)),
                "head": med(pose.point("head"), np.flatnonzero(up)), "floor": med(bar, low), "top": med(bar, high),
                "r_floor": r_floor, "r_top": r_top}
        for name, use in (("fitted tilt", False), ("fitted tilt, both radii", True)):
            flat, dist, off = fit_without_room(rows, 1650 * zoom, size, height, use)
            out[name] = flat.height + dist * flat.slopes(bar)[1]
            info[name] = {"pitch": flat.pitch, "cam_height": flat.height, "distance": dist, "misfit_px": off}
        side_up = cam.slopes(np.asarray(rows["floor"]))
        info["cam_height_plates"] = float(R - cam.f * R / r_floor / cam.axial(side_up[1], side_up[0]) * side_up[1])
    if len(plates) == 2:
        out["bar as a ruler"] = plates_as_ruler(plates[0][0], plates[1][0], cam, APART)
    return out, got, info


def during(px: np.ndarray, start: int, end: int, fps: float, share: float = 85.0) -> float:
    """Ankle-to-head height in pixels while upright within one rep and half a second either side of it."""
    near = px[max(0, start - int(0.5 * fps)): end + int(0.5 * fps) + 1]
    near = near[np.isfinite(near)]
    return float(np.percentile(near, share)) if len(near) >= 10 else np.nan


def speed(h: np.ndarray, conf: np.ndarray, fps: float) -> np.ndarray:
    track = BarTrack(np.stack([np.zeros(len(h)), -1000 * h], 1), np.full(len(h), 225.0), np.where(np.isfinite(h), conf, 0.0))
    return bar_kinematics(track, fps, m_per_px=1e-3).vy


def quart(v: list[float], digits: int = 2) -> str:
    v = [x for x in v if np.isfinite(x)]
    if not v:
        return "-"
    q = np.percentile(v, [25, 50, 75])
    return f"{q[1]:.{digits}f} ({q[0]:.{digits}f}-{q[2]:.{digits}f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("--height-cm", type=float, required=True)
    ap.add_argument("--focal", type=float, default=1.0, help="multiply the focal length by this, to see what an error in it does")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    args = ap.parse_args()
    height = args.height_cm / 100
    rooms = json.loads((args.out / "rooms.json").read_text(encoding="utf-8"))
    rows, clips = [], []
    for rel, room in rooms.items():
        h, got, info = heights(args.runs / rel, room, height, args.focal)
        with np.load(args.runs / rel / "tracks.npz") as z:
            conf = z["bar_conf"]
        day = "/".join(rel.split("/")[:2])
        info.update(clip=rel, day=day, falls={k: [a / G for a in falls(np.nan_to_num(v), np.isfinite(v) & (conf > 0.3), got["fps"], 1.0)]
                                              for k, v in h.items() if k != "bar as a ruler"})
        clips.append(info)
        lift = got["lift"]
        v = {k: speed(x, conf, got["fps"]) for k, x in h.items() if k != "bar as a ruler"}
        for n, r in enumerate(got["reps"]):
            e, row = r["events"], {"clip": rel, "day": day, "lift": lift, "rep": n + 1, "floor": {}, "top": {}, "reach": {}, "peak": {}, "rise": {}}
            a, b = (e.get(k) for k in DRIVE.get(lift, ("", "")))
            if a is None:
                a, b = e.get("jerk_dip_bottom"), e.get("jerk_peak_height")
            held = {"back_squat": "descent_start", "front_squat": "descent_start", "jerk": "jerk_dip_start"}.get(lift)
            if held:
                row["held"] = {k: float(med(x, slice(max(0, e[held] - 3), e[held] + 1))) for k, x in h.items()}
            for k, x in h.items():
                if "liftoff" in e:
                    row["floor"][k] = float(med(x, slice(max(0, e["liftoff"] - 10), e["liftoff"] + 1)))
                if lift in OVERHEAD and "liftoff" in e and OVERHEAD[lift][1] in e:
                    end = e[OVERHEAD[lift][1]]
                    want = OVERHEAD[lift][0] * height + SHOE_M
                    row["top"][k] = float(med(x, slice(max(0, end - 3), end + 4)))
                    # as check_scale.py does it, one frame at each end; the ruler is noisy frame to frame and gets the medians
                    travel = row["top"][k] - row["floor"][k] if k == "bar as a ruler" else float(x[end] - x[e["liftoff"]])
                    row["reach"][k] = travel / (want - FLOOR_M)
                if a is not None and b is not None and k in v:
                    row["peak"][k] = float(np.max(v[k][a: b + 1]))
                    row["rise"][k] = float(np.max(x[a: b + 1]) - x[a]) if np.isfinite(x[a: b + 1]).all() else np.nan
            rows.append(row)
    (args.out / f"lifts{'' if args.focal == 1 else f'_f{args.focal:g}'}.json").write_text(json.dumps({"clips": clips, "lifts": rows}, indent=1), encoding="utf-8")

    names = list(dict.fromkeys(k for r in rows for k in r["reach"]))
    print("reach (1.00 = what the height allows): median (quartiles), spread between clips, spread between days")
    for lift in OVERHEAD:
        print(f"  {lift}, n = {sum(1 for r in rows if r['lift'] == lift and r['reach'])}")
        for k in names:
            got_ = [r for r in rows if r["lift"] == lift and np.isfinite(r["reach"].get(k, np.nan))]
            by_clip, by_day = defaultdict(list), defaultdict(list)
            for r in got_:
                by_clip[r["clip"]].append(r["reach"][k])
                by_day[r["day"]].append(r["reach"][k])
            c = [float(np.median(v)) for v in by_clip.values()]
            d = {k_: float(np.median(v)) for k_, v in by_day.items()}
            print(f"    {k:<26} {quart([r['reach'][k] for r in got_]):<20} clips sd {np.std(c):.3f}  days " + ", ".join(f"{x:.2f}" for x in d.values()) + f"  n={len(got_)}")
    rng = np.random.default_rng(0)
    print("\nagainst the present height scale, clips resampled 4000 times: change in median reach, and in the spread between clips (95% interval)")
    for lift in OVERHEAD:
        ids = list(dict.fromkeys(r["clip"] for r in rows if r["lift"] == lift and r["reach"]))
        for k in [n for n in names if n not in ("height", "bar as a ruler")]:
            c = np.array([[np.median([r["reach"][n] for r in rows if r["clip"] == i and r["reach"]]) for n in ("height", k)] for i in ids])
            pick = c[rng.integers(0, len(c), (4000, len(c)))]
            shift, spread = np.diff(np.median(pick, axis=1))[:, 0], np.diff(np.std(pick, axis=1))[:, 0]
            print(f"    {lift:<15} {k:<26} median {np.diff(np.median(c, axis=0))[0]:+.3f} ({np.percentile(shift, 2.5):+.3f} to {np.percentile(shift, 97.5):+.3f})   "
                  f"spread {np.diff(np.std(c, axis=0))[0]:+.3f} ({np.percentile(spread, 2.5):+.3f} to {np.percentile(spread, 97.5):+.3f})")
    print("\nhow much nearer the lifter is when lifting than when standing upright, by day and lift")
    for key in dict.fromkeys((c["day"], c["lift"]) for c in clips):
        print(f"    {key[0]:<34} {key[1]:<15} {quart([c['nearer_when_lifting'] for c in clips if (c['day'], c['lift']) == key], 3)}")
    print("\nbar at rest on the floor, m (0.225 = right)")
    for k in [n for n in names if not n.startswith(("plate", "height", "bar", "level,"))]:
        print(f"    {k:<26} {quart([r['floor'].get(k, np.nan) for r in rows], 3)}")
    print("\nbar held on the shoulders, m above the floor, and as a multiple of the lifter's height")
    for lift in ("back_squat", "front_squat", "jerk"):
        for k in ("room, at the ankles", "taken as level", "room, mid-foot"):
            at = [r["held"][k] for r in rows if r["lift"] == lift and "held" in r]
            print(f"    {lift:<12} {k:<22} {quart(at)}   {np.nanmedian(at) / height:.2f}")
    print("\none measurement per day: the scale of the day's first floor-to-overhead clip used for all of that day's")
    for lift in OVERHEAD:
        first, got_ = {}, []
        for c in clips:
            if c["lift"] in OVERHEAD:
                first.setdefault(c["day"], c["m_per_px"])
        own = {c["clip"]: c["m_per_px"] for c in clips}
        got_ = [r["reach"]["level, one scale"] * first[r["day"]] / own[r["clip"]] for r in rows if r["lift"] == lift and r["reach"]]
        by = defaultdict(list)
        for r, x in zip([r for r in rows if r["lift"] == lift and r["reach"]], got_):
            by[r["clip"]].append(x)
        print(f"    {lift:<15} {quart(got_)}  clips sd {np.std([np.median(v) for v in by.values()]):.3f}")
    print("\nsnatch peak speed by day, m/s: present height scale, then one scale at the lifter's distance")
    for day in dict.fromkeys(r["day"] for r in rows if r["lift"] == "snatch"):
        g = [r["peak"] for r in rows if r["lift"] == "snatch" and r["day"] == day]
        print(f"    {day:<34} {np.median([x['height'] for x in g]):.2f}   {np.median([x['level, one scale'] for x in g]):.2f}")
    print("\nper day: pitch, roll, camera height from the lifter, from the plates on the floor, from the plates as a ruler; distance of the ankles; mid-foot")
    for day in dict.fromkeys(c["day"] for c in clips):
        g = [c for c in clips if c["day"] == day]
        ruler = [R - r["floor"]["bar as a ruler"] for r in rows if r["day"] == day and np.isfinite(r["floor"].get("bar as a ruler", np.nan))]
        print(f"    {day:<34} n={len(g):<3} pitch {quart([c['pitch'] for c in g], 1)}  roll {quart([c['roll'] for c in g], 1)}  "
              f"height {quart([c['cam_height'] for c in g])}  plates {quart([c.get('cam_height_plates', np.nan) for c in g])}  ruler {quart(ruler)}  "
              f"distance {quart([c['distance'] for c in g])}  mid-foot {quart([c['distance_mid'] for c in g])}")
    print("\ntilt fitted without the room")
    for k in ("fitted tilt", "fitted tilt, both radii"):
        for day in dict.fromkeys(c["day"] for c in clips if k in c):
            g = [c[k] for c in clips if c["day"] == day and k in c]
            print(f"    {k:<26} {day:<30} pitch {quart([x['pitch'] for x in g], 1)}  camera height {quart([x['cam_height'] for x in g])}  "
                  f"distance {quart([x['distance'] for x in g])}  misfit {quart([x['misfit_px'] for x in g], 1)} px")
    print("\nfalls, multiple of g")
    for k in names:
        if k != "bar as a ruler":
            v = [a for c in clips for a in c["falls"].get(k, [])]
            print(f"    {k:<26} {quart(v)}  largest {max(v, default=np.nan):.2f}  n={len(v)}")
    print("\npeak speed (m/s) and rise (m) of the bar, median")
    for lift in dict.fromkeys(r["lift"] for r in rows):
        g = [r for r in rows if r["lift"] == lift and r["peak"]]
        print(f"  {lift}, n = {len(g)}")
        for k in ("plate", "height", "level, one scale", "room, at the ankles", "room, mid-foot"):
            print(f"    {k:<26} {np.nanmedian([r['peak'][k] for r in g]):.2f}   {np.nanmedian([r['rise'][k] for r in g]):.2f}")


if __name__ == "__main__":
    main()
