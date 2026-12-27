"""Find reps and key events from the bar's vertical trajectory, and guess the lift type."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from .kinematics import BarKinematics
from .signal import fill_gaps
from .types import PoseTrack, RepAnalysis

STILL = 0.08  # m/s; below this the bar is treated as stationary
MAX_PULL_SPEED = 4.0  # m/s; a pull from the floor faster than this is a tracking jump
RACKED = 0.45  # torso lengths; hands holding a bar on the shoulders are no further than this above or below them


@dataclass
class Rep:
    start: int
    end: int
    events: dict[str, int] = field(default_factory=dict)


def _last_before(mask: np.ndarray, i: int, default: int) -> int:
    idx = np.flatnonzero(mask[:i])
    return int(idx[-1]) if len(idx) else default


def _first_after(mask: np.ndarray, i: int, default: int) -> int:
    idx = np.flatnonzero(mask[i:])
    return int(idx[0]) + i if len(idx) else default


def _descent_start(vy: np.ndarray, bottom: int, lo: int = 0, hold: int = 1) -> int:
    """Walk back from a bottom, past the slow frames beside it and the descent, to where the descent began.

    The descent began where the bar was last not moving down for `hold` frames in a row. One frame
    is the plain reading; more lets the walk pass a frame or two of tracker flicker part-way down.
    """
    i = bottom
    while i > lo and vy[i] > -STILL:
        i -= 1
    while i > lo:
        while i > lo and vy[i] <= -STILL:
            i -= 1
        j = i
        while j > lo and i - j < hold and vy[j] > -STILL:
            j -= 1
        if i - j >= hold or j <= lo:
            return i
        i = j
    return i


def _ascent_end(vy: np.ndarray, bottom: int, hi: int, hold: int = 1) -> int:
    """Walk forward from a bottom, through the ascent, to where the bar comes to rest (for `hold` frames)."""
    i = bottom
    while i < hi and vy[i] < STILL:
        i += 1
    while i < hi:
        while i < hi and vy[i] >= STILL:
            i += 1
        j = i
        while j < hi and j - i < hold and vy[j] < STILL:
            j += 1
        if j - i >= hold or j >= hi:
            return i
        i = j
    return i


def _trough(y: np.ndarray, start: int, end: int, rebound: float = 0.08) -> int:
    """Lowest point after `start` before the bar climbs `rebound` metres back above it.

    Used for the catch: the bar's low point in the receiving position. Looking for a real
    rebound, not the first frame the bar stops falling, keeps tracker jitter at the top of
    the pull from being mistaken for the catch.
    """
    low = start
    for i in range(start, end + 1):
        if y[i] < y[low]:
            low = i
        elif y[i] > y[low] + rebound:
            break
    return low


# --------------------------------------------------------------------------- squats


def squat_reps(k: BarKinematics, min_depth_m: float = 0.25, pose: PoseTrack | None = None) -> list[Rep]:
    """Each rep is top -> bottom -> top; the bottom is a prominent minimum of bar height.

    With pose, a rep also has to look like a squat: knees clearly bent at the bottom. That
    rejects the bar track dipping while the lifter walks to the rack or unracks the bar.
    """
    reps = [r for r in _squat_reps(k, min_depth_m)
            if k.t[r.events["bottom"]] - k.t[r.start] >= 0.35 and k.t[r.end] - k.t[r.events["bottom"]] >= 0.3]
    if pose is None:
        return reps
    knee = _knee_angle(pose)
    out = []
    for r in reps:
        b = r.events["bottom"]
        near = knee[max(0, b - 3): b + 4]
        if not np.isfinite(near).any() or np.nanmin(near) < 125.0:  # unknown pose: give the bar the benefit
            out.append(r)
    return out


def _knee_angle(pose: PoseTrack) -> np.ndarray:
    """(N,) the more bent of the two knees, in degrees (180 = straight). NaN where neither is seen."""
    angles = []
    for s in "lr":
        hip, knee, ankle = (pose.point(f"{s}_{n}") for n in ("hip", "knee", "ankle"))
        v1, v2 = hip - knee, ankle - knee
        cos = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
        angles.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmin(angles, axis=0)


def _squat_reps(k: BarKinematics, min_depth_m: float) -> list[Rep]:
    fps = 1.0 / (k.t[1] - k.t[0])
    bottoms, _ = find_peaks(-k.y, prominence=min_depth_m, distance=max(1, int(0.6 * fps)))
    reps = []
    for n, b in enumerate(bottoms):
        # Walk out of the hole first. The bar often bounces a centimetre at the bottom, and taking
        # that for the start of the descent throws the whole rep away as too shallow.
        hole = k.y < k.y[b] + 0.05
        down, up = int(b), int(b)
        while down > 0 and hole[down]:
            down -= 1
        while up < len(k.y) - 1 and hole[up]:
            up += 1
        hold = max(1, round(0.15 * fps))  # a frame or two of flicker on the way down or up is not the end of it
        start = _descent_start(k.vy, down, hold=hold)
        end = _ascent_end(k.vy, up, len(k.y) - 1, hold=hold)
        # A heavy rep can slow almost to a stop at the sticking point. If the bar gets back to
        # where it started, the ascent ends there, not at the first slow frame on the way up.
        # Only as far as the next squat, though: a rep that comes up short of where it began must not
        # run on through the one after it.
        until = int(bottoms[n + 1]) if n + 1 < len(bottoms) else len(k.y)
        top = np.flatnonzero(k.y[int(b): until] >= k.y[start] - 0.05)
        if len(top) and int(b) + int(top[0]) > end:
            end = int(b) + int(top[0])
            while end < len(k.y) - 1 and k.vy[end] >= STILL:
                end += 1
        if k.y[start] - k.y[b] < min_depth_m or k.y[end] - k.y[b] < 0.5 * min_depth_m:
            continue
        asc = slice(b, end + 1)
        reps.append(
            Rep(
                start=start,
                end=end,
                events={
                    "descent_start": start,
                    "bottom": int(b),
                    "peak_velocity": int(b + np.argmax(k.vy[asc])),
                    "ascent_end": end,
                },
            )
        )
    return reps


# ---------------------------------------------------------------- lifts from the floor


def hands_height_rel(pose: PoseTrack) -> np.ndarray:
    """(N,) height of the hands above the ankles as a fraction of standing height. NaN where unknown."""
    import warnings

    from .trackers.barbell import _grip, stature_px

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ankle = np.nanmean([pose.point("l_ankle")[:, 1], pose.point("r_ankle")[:, 1]], axis=0)
    return (ankle - _grip(pose)[:, 1]) / stature_px(pose)


def floor_level(k: BarKinematics, pose: PoseTrack | None = None) -> float:
    """Bar height when the plates rest on the platform.

    With pose: the bar's height in the frames where the lifter is set at it, hands at shin
    level and still. Without: the lowest sustained height in the clip.
    """
    if pose is not None:
        h = hands_height_rel(pose)
        setup = np.isfinite(h) & (h < 0.25) & (np.abs(k.vy) < 0.05)
        if setup.sum() >= 5:
            return float(np.median(k.y[setup]))
    return float(np.percentile(k.y[k.valid] if k.valid.any() else k.y, 2))


def pull_reps(
    k: BarKinematics, min_rise_m: float = 0.6, pose: PoseTrack | None = None, with_jerk: bool = True
) -> list[Rep]:
    """Lifts that start with the bar at rest on the floor (snatch, clean, clean & jerk).

    Events:
      liftoff        plates leave the floor
      peak_velocity  maximum upward bar speed in the pull
      peak_height    top of the pull, bar momentarily weightless
      catch          lowest bar position in the receiving squat
      recovery_end   lifter standing with the bar (overhead or racked)
    and for a clean & jerk additionally:
      jerk_dip_start, jerk_dip_bottom, jerk_peak_velocity, jerk_peak_height, jerk_catch, jerk_end
    """
    fps = 1.0 / (k.t[1] - k.t[0])
    floor = floor_level(k, pose)
    tol = 0.08 if pose is not None else 0.03
    on_floor = k.y < floor + tol
    if pose is not None:  # the bar only counts as at the floor while the lifter's hands are down there too
        h = hands_height_rel(pose)
        on_floor &= np.isfinite(h) & (h < 0.3)
    # Nothing is pulled from the floor at 4 m/s (the fastest snatches peak a little over 2): that is the
    # track jumping from the plates on the floor to the hands of a lifter who has let go and stood up.
    return [r for r in _pull_reps(k, floor, on_floor, min_rise_m, fps, with_jerk)
            if k.t[r.events["peak_velocity"]] - k.t[r.events["liftoff"]] >= 0.25
            and k.vy[r.events["peak_velocity"]] <= MAX_PULL_SPEED
            and k.y[r.events["peak_height"]] - k.y[r.events["liftoff"]] >= min_rise_m]


def _recovery_end(k: BarKinematics, catch: int, seg_end: int, fps: float) -> int:
    """Where the lifter has stood up from the catch: the bar at rest, and not about to go on rising.

    The bar also stops for a moment in the bottom of the squat, or on the way up out of it. Such
    a stop is passed over when the bar climbs further within the next second without dipping
    first; a dip first is the start of a jerk, which belongs to what comes after the recovery.
    """
    rising = _first_after(k.vy > STILL, catch, seg_end)
    if rising >= seg_end:
        return catch
    still = np.abs(k.vy) < STILL
    first = _first_after(still, rising + 1, seg_end)
    rec = first
    while rec < seg_end:
        ahead = k.y[rec: min(seg_end, rec + int(fps)) + 1]
        dips = np.flatnonzero(ahead < k.y[rec] - 0.03)
        if len(dips):
            ahead = ahead[: dips[0]]
        if ahead.max() - k.y[rec] < 0.08:
            return rec
        moving = _first_after(~still, rec, seg_end)  # past this stop, to the next one
        rec = _first_after(still, moving, seg_end)
    return first


def _pull_reps(
    k: BarKinematics, floor: float, on_floor: np.ndarray, min_rise_m: float, fps: float, with_jerk: bool
) -> list[Rep]:
    n = len(k.y)
    high = k.y > floor + min_rise_m
    reps: list[Rep] = []
    i = 0
    while i < n:
        idx = np.flatnonzero(high[i:])
        if not len(idx):
            break
        first_high = int(idx[0]) + i
        # lift-off: the last frame the bar was both near the floor and essentially still
        at_rest = on_floor & (k.vy < 0.05)
        liftoff = _last_before(at_rest, first_high, _last_before(on_floor, first_high, 0))
        # the attempt ends when the bar is back on the floor, or at the end of the video
        back_down = _first_after(on_floor, first_high, n - 1)
        seg_end = back_down
        ev = {"liftoff": liftoff}

        pv = liftoff + int(np.argmax(k.vy[liftoff:first_high + int(0.5 * fps) + 1][: seg_end - liftoff + 1]))
        ev["peak_velocity"] = pv
        # top of the pull: first frame after peak velocity where the bar stops rising
        ph = _first_after(k.vy <= 0, pv, seg_end)
        ev["peak_height"] = ph
        # catch: bar stops descending after the turnover
        catch = _trough(k.y, ph, seg_end)
        if k.y[ph] - k.y[catch] < 0.01:  # caught high with no measurable drop (power/muscle variant)
            catch = ph
        ev["catch"] = catch
        ev["recovery_end"] = rec = _recovery_end(k, catch, seg_end, fps)

        end = rec
        jerk = _find_jerk(k, rec, seg_end, fps) if with_jerk else None
        if jerk:
            ev.update(jerk)
            end = jerk["jerk_end"]
        reps.append(Rep(start=liftoff, end=min(end, n - 1), events=ev))
        i = seg_end + 1
    return reps


def _find_jerk(k: BarKinematics, rack: int, seg_end: int, fps: float) -> dict[str, int] | None:
    """After the clean recovery, look for dip -> drive: a shallow dip then a rise well above the rack height."""
    if seg_end - rack < int(0.4 * fps):
        return None
    y0 = float(np.median(k.y[rack: rack + max(2, int(0.2 * fps))]))
    seg = slice(rack, seg_end + 1)
    above = np.flatnonzero(k.y[seg] > y0 + 0.15)
    if not len(above):
        return None
    drive_pass = rack + int(above[0])
    # The dip is the one the drive comes out of: where the bar last stopped falling before it passed
    # the rack height. Lifters often rehearse a dip or two first, and those can be deeper.
    dip_bottom = _last_before(k.vy <= 0, drive_pass, rack)
    dip_start = _descent_start(k.vy, dip_bottom, rack)
    dip_depth = max(y0, float(k.y[dip_start])) - k.y[dip_bottom]
    if not 0.04 <= dip_depth <= 0.40:
        return None
    pv = dip_bottom + int(np.argmax(k.vy[dip_bottom:drive_pass + int(0.3 * fps) + 1]))
    ph = _first_after(k.vy <= 0, pv, seg_end)
    # The catch and recovery follow the drive at once. Looking further finds the bar being lowered
    # back to the shoulders, which is the end of the set, not of the jerk.
    look = min(seg_end, ph + int(0.6 * fps))
    catch = _trough(k.y, ph, look, rebound=0.05)
    # In a set of presses the bar is brought straight back to the shoulders: it is still on its way
    # down when the look-ahead runs out, with nothing caught and nothing to stand up from.
    lowered = catch == look and k.vy[look] < -2 * STILL
    if k.y[ph] - k.y[catch] < 0.01 or k.y[catch] < (k.y[dip_start] + k.y[ph]) / 2 or lowered:
        catch = ph
    last = min(seg_end, catch + int(1.5 * fps))
    rising = _first_after(k.vy > STILL, catch, last)
    end = _first_after(np.abs(k.vy) < STILL, rising + 1, last) if rising < last else catch
    if lowered or k.y[end] < k.y[ph] - 0.15:
        end = ph  # that "recovery" was the bar coming down and the next rep going up
    return {
        "jerk_dip_start": dip_start,
        "jerk_dip_bottom": dip_bottom,
        "jerk_peak_velocity": pv,
        "jerk_peak_height": ph,
        "jerk_catch": catch,
        "jerk_end": end,
    }


def jerk_reps(k: BarKinematics, pose: PoseTrack | None = None, lo: int = 0, hi: int | None = None) -> list[Rep]:
    """Jerks taken from the rack or blocks: the bar starts at shoulder height.

    The clip is scanned from start to end (or from frame `lo` to `hi`). With pose, each candidate
    must start with the hands at the shoulders and finish with them above the head, which discards
    the bar track's wanderings while the lifter walks about or unracks.
    """
    fps = 1.0 / (k.t[1] - k.t[0])
    reps, i, n = [], lo, len(k.y) if hi is None else hi + 1
    step = max(1, int(0.5 * fps))
    while i < n - int(0.4 * fps):
        j = _find_jerk(k, i, n - 1, fps)
        if not j:
            i += step
            continue
        if j["jerk_dip_start"] < i or not _looks_like_jerk(k, pose, j, since=i):
            i = max(i + step, j["jerk_dip_bottom"])
            continue
        reps.append(Rep(start=j["jerk_dip_start"], end=j["jerk_end"], events=j))
        # The next jerk starts from the rack again: wait for the bar to come back down to it.
        rack = k.y[j["jerk_dip_start"]]
        back = np.flatnonzero(k.y[j["jerk_end"]:] < rack + 0.08)
        if not len(back):
            break
        i = j["jerk_end"] + int(back[0])
    return reps


def further_jerks(k: BarKinematics, pose: PoseTrack | None, reps: list[Rep]) -> list[Rep]:
    """Jerks done after a clean and jerk without putting the bar down: lowered to the shoulders and driven up again.

    Looked for between the end of each clean and jerk and the next lift from the floor. Each is a
    rep of its own, with the events of a jerk only.
    """
    found = []
    for n, r in enumerate(reps):
        if "jerk_end" not in r.events:
            continue
        until = reps[n + 1].start - 1 if n + 1 < len(reps) else len(k.y) - 1
        rack = k.y[r.events["jerk_dip_start"]]
        back = np.flatnonzero(k.y[r.events["jerk_end"]: until + 1] < rack + 0.08)
        if len(back):
            found += jerk_reps(k, pose, lo=r.events["jerk_end"] + int(back[0]), hi=until)
    return found


def _looks_like_jerk(k: BarKinematics, pose: PoseTrack | None, j: dict[str, int], since: int = 0) -> bool:
    if k.vy[j["jerk_peak_velocity"]] > 3.5 or k.t[j["jerk_dip_bottom"]] - k.t[j["jerk_dip_start"]] < 0.12:
        return False  # faster than any jerk: a tracking jump
    # A jerk ends with the bar well above anywhere it has just been. Coming up out of a squat
    # looks like a dip and drive too, but only returns the bar to where it started.
    a = j["jerk_dip_start"]
    fps = 1.0 / (k.t[1] - k.t[0])
    before = k.y[max(since, a - int(1.5 * fps)): a + 1]
    if k.vy[a] < -2 * STILL or k.y[j["jerk_end"]] < float(np.max(before)) + 0.15:
        return False
    if pose is None:
        return True
    s = pose.side()
    wrist, shoulder, hip, nose = (fill_gaps(pose.point(n), max_gap=10)[:, 1] for n in
                                  (f"{s}_wrist", f"{s}_shoulder", f"{s}_hip", "nose"))
    a, z = j["jerk_dip_start"], j["jerk_end"]
    if not np.isfinite([wrist[a], shoulder[a], hip[a], wrist[z], nose[z]]).all():
        return False

    def about(y: np.ndarray, i: int) -> float:  # over five frames: a wrist is now and then misplaced for one
        return float(np.nanmedian(y[max(0, i - 2): i + 3]))

    torso = about(hip - shoulder, a)
    racked = torso > 0 and abs(about(wrist - shoulder, a)) < RACKED * torso
    return bool(racked and about(wrist - nose, z) < 0)  # image y grows downward


def pressed_out(pose: PoseTrack, reps: Sequence[Rep | RepAnalysis], straight: float = 160.0) -> bool | None:
    """Whether the bar was pressed to the top on straight legs (a push press), not caught on bent ones (a jerk).

    In a jerk the lifter drops under the bar, so the knees bend again after the drive, whether the
    feet split or not. In a push press they stay straight. Reads the more bent knee from peak drive
    speed to the catch and takes the typical rep. None when the knees were not seen.
    On the footage this was set on, push presses stayed above 170 degrees and jerks went below 147.
    """
    knee, bend = _knee_angle(pose), []
    for r in reps:
        ev = r.events
        window = range(ev["jerk_peak_velocity"], max(ev["jerk_peak_height"], ev["jerk_catch"]) + 1)
        near = [knee[max(0, i - 2): i + 3] for i in window]
        steady = [float(np.nanmedian(w)) for w in near if np.isfinite(w).any()]
        if steady:
            bend.append(min(steady))
    return bool(np.median(bend) > straight) if bend else None


def feet_travel(pose: PoseTrack) -> np.ndarray:
    """How far the feet are from where they stand for most of the clip, in body heights, per frame."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ankle = np.nanmean([pose.point("l_ankle"), pose.point("r_ankle")], axis=0)
        height = np.nanmedian(np.linalg.norm(ankle - pose.point("head"), axis=1))
        return np.linalg.norm(ankle - np.nanmedian(ankle, axis=0), axis=1) / height


def on_the_platform(reps: list[Rep], pose: PoseTrack, limit: float = 0.35) -> list[Rep]:
    """Reps during which the lifter stays put. Walking up to the camera or past it moves the hands
    like a lift does, but moves the feet too; a split jerk shifts their midpoint about 0.15 body heights."""
    travel = feet_travel(pose)
    travel = np.where(np.isfinite(travel), travel, 0.0)
    # a tenth of the rep, not its worst frame: an ankle misplaced for a few frames is not a walk
    return [r for r in reps if r.end < r.start or np.percentile(travel[r.start: r.end + 1], 90) <= limit]


# ------------------------------------------------------------------- classification


def classify_lift(k: BarKinematics, pose: PoseTrack | None = None) -> tuple[str, str]:
    """Rule-based lift type guess. Returns (lift, reason).

    Uses where the bar starts (floor vs shoulders), whether it ends overhead,
    whether there is a pause at the shoulders before going overhead, and for
    squats whether the bar sits in front of or behind the shoulders.

    With pose, a drive from the shoulders to overhead is looked for before a squat: no squat has
    one, while the dip of a jerk is a shallow squat, and passes for one if the scale is a little
    off. Without pose nothing shows where the hands end, so there the squat is looked for first.
    """
    floor = floor_level(k, pose)
    travel = float(np.ptp(k.y))
    pulls = [r for r in pull_reps(k, pose=pose) if _starts_on_floor(k, pose, r.events["liftoff"], floor, travel)]
    if pose is not None:
        pulls = on_the_platform(pulls, pose)
    if pulls and travel > 0.6:
        r = pulls[0]
        if any("jerk_end" in p.events for p in pulls):  # a complex may open with cleans alone
            return "clean_and_jerk", "bar left the floor, paused at the shoulders, then was driven overhead"
        overhead = _bar_overhead(k, pose, r.events["recovery_end"])
        if overhead is None:
            # no pose: a snatch finishes much higher above the catch than a clean does above the floor
            total = k.y[r.events["recovery_end"]] - floor
            overhead = total > 1.25
        return ("snatch", "bar went from the floor to overhead in one movement") if overhead else (
            "clean", "bar went from the floor to the shoulders")
    squats = [r for r in squat_reps(k, pose=pose) if pose is None or not _hands_hang(pose, r)]
    drives = jerk_reps(k, pose) if pose is not None or not squats else []
    if drives:
        pressed = pressed_out(pose, drives) if pose is not None else None
        if pressed:
            return "push_press", "bar started at the shoulders and was driven overhead, the knees staying straight under it"
        return "jerk", ("bar started at the shoulders and was driven overhead"
                        + (" (knees not seen, so a push press cannot be told from a jerk)" if pressed is None else ""))
    if squats:
        front = _bar_in_front(k, pose, squats[0].start)
        if front is None:
            return "back_squat", "bar dipped and returned from a standing start (no pose to tell front from back)"
        return ("front_squat", "bar racked in front of the shoulders, elbows forward") if front else (
            "back_squat", "bar carried behind the shoulders")
    return "back_squat", "could not identify the lift from the bar path; defaulting"


def _starts_on_floor(k: BarKinematics, pose: PoseTrack | None, frame: int, floor: float, travel: float) -> bool:
    """A pull starts with the hands down by the shins; the bottom of a squat does not.

    Without pose, fall back to the bar trajectory: a lift from the floor begins the
    video at its lowest point, a squat begins near its highest.
    """
    if pose is not None:
        s = pose.side()
        wrist = fill_gaps(pose.point(f"{s}_wrist"))[frame]
        ankle = fill_gaps(pose.point(f"{s}_ankle"))[frame]
        shoulder = fill_gaps(pose.point(f"{s}_shoulder"))[frame]
        if np.isfinite([wrist[1], ankle[1], shoulder[1]]).all():
            # image y grows downward: hands below the shoulders and within a shin's length of the ankles
            return bool(wrist[1] > shoulder[1] and (ankle[1] - wrist[1]) < 0.6 * (ankle[1] - shoulder[1]) + 1e-6
                        and (ankle[1] - wrist[1]) * k.m_per_px < 0.55)
    first = int(np.argmax(k.valid))
    return bool(k.y[first] - floor < 0.25 * travel)


def _hands_hang(pose: PoseTrack, r: Rep) -> bool:
    """Whether the hands are well below the shoulders at the start, the bottom or the end of a squat candidate.

    A squat is done with the hands on a bar at the shoulders. With no plate in sight the bar track
    follows the hands, and those of a lifter walking to the rack or to the camera go down and up
    again beside the hips. Hands that are not seen are not said to hang.
    """
    s = pose.side()
    wrist, shoulder, hip = (fill_gaps(pose.point(f"{s}_{n}"), max_gap=10)[:, 1] for n in ("wrist", "shoulder", "hip"))

    def about(y: np.ndarray, i: int) -> float:  # over five frames, like the hands of a jerk
        near = y[max(0, i - 2): i + 3]
        return float(np.nanmedian(near)) if np.isfinite(near).any() else float("nan")

    torso = about(hip - shoulder, r.start)  # standing, so close to its full length
    # image y grows downward; a comparison with NaN is False
    return any(about(wrist - shoulder, i) > RACKED * torso for i in (r.start, r.events["bottom"], r.end))


def _bar_overhead(k: BarKinematics, pose: PoseTrack | None, frame: int) -> bool | None:
    """Wrists above the head at this frame (the hands hold the bar, so no bar pixels are needed)."""
    if pose is None:
        return None
    s = pose.side()
    wrist = fill_gaps(pose.point(f"{s}_wrist"))[frame]
    head = fill_gaps(pose.point("nose"))[frame]
    if not (np.isfinite(wrist).all() and np.isfinite(head).all()):
        return None
    return bool(wrist[1] < head[1])  # image y grows downward


def _bar_in_front(k: BarKinematics, pose: PoseTrack | None, frame: int) -> bool | None:
    """Front rack vs back rack: in a front squat the elbows point forward of the shoulders."""
    if pose is None:
        return None
    s = pose.side()
    lo, hi = max(0, frame - 5), frame + 6
    sh = fill_gaps(pose.point(f"{s}_shoulder"))[lo:hi]
    el = fill_gaps(pose.point(f"{s}_elbow"))[lo:hi]
    wr = fill_gaps(pose.point(f"{s}_wrist"))[lo:hi]
    if not np.isfinite(sh).any() or not np.isfinite(el).any():
        return None
    elbow_fwd = np.nanmedian(el[:, 0] - sh[:, 0]) * k.facing
    wrist_fwd = np.nanmedian(wr[:, 0] - sh[:, 0]) * k.facing if np.isfinite(wr).any() else 0.0
    upper_arm = np.nanmedian(np.linalg.norm(el - sh, axis=1))
    # front rack: elbow clearly ahead of the shoulder; back rack: elbow under or behind it
    return bool(elbow_fwd > 0.35 * upper_arm and wrist_fwd > -0.2 * upper_arm)
