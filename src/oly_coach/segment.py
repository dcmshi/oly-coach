"""Find reps and key events from the bar's vertical trajectory, and guess the lift type."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from .kinematics import BarKinematics
from .signal import fill_gaps
from .types import PoseTrack

STILL = 0.08  # m/s; below this the bar is treated as stationary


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


def _descent_start(vy: np.ndarray, bottom: int, lo: int = 0) -> int:
    """Walk back from a bottom, past the slow frames beside it and the descent, to where the descent began."""
    i = bottom
    while i > lo and vy[i] > -STILL:
        i -= 1
    while i > lo and vy[i] <= -STILL:
        i -= 1
    return i


def _ascent_end(vy: np.ndarray, bottom: int, hi: int) -> int:
    """Walk forward from a bottom, through the ascent, to where the bar comes to rest."""
    i = bottom
    while i < hi and vy[i] < STILL:
        i += 1
    while i < hi and vy[i] >= STILL:
        i += 1
    return i


# --------------------------------------------------------------------------- squats


def squat_reps(k: BarKinematics, min_depth_m: float = 0.25) -> list[Rep]:
    """Each rep is top -> bottom -> top; the bottom is a prominent minimum of bar height."""
    fps = 1.0 / (k.t[1] - k.t[0])
    bottoms, _ = find_peaks(-k.y, prominence=min_depth_m, distance=max(1, int(0.6 * fps)))
    reps = []
    for b in bottoms:
        start = _descent_start(k.vy, int(b))
        end = _ascent_end(k.vy, int(b), len(k.y) - 1)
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


def floor_level(k: BarKinematics) -> float:
    """Bar height when the plates rest on the platform (lowest sustained height)."""
    return float(np.percentile(k.y[k.valid] if k.valid.any() else k.y, 2))


def pull_reps(k: BarKinematics, min_rise_m: float = 0.6) -> list[Rep]:
    """Lifts that start with the bar at rest on the floor (snatch, clean, clean & jerk).

    Events:
      liftoff        plates leave the floor
      peak_velocity  maximum upward bar speed in the pull
      peak_height    top of the pull, bar momentarily weightless
      catch          lowest bar position in the receiving squat
      recovery_end   lifter standing with the bar (overhead or racked)
    and for a clean & jerk additionally:
      jerk_dip_start, jerk_dip_bottom, jerk_peak_velocity, jerk_catch, jerk_end
    """
    fps = 1.0 / (k.t[1] - k.t[0])
    n = len(k.y)
    floor = floor_level(k)
    on_floor = k.y < floor + 0.03
    high = k.y > floor + min_rise_m
    reps: list[Rep] = []
    i = 0
    while i < n:
        idx = np.flatnonzero(high[i:])
        if not len(idx):
            break
        first_high = int(idx[0]) + i
        # lift-off: the last frame the bar was both near the floor and essentially still
        at_rest = (k.y < floor + 0.05) & (k.vy < 0.05)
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
        catch = _first_after(k.vy >= 0, ph + 1, seg_end)
        if k.y[ph] - k.y[catch] < 0.01:  # caught high with no measurable drop (power/muscle variant)
            catch = ph
        ev["catch"] = catch
        # recovery: bar comes to rest above the catch
        rising = _first_after(k.vy > STILL, catch, seg_end)
        rec = _first_after(np.abs(k.vy) < STILL, rising + 1, seg_end) if rising < seg_end else catch
        ev["recovery_end"] = rec

        end = rec
        jerk = _find_jerk(k, rec, seg_end, fps)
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
    dip_bottom = rack + int(np.argmin(k.y[rack:drive_pass + 1]))
    dip_depth = y0 - k.y[dip_bottom]
    if not 0.04 <= dip_depth <= 0.40:
        return None
    dip_start = _descent_start(k.vy, dip_bottom, rack)
    pv = dip_bottom + int(np.argmax(k.vy[dip_bottom:drive_pass + int(0.3 * fps) + 1]))
    ph = _first_after(k.vy <= 0, pv, seg_end)
    catch = _first_after(k.vy >= 0, ph + 1, seg_end)
    if k.y[ph] - k.y[catch] < 0.01:
        catch = ph
    rising = _first_after(k.vy > STILL, catch, seg_end)
    end = _first_after(np.abs(k.vy) < STILL, rising + 1, seg_end) if rising < seg_end else catch
    return {
        "jerk_dip_start": dip_start,
        "jerk_dip_bottom": dip_bottom,
        "jerk_peak_velocity": pv,
        "jerk_peak_height": ph,
        "jerk_catch": catch,
        "jerk_end": end,
    }


def jerk_reps(k: BarKinematics) -> list[Rep]:
    """Jerks taken from the rack or blocks: the bar starts at shoulder height."""
    fps = 1.0 / (k.t[1] - k.t[0])
    reps, i, n = [], 0, len(k.y)
    while i < n - int(0.4 * fps):
        j = _find_jerk(k, i, n - 1, fps)
        if not j:
            break
        reps.append(Rep(start=j["jerk_dip_start"], end=j["jerk_end"], events=j))
        i = j["jerk_end"] + int(0.5 * fps)
    return reps


# ------------------------------------------------------------------- classification


def classify_lift(k: BarKinematics, pose: PoseTrack | None = None) -> tuple[str, str]:
    """Rule-based lift type guess. Returns (lift, reason).

    Uses where the bar starts (floor vs shoulders), whether it ends overhead,
    whether there is a pause at the shoulders before going overhead, and for
    squats whether the bar sits in front of or behind the shoulders.
    """
    floor = floor_level(k)
    travel = float(np.ptp(k.y))
    pulls = [r for r in pull_reps(k) if _starts_on_floor(k, pose, r.events["liftoff"], floor, travel)]
    if pulls and travel > 0.6:
        r = pulls[0]
        if "jerk_end" in r.events:
            return "clean_and_jerk", "bar left the floor, paused at the shoulders, then was driven overhead"
        overhead = _bar_overhead(k, pose, r.events["recovery_end"])
        if overhead is None:
            # no pose: a snatch finishes much higher above the catch than a clean does above the floor
            total = k.y[r.events["recovery_end"]] - floor
            overhead = total > 1.25
        return ("snatch", "bar went from the floor to overhead in one movement") if overhead else (
            "clean", "bar went from the floor to the shoulders")
    squats = squat_reps(k)
    if squats:
        front = _bar_in_front(k, pose, squats[0].start)
        if front is None:
            return "back_squat", "bar dipped and returned from a standing start (no pose to tell front from back)"
        return ("front_squat", "bar racked in front of the shoulders, elbows forward") if front else (
            "back_squat", "bar carried behind the shoulders")
    if jerk_reps(k):
        return "jerk", "bar started at the shoulders and was driven overhead"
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
