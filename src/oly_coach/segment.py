"""Find reps and key events from the bar's vertical trajectory, and guess the lift type."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks

from .kinematics import BarKinematics
from .signal import fill_gaps
from .types import PoseTrack, RepAnalysis

STILL = 0.08  # m/s; below this the bar is treated as stationary
MAX_PULL_SPEED = 4.0  # m/s; a pull from the floor faster than this is a tracking jump
RACKED = 0.45  # torso lengths; hands holding a bar on the shoulders are no further than this above or below them
SQUATTING_DEG = 125.0  # a knee angle below this is a clearly bent knee
DEEPEST_DIP = 0.40  # m; what goes down further before it goes up is a squat, not the dip of a jerk
HELD_WITHIN_S = 3.0  # how long after the bar first stops overhead it may still be stood up with to full height
BODY_M = 1.70  # the standing height every lifter is given while reps and events are looked for


@dataclass
class Rep:
    start: int
    end: int
    events: dict[str, int] = field(default_factory=dict)


def on_body_scale(k: BarKinematics, pose: PoseTrack | None) -> BarKinematics:
    """The bar's path with the lifter's body as the ruler: heights and speeds as if they stood `BODY_M` tall.

    The distances that tell a lift from other movements, and one event from another, are matters of the body: how
    deep a dip is, how far a pull goes. The scale of `k` comes from the plates, taken to be 450 mm across, or from
    the height the user gave. With small iron plates the first is out by a factor of up to 1.8; a jerk's dip then read as
    deeper than any dip, and pulls as faster than any pull, and both were lost. Only for finding events: what
    is measured at them is measured on `k` itself. Without pose, or with no head and ankles in it, `k` as it is.
    """
    if pose is None:
        return k
    from .trackers.barbell import stature_px

    try:
        scale = BODY_M / stature_px(pose)
    except ValueError:
        return k
    if not np.isfinite(scale) or scale <= 0:
        return k
    r = scale / k.m_per_px
    return replace(k, y=k.y * r, vy=k.vy * r, m_per_px=scale)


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


def _rise_end(vy: np.ndarray, start: int, end: int) -> int:
    """Where the bar stops rising after `start`, a frame in which it goes up.

    That is where its speed passes zero. A bar that is caught without dropping at all never quite gets there: it
    slows to a crawl and goes on up as the lifter stands. The rise has ended then too, where it was slowest.
    """
    slow = _first_after(vy < STILL, start, end)
    if slow >= end:
        return end
    again = _first_after(vy >= STILL, slow, end)
    stopped = _first_after(vy <= 0, slow, end)
    return stopped if stopped <= again else slow + int(np.argmin(vy[slow: again + 1]))


# --------------------------------------------------------------------------- squats


def squat_reps(k: BarKinematics, min_depth_m: float = 0.25, pose: PoseTrack | None = None) -> list[Rep]:
    """Each rep is top -> bottom -> top; the bottom is a prominent minimum of bar height.

    With pose, a rep also has to look like a squat: knees clearly bent at the bottom. That
    rejects the bar track dipping while the lifter walks to the rack or unracks the bar.
    """
    k = on_body_scale(k, pose)
    reps = [r for r in _squat_reps(k, min_depth_m)
            if k.t[r.events["bottom"]] - k.t[r.start] >= 0.35 and k.t[r.end] - k.t[r.events["bottom"]] >= 0.3]
    if pose is None:
        return reps
    knee = _knee_angle(pose)
    out = []
    for r in reps:
        b = r.events["bottom"]
        near = knee[max(0, b - 3): b + 4]
        if not np.isfinite(near).any() or np.nanmin(near) < SQUATTING_DEG:  # unknown pose: give the bar the benefit
            out.append(r)
    return out


def _knee_angle(pose: PoseTrack, straighter: bool = False) -> np.ndarray:
    """(N,) the more bent of the two knees, or the `straighter`, in degrees (180 = straight). NaN where neither is seen."""
    angles = []
    for s in "lr":
        hip, knee, ankle = (pose.point(f"{s}_{n}") for n in ("hip", "knee", "ankle"))
        v1, v2 = hip - knee, ankle - knee
        cos = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
        angles.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(angles, axis=0) if straighter else np.nanmin(angles, axis=0)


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


def floor_levels(k: BarKinematics, pose: PoseTrack | None = None) -> float | np.ndarray:
    """Bar height at the floor for each frame, which is not one number for a clip (one number without pose).

    A bar put down half a step nearer the camera, or farther, rests lower or higher in the picture. Close to the
    lens that is 10 to 25 cm between the reps of one set, more than the tolerance for being on the floor, and
    every rep but those at the usual spot was lost. So each time the hands are down at shin level, as low as they
    get only when the bar is on the floor, the floor is where the bar was lowest then. A bar that
    touches the floor and goes straight up again counts too: it need not come to rest. No step makes a
    difference of more than 35 cm; that is the lifter bent over something else, or walking up to the camera.
    """
    level = floor_level(k, pose)
    if pose is None:
        return level
    h = hands_height_rel(pose)
    down = np.flatnonzero(np.isfinite(h) & (h < 0.2))
    if not len(down):
        return level
    fps = 1.0 / (k.t[1] - k.t[0])
    at, height = [], []
    for spell in np.split(down, np.flatnonzero(np.diff(down) > 0.5 * fps) + 1):
        low = float(np.percentile(k.y[spell], 10))
        if len(spell) >= 3 and abs(low - level) < 0.35:
            at += [int(spell[0]), int(spell[-1])]
            height += [low, low]
    return np.interp(np.arange(len(k.y)), at, height) if at else level


def pull_reps(
    k: BarKinematics, min_rise_m: float = 0.6, pose: PoseTrack | None = None, with_jerk: bool = True,
    floor: float | np.ndarray | None = None,
) -> list[Rep]:
    """Lifts that start with the bar at rest on the floor (snatch, clean, clean & jerk).

    Events:
      liftoff        plates leave the floor
      peak_velocity  maximum upward bar speed in the pull
      peak_height    top of the pull, bar momentarily weightless
      catch          lowest bar position in the receiving squat
      recovery_end   lifter standing with the bar: racked, or overhead and at its highest
    and for a clean & jerk additionally:
      jerk_dip_start, jerk_dip_bottom, jerk_peak_velocity, jerk_peak_height, jerk_catch, jerk_end

    `floor` is the bar's height on the floor, if it is known; otherwise `floor_levels` finds it.
    """
    given = k.m_per_px
    k = on_body_scale(k, pose)
    if floor is not None:
        floor = floor * (k.m_per_px / given)
    fps = 1.0 / (k.t[1] - k.t[0])
    if floor is None:
        floor = floor_levels(k, pose)
    tol = 0.08 if pose is not None else 0.03
    on_floor = k.y < floor + tol
    if pose is not None:  # the bar only counts as at the floor while the lifter's hands are down there too
        h = hands_height_rel(pose)
        on_floor &= np.isfinite(h) & (h < 0.3)
    # Nothing is pulled from the floor at 4 m/s (the fastest snatches peak a little over 2): that is the
    # track jumping from the plates on the floor to the hands of a lifter who has let go and stood up.
    return [r for r in _pull_reps(k, floor, on_floor, min_rise_m, fps, with_jerk, pose)
            if k.t[r.events["peak_velocity"]] - k.t[r.events["liftoff"]] >= 0.25
            and k.vy[r.events["peak_velocity"]] <= MAX_PULL_SPEED
            and k.y[r.events["peak_height"]] - k.y[r.events["liftoff"]] >= min_rise_m]


def _recovery_end(
    k: BarKinematics, catch: int, seg_end: int, fps: float, pose: PoseTrack | None = None, jerk_next: bool = True
) -> int:
    """Where the lifter has stood up from the catch: the bar at rest, and not about to go on rising.

    The bar also stops for a moment in the bottom of the squat, or on the way up out of it. Such
    a stop is passed over when the bar climbs further within the next second without dipping
    first; a dip first is the start of a jerk, which belongs to what comes after the recovery. That dip can
    also follow at once, with no rest: then the recovery ends at the top it starts from (not looked for if no jerk
    can come next, `jerk_next`). With both knees well bent it is a bounce in the squat, whatever the bar does next.
    A bar that only climbs in the picture, because the lifter comes nearer the camera, is not climbing.
    """
    rising = _first_after(k.vy > STILL, catch, seg_end)
    if rising >= seg_end:
        return catch
    knee = _knee_angle(pose, straighter=True) if pose is not None else np.full(len(k.y), np.nan)

    def squatting(i: int) -> bool:
        return _about(knee, i) < SQUATTING_DEG  # a comparison with NaN is False

    still = np.abs(k.vy) < STILL
    top = _first_after(k.vy < STILL, rising + 1, seg_end)
    first = rec = _first_after(still, top, seg_end)
    while rec < seg_end:
        between = k.y[top: rec + 1]
        if jerk_next and between.min() < min(k.y[top] - 0.04, k.y[rec] - 0.08) and not squatting(top):
            return top  # went through the dip and up again before it next came to rest
        ahead = _climb(k, pose, rec, min(seg_end, rec + int(fps)), fps)
        dips = np.flatnonzero(ahead < -0.03)
        if len(dips):
            ahead = ahead[: dips[0]]
        if ahead.max() < 0.08 and not squatting(rec):
            return rec
        if jerk_next and k.y[rec] < k.y[top] - 0.04 and not squatting(top):  # rests only at the bottom of the dip
            return top
        moving = _first_after(~still, rec, seg_end)  # past this stop, to the next one
        top = _first_after(k.vy < STILL, _first_after(k.vy > STILL, moving, seg_end), seg_end)
        rec = _first_after(still, top, seg_end)
    return first if top >= seg_end else top  # brought down from the top without a rest


def _climb(k: BarKinematics, pose: PoseTrack | None, start: int, end: int, fps: float) -> np.ndarray:
    """How far the bar is above where it was at `start`, up to `end`, without what comes from the lifter walking nearer.

    That is worked out from the feet, which is less exact than the bar's place in the picture. So the smaller of the two.
    """
    y = k.y[start: end + 1] - k.y[start]
    if pose is None:
        return y
    level = _from_one_spot(k, pose, start, end, fps)
    return np.minimum(y, level - level[0])


def _from_one_spot(k: BarKinematics, pose: PoseTrack, start: int, end: int, fps: float) -> np.ndarray:
    """Bar height in the frames `start` to `end` as if the lifter had stayed where they are at `start`.

    A step towards the camera raises an overhead bar in the picture, by about 3 cm for every 3% the lifter is nearer. How
    much nearer they are can be read from the floor: below the horizon their ankles are as far as they are near, whatever
    the rest of the body does. The bar is as far above the horizon in the same proportion. Needs the camera's
    tilt, for the horizon, and the camera well above the ankles; else the height is given as it is.
    """
    y = k.y[start: end + 1]
    if k.camera is None:
        return y
    ankles, wrists = (np.stack([k.camera.level(fill_gaps(pose.point(f"{s}_{n}"), max_gap=10))[:, 1] for s in "lr"])
                      for n in ("ankle", "wrist"))
    w = max(3, round(0.5 * fps)) | 1
    lo = max(0, start - w)
    below = ankles[:, lo: end + w + 1].mean(axis=0)  # both or neither: one foot is nearer the camera than the other
    seen = np.isfinite(below)
    hands = [h for h in (_about(q, start) for q in wrists) if np.isfinite(h)]
    if seen.mean() < 0.7 or not hands:
        return y
    below = np.interp(np.arange(len(below)), np.flatnonzero(seen), below[seen])
    below = uniform_filter1d(median_filter(below, w, mode="nearest"), w // 2 | 1, mode="nearest")[start - lo:][: len(y)]
    if below[0] * k.m_per_px < 0.25 * BODY_M or below.min() <= 0:
        return y
    above = -float(np.mean(hands)) * k.m_per_px + y - y[0]  # of the bar over the horizon; the hands are at the bar
    return y - above * (1 - below[0] / below)


def _first_step(k: BarKinematics, pose: PoseTrack, start: int, end: int) -> int:
    """The first frame after `start` in which a foot has left the place where it was then; `end` if none has."""
    gone = np.zeros(end - start + 1, dtype=bool)
    for s in "lr":
        ankle = fill_gaps(pose.point(f"{s}_ankle"), max_gap=10)
        at = np.array([_about(ankle[:, 0], start), _about(ankle[:, 1], start)])
        off = np.linalg.norm(ankle[start: end + 1] - at, axis=1) * k.m_per_px
        gone |= median_filter(np.where(np.isfinite(off), off, 0.0), 5, mode="nearest") > 0.08  # not seen: not known to be gone
    return start + int(np.argmax(gone)) if gone.any() else end


def _held_highest(k: BarKinematics, pose: PoseTrack | None, stop: int, seg_end: int, fps: float, jerk: bool) -> int:
    """Where the bar is first held at its highest overhead, given the frame `stop` in which it first came to rest there.

    That is often short of full height: the feet are still to be brought together, the knees and shoulders to
    finish. So the highest 0.3 s within which the bar stays inside 2 cm is looked for in the three seconds
    after it, and the first frame within 1 cm of that is taken. Three, because a lifter may wait in the split for
    over a second before standing up, and two then end before the top is held. Coming nearer the camera is not
    standing taller, so a rise has to be there both in the picture and with that taken out. Without one, the first stop it is. After a
    snatch the search ends at the first step: the lifter stands straight by then, and drawing the feet together from
    the catch is worth about a centimetre, less than the step itself is seen to move the bar.
    """
    end = min(_lowered(k.y, stop, seg_end), stop + int(HELD_WITHIN_S * fps))
    if pose is not None and not jerk:
        end = _first_step(k, pose, stop, end)
    y = _climb(k, pose, stop, end, fps)
    w = max(3, round(0.3 * fps))
    steady = [i for i in range(len(y) - w + 1) if np.ptp(y[i: i + w]) <= 0.02]
    if not steady:
        return stop
    highest = max(float(np.median(y[i: i + w])) for i in steady)
    if highest <= 0.01:
        return stop
    return stop + next((i for i in steady if y[i] >= highest - 0.01 and k.vy[stop + i] < STILL), 0)


def _pull_reps(
    k: BarKinematics, floor: float | np.ndarray, on_floor: np.ndarray, min_rise_m: float, fps: float, with_jerk: bool,
    pose: PoseTrack | None = None,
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
        # top of the pull: where the bar stops rising after peak velocity
        ph = _rise_end(k.vy, pv, seg_end)
        ev["peak_height"] = ph
        # catch: bar stops descending after the turnover
        catch = _trough(k.y, ph, seg_end)
        if k.y[ph] - k.y[catch] < 0.01:  # caught high with no measurable drop (power/muscle variant)
            catch = ph
        ev["catch"] = catch
        ev["recovery_end"] = rec = _recovery_end(k, catch, seg_end, fps, pose)

        end = rec
        jerk = _jerk_after(k, pose, rec, seg_end, fps) if with_jerk else None
        if jerk:
            ev.update(jerk)
            end = jerk["jerk_end"]
        elif _bar_overhead(k, pose, rec):
            ev["recovery_end"] = end = _held_highest(k, pose, rec, seg_end, fps, jerk=False)
        reps.append(Rep(start=liftoff, end=min(end, n - 1), events=ev))
        i = seg_end + 1
    return reps


def _dip_start(k: BarKinematics, bottom: int, lo: int, fps: float) -> int:
    """Where the bar left the shoulders for the dip whose lowest point is `bottom`.

    Normally where the descent to it began. In a pause jerk the dip is held low, and the bar sinks a little more just
    before the drive; the descent from there is not the dip. A stop is part of the dip when most of the
    way down was already behind it: the bar had come down to it, within three seconds, by more than it still had to go.
    A bar that settles onto the shoulders after the clean is the other way round: most of the dip is still ahead. And
    one brought down from overhead comes from higher than any dip starts, or is on its way down already at `lo`.
    """
    start = _descent_start(k.vy, bottom, lo)
    while start > lo:
        left = float(k.y[start] - k.y[bottom])
        since = max(lo, start - int(3.0 * fps))
        higher = np.flatnonzero(k.y[since: start] > k.y[start] + max(left, 0.04))
        if not len(higher):
            break
        above = since + int(higher[-1])
        # up to this stop from below, not down to it: it is where a rehearsed dip came back to
        if float(np.min(k.y[above: start + 1])) < k.y[start] - 0.03:
            break
        earlier = _descent_start(k.vy, above, lo)
        if k.vy[earlier] <= -STILL or k.y[earlier] - k.y[bottom] > 1.5 * DEEPEST_DIP:
            break
        start = earlier
    return start


def _jerk_after(k: BarKinematics, pose: PoseTrack | None, rack: int, seg_end: int, fps: float) -> dict[str, int] | None:
    """The jerk that follows a clean racked at frame `rack`, or None.

    The bar alone cannot tell a jerk from standing up out of a deep catch, a snatch's included: both go down and then
    well up. The hands can: a jerk starts with them below the top of the head and ends with them above it. A
    candidate they contradict is passed over and the search goes on after it. One they confirm may also have a deeper
    dip: a plate much nearer the lens than the lifter moves up to half as far again in the picture as the bar does.
    """
    first = _find_jerk(k, rack, seg_end, fps, pose)
    if pose is None or (first and _hands_go_overhead(pose, first) is None):
        return first and first | {"jerk_end": _held_highest(k, pose, first["jerk_end"], seg_end, fps, jerk=True)}
    i = rack
    while i < seg_end - int(0.4 * fps):
        j = _find_jerk(k, i, seg_end, fps, pose, deepest=1.5 * DEEPEST_DIP)
        if j and _hands_go_overhead(pose, j):
            return j | {"jerk_end": _held_highest(k, pose, j["jerk_end"], seg_end, fps, jerk=True)}
        i = max(i + max(1, int(0.5 * fps)), j["jerk_dip_bottom"] if j else 0)
    return None


def _find_jerk(
    k: BarKinematics, rack: int, seg_end: int, fps: float, pose: PoseTrack | None = None, deepest: float = DEEPEST_DIP
) -> dict[str, int] | None:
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
    dip_start = _dip_start(k, dip_bottom, rack, fps)
    dip_depth = max(y0, float(k.y[dip_start])) - k.y[dip_bottom]
    if not 0.04 <= dip_depth <= deepest:
        return None
    pv = dip_bottom + int(np.argmax(k.vy[dip_bottom:drive_pass + int(0.3 * fps) + 1]))
    ph = _rise_end(k.vy, pv, seg_end)
    # The catch and recovery follow the drive at once. Looking further finds the bar being lowered
    # back to the shoulders, which is the end of the set, not of the jerk.
    look = min(seg_end, ph + int(0.6 * fps))
    catch = _trough(k.y, ph, look, rebound=0.05)
    # In a set of presses the bar is brought straight back to the shoulders: it is still on its way
    # down when the look-ahead runs out, with nothing caught and nothing to stand up from.
    lowered = catch == look and k.vy[look] < -2 * STILL
    if k.y[ph] - k.y[catch] < 0.01 or k.y[catch] < (k.y[dip_start] + k.y[ph]) / 2 or lowered:
        catch = ph
    end = _recovery_end(k, catch, _lowered(k.y, catch, seg_end), fps, pose, jerk_next=False)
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


def _lowered(y: np.ndarray, start: int, end: int) -> int:
    """The first frame after `start` in which the bar is well below the highest it has been since; `end` if it never is."""
    seg = y[start: end + 1]
    down = np.flatnonzero(seg < np.maximum.accumulate(seg) - 0.15)
    return start + int(down[0]) if len(down) else end


def _lockout(k: BarKinematics, start: int, end: int) -> int:
    """Where a push press is locked out: at the top, though the bar may slow or stop on the way there.

    There is no catch to end the drive, so a stop part-way up is where the press was hard, and the top is the
    highest the bar gets before it is brought down again: the first frame within 2 cm of that in which it does not rise.
    """
    y = k.y[start: _lowered(k.y, start, end) + 1]
    there = np.flatnonzero((y >= y.max() - 0.02) & (k.vy[start: start + len(y)] <= 0))
    return start + int(there[0] if len(there) else np.argmax(y))


def jerk_reps(
    k: BarKinematics, pose: PoseTrack | None = None, lo: int = 0, hi: int | None = None, press: bool = False
) -> list[Rep]:
    """Jerks taken from the rack or blocks: the bar starts at shoulder height.

    The clip is scanned from start to end (or from frame `lo` to `hi`). With pose, each candidate
    must start with the hands at the shoulders and finish with them above the head, which discards
    the bar track's wanderings while the lifter walks about or unracks. `press`: these are push presses, which
    have no catch, so that the top of the drive, the catch and the end are all the lockout.
    """
    k = on_body_scale(k, pose)
    fps = 1.0 / (k.t[1] - k.t[0])
    reps, i, n = [], lo, len(k.y) if hi is None else hi + 1
    step = max(1, int(0.5 * fps))
    while i < n - int(0.4 * fps):
        j = _find_jerk(k, i, n - 1, fps, pose)
        if not j:
            i += step
            continue
        if j["jerk_dip_start"] < i or not _looks_like_jerk(k, pose, j, since=i):
            i = max(i + step, j["jerk_dip_bottom"])
            continue
        j["jerk_end"] = _held_highest(k, pose, j["jerk_end"], n - 1, fps, jerk=True)
        if press:
            j |= dict.fromkeys(("jerk_peak_height", "jerk_catch", "jerk_end"), _lockout(k, j["jerk_peak_velocity"], n - 1))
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
    k = on_body_scale(k, pose)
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
    torso = _about(hip - shoulder, a)
    # a comparison with NaN (a hand or a shoulder that is not seen) is False
    return torso > 0 and abs(_about(wrist - shoulder, a)) < RACKED * torso and _about(wrist - nose, z) < 0  # image y grows downward


def _about(y: np.ndarray, i: int) -> float:
    """The value around frame `i`, over five frames: a wrist is now and then misplaced for one."""
    near = y[max(0, i - 2): i + 3]
    return float(np.nanmedian(near)) if np.isfinite(near).any() else float("nan")


def _hands_go_overhead(pose: PoseTrack, j: dict[str, int]) -> bool | None:
    """Whether the hands are below the top of the head as the dip starts and above the nose at the end of the jerk.

    None when they are not seen. In some 150 jerks and push presses filmed from all sides the hands were never
    closer to these limits than 0.14 of the trunk's length.
    """
    s = pose.side()
    wrist, nose, head = (fill_gaps(pose.point(n), max_gap=10)[:, 1] for n in (f"{s}_wrist", "nose", "head"))
    start, end = _about(wrist - head, j["jerk_dip_start"]), _about(wrist - nose, j["jerk_end"])
    if not np.isfinite([start, end]).all():
        return None
    return start > 0 > end  # image y grows downward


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
    k = on_body_scale(k, pose)
    floor = floor_level(k, pose)
    travel = float(np.ptp(k.y))
    pulls = [r for r in pull_reps(k, pose=pose, floor=floor) if _starts_on_floor(k, pose, r.events["liftoff"], floor, travel)]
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
    torso = _about(hip - shoulder, r.start)  # standing, so close to its full length
    # image y grows downward; a comparison with NaN is False
    return any(_about(wrist - shoulder, i) > RACKED * torso for i in (r.start, r.events["bottom"], r.end))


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
