"""Per-rep metrics and rule-based feedback.

Bar metrics are compared with published elite values. Those values are for the
snatch; a clean gets the same measurements as plain observations, not judged
against snatch norms. Pose-based checks use
coaching conventions with generous margins, because markerless joint angles
differ from marker-based ones by roughly 10-15 degrees in the snatch
(Thiele et al. 2024). Every finding carries its threshold and where it came from.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import barpath, segment
from . import scale as scales
from .kinematics import (
    PLATE_DIAMETER_M,
    BarKinematics,
    JointAngles,
    bar_kinematics,
    facing_direction,
    joint_angles,
    metres_per_pixel,
)
from .signal import angle_deg, fill_gaps, smooth
from .types import BarTrack, Finding, LiftAnalysis, PoseTrack, RepAnalysis

if TYPE_CHECKING:
    from .body3d import Body3D
    from .camera import Camera

CUNANAN = "Cunanan et al. 2020 (elite snatch bar paths)"
NAGAO = "Nagao et al. 2019 (successful vs unsuccessful snatches)"
GRABE = "Grabe & Widule 1988 (jerk norms)"
TILLAAR = "van den Tillaar et al. 2024 (1RM squat sticking region)"
CONVENTION = "coaching convention, not a published threshold"
PARALLEL = "the usual definition of a squat below parallel"
UNJUDGED = "not judged for the clean"
NO_CLEAN_NORM = "no verified clean-specific norm; snatch values are not applied"
NO_PRESS_NORM = "no verified push press norm; the jerk value is for comparison only"
NO_PATH_NORM = "no verified norm; reported without a judgement"


@dataclass
class Result:
    analysis: LiftAnalysis
    bar: BarKinematics
    angles: JointAngles | None
    stature_m: float | None
    stature_given: bool = False  # True: stature_m is the height the user passed, not the plate-scale estimate
    plate_m_per_px: float | None = None  # the plate's own scale, when the scale in use came from the lifter's height
    height_m_per_px: float | None = None  # the height's scale where they stand, when the one in use was moved to where they lift
    scale_why: str = ""  # why the height's scale was not moved to where they lift; empty if it was, or was not in use


HORIZONTAL = {"bar_away_off_floor", "bar_loop_forward", "caught_forward", "small_loop", "bar_path_drift",
              "jerk_dip_forward", "press_dip_forward", "jump_forward", "jump_back", "bar_sweep", "bar_path", "trajectory_type",
              "path_deviation", "bar_over_foot"}

# From an oblique camera a horizontal finding is only made when its value is on one side of its threshold by
# more than the measurement could be off, and only while that error is no more than `widest`: about the size of
# what is being looked for. Per code: (threshold in metres or None, whether the feet have moved by then, widest).
# A code that is not here is a matter of a centimetre or two, and is left out unless the camera is side-on.
OBLIQUE: dict[str, tuple[float | None, bool, float]] = {
    "bar_away_off_floor": (0.02, False, 0.05), "bar_sweep": (0.02, False, 0.05), "bar_loop_forward": (0.09, True, 0.07),
    "caught_forward": (0.02, True, 0.07), "small_loop": (0.05, True, 0.07), "bar_path_drift": (0.08, False, 0.05),
    "bar_path": (0.08, False, 0.05), "jerk_dip_forward": (0.04, False, 0.05), "press_dip_forward": (None, False, 0.05),
    "path_deviation": (None, True, 0.07), "bar_over_foot": (None, False, 0.05),
}
FOOT_STEP_M = 0.04  # two standard errors of how far the feet are seen to move over the floor
TURN_SEEN_DEG = 5.0  # smaller turns of the bar are within what the plates' spacing can tell


def analyse(
    bar: BarTrack,
    fps: float,
    pose: PoseTrack | None = None,
    lift: str | None = None,
    height_m: float | None = None,
    body3d: Body3D | None = None,
    camera: Camera | None = None,
) -> Result:
    """Full analysis. `height_m` is the lifter's real height; it sets the scale for body
    measurements, which matters when the camera is off to one side and the plate is
    nearer the lens than the lifter is. `body3d` is the optional 3D body pass: where it
    has joints, leg and trunk angles are read from them instead of from the image. `camera` is the
    camera's tilt (camera.py): with it, forward and backward bar travel can be measured off side-on."""
    facing = facing_direction(pose) if pose is not None else 1
    # With the lifter's height known and the bar track brought to their depth, the scale is set by
    # their standing height in the image: a body is some 400 px tall where a plate's radius is a
    # few dozen. A track that still follows one plate at its own depth keeps that plate's scale.
    # Once the lifts are found (`paths`) it is moved to where they are done, which is not quite where the
    # lifter stands and waits. The lifts themselves are found with the scale as it is here.
    from_height = at_the_lift = None
    why_not = ""
    if pose is not None and height_m and bar.at_lifter:
        from .trackers.barbell import stature_px as _stature_px

        from_height = height_m / _stature_px(pose)
    k = bar_kinematics(bar, fps, facing=facing, m_per_px=from_height, camera=camera)
    plate_scale = metres_per_pixel(bar)
    angles = joint_angles(pose, fps, facing) if pose is not None else None
    solid = None
    if body3d is not None and angles is not None:
        from . import body3d as body3d_pass

        solid = body3d_pass.angles(body3d, len(angles.knee), fps)
        angles = body3d_pass.merge(angles, body3d, fps)
    stature = None
    body_scale = k.m_per_px  # metres per pixel at the lifter's depth
    if pose is not None:
        from .trackers.barbell import stature_px

        stature = stature_px(pose) * plate_scale  # what the plate's size alone says
        if height_m:
            body_scale = height_m / stature_px(pose)

    notes = []
    if lift is None:
        lift, why = segment.classify_lift(k, pose)
        notes.append(f"Detected lift: {lift.replace('_', ' ')} ({why}).")
    if pose is None:
        notes.append("No pose available: horizontal direction assumes the lifter faces image right; body checks skipped.")
    unreliable = False  # decided once the reps are known: only frames inside lifts matter
    oblique = k.view_aspect < barpath.SIDE_ON
    angle_note = len(notes)  # what the angle means for the checks is known once the reps are
    if solid is not None and body3d is not None:
        skew = float(np.nanmean(solid["asymmetry"])) if np.isfinite(solid["asymmetry"]).any() else float("nan")
        notes.append(
            f"Knee, hip, ankle, trunk and shin angles inside lifts come from a 3D body model ({body3d.model or 'GEM-X'}), "
            "so they do not depend on the camera angle; elbow angles are still measured in the image. Against motion "
            "capture of unloaded squats its knee and hip angles were within about 5°, but it read the trunk about 10° "
            "more upright than it was at the bottom, so treat trunk findings with care. It has not been checked "
            "on lifts with a bar, and it takes the camera to be level."
            + (f" Trunk and shin lean are measured from the lifter's own standing posture (the model put that at "
               f"{solid['neutral_torso'][0]:+.0f}° and {solid['neutral_shin'][0]:+.0f}° from its vertical)."
               if solid["neutral_torso"][0] or solid["neutral_shin"][0] else "")
            + (f" Left and right legs differ by {skew:.0f}° on average here." if np.isfinite(skew) else "")
        )
    given = bool(height_m) and stature is not None
    if given:
        if from_height and not 0.8 <= stature / height_m <= 1.2:
            notes.append(
                f"Scale check: distances and speeds are scaled to the height given ({height_m:.2f} m), but the plate's "
                f"size alone would make the lifter {stature:.2f} m tall. Either the tracked ring is not a "
                f"{PLATE_DIAMETER_M * 1000:.0f} mm plate, or the plate is much nearer the camera than the lifter is, "
                "or the height or the pose is wrong. Check the overlay."
            )
        stature = height_m
    elif stature is not None and not 1.45 <= stature <= 2.05:
        notes.append(
            f"Scale check: the plate size implies the lifter is {stature:.2f} m tall. "
            + ("At this camera angle the plate is nearer the lens than the lifter is, so body measurements in "
               "metres are off; pass --height-cm to fix them. Bar metrics are unaffected."
               if oblique else
               f"The tracker may have locked onto a ring that is not the {PLATE_DIAMETER_M * 1000:.0f} mm plate rim, "
               "or the plates are not full-size bumpers.")
        )

    out = LiftAnalysis(lift=lift, fps=fps, m_per_px=k.m_per_px, facing=facing, notes=notes)
    level = barpath.Horizontal(k, "measured", "")

    def paths(found: list[segment.Rep]) -> list[BarKinematics]:
        """Each rep's kinematics, its forward path corrected for the lifter shifting sideways in it."""
        nonlocal level, k, body_scale, at_the_lift, why_not
        inside = np.zeros(len(bar), dtype=bool)
        for r in found:
            inside[r.start: r.end + 1] = True
        if from_height and height_m and pose is not None:
            px, why_not = scales.stature_at_the_lift(pose, inside, camera, height_m / from_height)
            if px:
                at_the_lift = body_scale = out.m_per_px = height_m / px
                k = bar_kinematics(bar, fps, facing=facing, m_per_px=at_the_lift, camera=camera)
        level = barpath.horizontal(k, bar, pose, inside)
        return [level.rep(r.events) for r in found]

    if lift in ("back_squat", "front_squat"):
        reps = _with_a_plate(segment.squat_reps(k, pose=pose), bar, pose, notes)
        ks = paths(reps)
        out.reps = [_squat(i, r, kr, angles, pose, lift, body_scale) for i, (r, kr) in enumerate(zip(reps, ks))]
        _squat_set_findings(out)
    elif lift == "jerk":
        reps = _with_a_plate(segment.jerk_reps(k, pose), bar, pose, notes)
        ks = paths(reps)
        out.reps = [_finish(i, r, _jerk(r.events, kr, stature)) for i, (r, kr) in enumerate(zip(reps, ks))]
    elif lift == "push_press":  # the dip and drive of a jerk, so the same rep finder; what follows them differs
        reps = _with_a_plate(segment.jerk_reps(k, pose, press=True), bar, pose, notes)
        ks = paths(reps)
        out.reps = [_finish(i, r, _push_press(r.events, kr, stature)) for i, (r, kr) in enumerate(zip(reps, ks))]
    else:
        reps = segment.pull_reps(k, pose=pose, with_jerk=lift == "clean_and_jerk")
        if lift == "clean_and_jerk":
            reps = sorted(reps + segment.further_jerks(k, pose, reps), key=lambda r: r.start)
        reps = _with_a_plate(reps, bar, pose, notes)
        ks = paths(reps)
        for i, (r, kr) in enumerate(zip(reps, ks)):
            if "liftoff" not in r.events:  # a second jerk from the shoulders, with no clean before it
                out.reps.append(_finish(i, r, _jerk(r.events, kr, stature)))
                continue
            m, f = _pull(r.events, kr, angles, pose, lift, body_scale, level.step(r.events["liftoff"], r.events["catch"]))
            if "jerk_end" in r.events:
                jm, jf = _jerk(r.events, kr, stature)
                m.update(jm)
                f.extend(jf)
            out.reps.append(_finish(i, r, (m, f)))
    if not out.reps:
        out.notes.append("No complete rep was found in the bar trajectory.")
    in_rep = np.zeros(len(bar), dtype=bool)
    for r in out.reps:
        in_rep[r.start: r.end + 1] = True
    if in_rep.any():
        r_px = float(np.nanmedian(bar.radius_px)) if np.isfinite(bar.radius_px).any() else 0.0
        top = bar.xy_px[in_rep, 1]
        if r_px and np.isfinite(top).any() and np.nanmin(top) < 0.75 * r_px:
            out.notes.append(
                "The bar reached the top edge of the frame during a lift, so the plates leave the picture there "
                "and the top of the lift (lockout, catch height) is not measured reliably. Move the camera back "
                "or lower so the bar stays in frame overhead."
            )
        tracked = float(np.mean(bar.conf[in_rep] > 0.5))
        if tracked < 0.3:
            unreliable = True
            out.notes.append(
                f"UNRELIABLE: a plate was found in only {tracked:.0%} of the frames inside lifts, so the bar path "
                "is essentially the wrist keypoints. Do not act on the numbers below; check overlay.mp4."
            )
        elif tracked < 0.7:
            out.notes.append(f"A plate was visible in {tracked:.0%} of the frames inside lifts; the rest of the bar "
                             "path follows the hands, which is less precise (a few cm).")
    if pose is not None and not unreliable:
        _missed_lockouts(out, k, pose)
    if unreliable:
        for r in out.reps:
            r.findings = [f for f in r.findings if f.severity == "info"]
    for r, kr in zip(out.reps, ks):
        _path(r, kr, level)
        if level.quality != "measured":  # say how far off a horizontal number may be, or say nothing
            r.findings = [g for f in r.findings if (g := _from_an_angle(f, r, level)) is not None]
    out.consistency = barpath.consistency(out.reps, ks) if level.quality != "left_out" and not unreliable else {}
    out.horizontal = _how_horizontal(level)
    if oblique:
        notes.insert(angle_note, _angle_note(level, solid is not None))
    if out.consistency:
        notes.append(_consistency_note(out.consistency))
    return Result(out, k, angles, stature, given, plate_scale if from_height else None, from_height if at_the_lift else None, why_not)


OVERHEAD_END = {"snatch": "recovery_end", "clean_and_jerk": "jerk_end", "jerk": "jerk_end", "push_press": "jerk_end"}
LOCKED_ELBOW_DEG = 160.0  # in the image; a locked arm reads 165 or more on at least one side from any angle tried
SHORT_OF_THE_SET_M = 0.08


def _missed_lockouts(out: LiftAnalysis, k: BarKinematics, pose: PoseTrack) -> None:
    """Mark as failed the attempts that went overhead but were never locked out.

    An attempt is failed when neither elbow reads straight where the lift should end. One arm
    often reads bent in the image when it points towards the camera, which is why both must. The
    bar must also have stopped short of where the other reps held it, so that a pose error alone
    does not fail a rep; with fewer than three reps there is nothing to compare with, and no
    attempt is failed. Short is short in the picture and, for lifts from the floor, above where the bar
    lay as well: a lifter who stands a step farther from the camera holds a good lift lower in the picture.
    """
    name = OVERHEAD_END.get(out.lift)
    if name is None:
        return
    reps = [r for r in out.reps if name in r.events]
    if len(reps) < 3:
        return
    elbows = [angle_deg(pose.point(f"{s}_shoulder"), pose.point(f"{s}_elbow"), pose.point(f"{s}_wrist")) for s in "lr"]
    tops = np.array([k.y[r.events[name]] for r in reps])
    heights = [tops]
    if all("liftoff" in r.events for r in reps):
        heights.append(tops - np.array([k.y[r.events["liftoff"]] for r in reps]))
    for i, r in enumerate(reps):
        t = r.events[name]
        near = slice(max(0, t - 3), t + 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            straightest = np.nanmax([np.nanmedian(e[near]) for e in elbows])
        if not np.isfinite(straightest) or straightest >= LOCKED_ELBOW_DEG:
            continue
        short = min(float(np.median(np.delete(h, i)) - h[i]) for h in heights)
        if short < SHORT_OF_THE_SET_M:
            continue
        r.failed = True
        r.metrics["lockout_elbow_deg"] = float(straightest)
        where = f" and the bar stopped {100 * short:.0f} cm below the other reps"
        r.findings.insert(0, Finding(
            "missed_lockout", "fault",
            f"Failed attempt: the bar went overhead but the arms never locked out (the straighter elbow reached about "
            f"{straightest:.0f}°){where}. It is not counted as a rep.",
            float(straightest), "deg", f"an elbow at {LOCKED_ELBOW_DEG:.0f}° or more in the image at the end of the lift",
            CONVENTION, r.index))


def _with_a_plate(reps: list[segment.Rep], bar: BarTrack, pose: PoseTrack | None, notes: list[str]) -> list[segment.Rep]:
    """Drop candidate reps that are the lifter walking about, not lifting.

    Where no plate is seen the bar position is only the lifter's hands, and hands also rise and
    fall when the lifter walks up to the camera or past it. Two signs give that away: no plate in
    view for the whole movement (which only says anything when the plates were found in the rest
    of the clip; a clip with hardly any plates is handled as unreliable instead), or the feet far
    from the platform. A split jerk moves the middle of the feet about 0.15 body heights.
    """
    if not reps:
        return reps
    seen = bar.conf > 0.5
    kept = reps if seen.mean() < 0.3 else [r for r in reps if seen[r.start: r.end + 1].mean() >= 0.1]
    if pose is not None:
        kept = segment.on_the_platform(kept, pose)
    if len(kept) < len(reps):
        n = len(reps) - len(kept)
        notes.append(f"Ignored {n} movement{'s' if n > 1 else ''} that looked like a lift but had no plate in view "
                     "or the lifter away from the platform (walking through the frame, most likely).")
    return kept


def _finish(i: int, r: segment.Rep, mf: tuple[dict, list[Finding]]) -> RepAnalysis:
    metrics, findings = mf
    for f in findings:
        f.rep = i + 1
    return RepAnalysis(index=i + 1, start=r.start, end=r.end, events=r.events, metrics=metrics, findings=findings)


# ----------------------------------------------------------- forward and backward


def _angle_note(h: barpath.Horizontal, solid: bool) -> str:
    off = f"{np.degrees(h.k.off_side):.0f}° off side-on"
    joints = "" if solid else " Joint angles are approximate."
    if h.quality == "approximate":
        return (
            f"Filmed about {off}. Vertical bar metrics hold up. Forward and backward bar travel is worked out from both "
            f"plates{', the feet and the uprights in the room' if h.k.camera is not None else ''}, and is good to about "
            f"{100 * h.margin(0.5):.0f} cm low in the lift and {100 * h.margin(1.1, landed=True):.0f} cm overhead; what that cannot "
            f"settle is said to be too close to call, or left out.{joints} Film from directly side-on, at hip height, for the full set of checks."
        )
    return (
        f"Camera is about {off} (the plate appears as an ellipse). Vertical bar metrics hold up; horizontal bar travel cannot "
        f"be measured reliably from here ({h.why or 'the angle is too great'}), so those checks are left out"
        + (". " if solid else ", and joint angles are approximate. ")
        + "Film from directly side-on, at hip height, for the full set of checks."
    )


def _how_horizontal(h: barpath.Horizontal) -> dict:
    cam = h.k.camera
    return {"quality": h.quality, "why": h.why, "angle_deg": round(float(np.degrees(h.k.off_side)), 1),
            "camera_roll_deg": round(cam.roll, 2) if cam else None,
            "margin_low_m": round(h.margin(0.5), 3), "margin_overhead_m": round(h.margin(1.1, landed=True), 3)}


def _consistency_note(c: dict) -> str:
    where = (f"; widest at {100 * c['path_spread_max_height_m']:.0f} cm, {100 * c['path_spread_max_m']:.0f} cm)" if "path_spread_max_m" in c else ")")
    same = f"{100 * c['path_spread_m']:.1f} cm at the same height" if "path_spread_m" in c else "not comparable"
    return (f"Bar path across the {c['reps']:.0f} {c['of']}: spread {same} (standard deviation{where}, and "
            f"{100 * c['catch_spread_m']:.1f} cm where the bar was caught or turned. No verified norm; about 1 cm of it is the measurement.")


def _travel(r: RepAnalysis) -> float:
    """Metres the bar goes up or down in the part of a rep its horizontal findings are about."""
    m = r.metrics
    return m.get("peak_height_m", m.get("depth_bar_travel_m", m.get("jerk_drive_height_m", 1.0)))


def _from_an_angle(f: Finding, r: RepAnalysis, h: barpath.Horizontal) -> Finding | None:
    """A horizontal finding as far as an oblique camera supports it: as it is, as too close to call, or None.

    Anything that is not horizontal passes through.
    """
    if f.code not in HORIZONTAL:
        return f
    if h.quality == "left_out":
        return None
    if f.code in ("jump_forward", "jump_back"):
        if h.k.camera is None or f.value is None:
            return None  # without the horizon the feet's step cannot be split into forward and sideways
        margin, threshold = FOOT_STEP_M, 0.06 if f.code == "jump_forward" else -0.12
    elif f.code in OBLIQUE:
        threshold, landed, widest = OBLIQUE[f.code]
        # the sweep is low in the pull and the dip is short; the rest is measured over the whole travel
        rise = min(0.6, _travel(r)) if not landed else _travel(r)
        margin = h.margin(rise, landed)
        if margin > widest:
            return None
    else:
        return None
    close = f"±{100 * margin:.0f} cm from this camera angle"
    if threshold is not None and f.value is not None and f.severity != "info" and abs(f.value - threshold) < margin:
        return Finding(f.code, "info", f"{UNSURE[f.code]}: {100 * f.value:+.0f} cm, {close}, which is too close to call.",
                       f.value, f.unit, f.threshold, f.source, f.rep)
    f.message = f"{f.message} Approximate: {close}."
    return f


UNSURE = {"bar_away_off_floor": "Sweep toward you in the first pull", "bar_sweep": "Sweep toward you in the first pull",
          "bar_loop_forward": "Forward swing after the hips", "caught_forward": "Catch, relative to where the bar started",
          "small_loop": "Bar coming back from the top of the pull to the catch", "bar_path_drift": "Horizontal range of the bar",
          "bar_path": "Horizontal range of the bar", "jerk_dip_forward": "Bar travel forward in the dip and drive",
          "jump_forward": "Feet, relative to where they started", "jump_back": "Feet, relative to where they started"}


def _path(r: RepAnalysis, k: BarKinematics, h: barpath.Horizontal) -> None:
    """The rep's path for drawing, how far it leaves the vertical and where, and whether the bar turned."""
    ev, m = r.events, r.metrics
    r.path = barpath.exported(ev, k) | {"quality": h.quality}
    if "liftoff" in ev:
        start, end = ev["liftoff"], ev["catch"]
        moments = {"top of the pull": ev["peak_height"], "catch": end}
    elif "jerk_dip_start" in ev:
        start, end = ev["jerk_dip_start"], ev["jerk_catch"]
        moments = {"catch": end, "end": ev["jerk_end"]}
    else:
        start, end = ev["descent_start"], ev["ascent_end"]
        moments = {"bottom": ev["bottom"]}
    s = slice(start, end + 1)
    d = barpath.deviation(k.fwd[s] - k.fwd[start], k.y[s] - k.y[start])
    m |= d

    def at(height: float) -> str:
        return f"{abs(height) * 100:.0f} cm {'above' if height >= 0 else 'below'} the start"

    fwd, back = d["path_max_forward_m"], d["path_max_backward_m"]
    r.findings.append(Finding(
        "path_deviation", "info",
        f"Against the vertical line through its start the bar went as far as {fwd * 100:.0f} cm forward"
        + (f" ({at(d['path_max_forward_height_m'])})" if fwd >= 0.005 else "") + f" and {back * 100:.0f} cm back"
        + (f" ({at(d['path_max_backward_height_m'])})" if back >= 0.005 else "") + ".",
        max(fwd, back), "m", "", NO_PATH_NORM, r.index))

    if "bottom" in ev:
        top, low = h.ahead_of_feet(start), h.ahead_of_feet(ev["bottom"])
        if top is not None and low is not None:
            m["bar_ahead_of_midfoot_top_m"], m["bar_ahead_of_midfoot_bottom_m"] = top, low
            r.findings.append(Finding(
                "bar_over_foot", "info",
                f"From standing to the bottom the bar moved {abs(low - top) * 100:.0f} cm {'forward' if low >= top else 'back'} over the feet "
                f"(from {top * 100:+.0f} to {low * 100:+.0f} cm in front of mid-foot).",
                low - top, "m", "", NO_PATH_NORM, r.index))

    turns = [(name, v) for name, t in moments.items() if (v := h.turn(start, t)) is not None]
    if turns:
        turn = max(turns, key=lambda g: abs(g[1]))
        m["bar_turn_deg"] = turn[1]
        if abs(turn[1]) >= TURN_SEEN_DEG:
            side, other = ("right", "left") if turn[1] > 0 else ("left", "right")
            r.findings.append(Finding(
                "bar_turn", "info", f"The bar turned about {abs(turn[1]):.0f}° between the start and the {turn[0]}: your {side} hand ended up "
                f"ahead of your {other}.", turn[1], "deg", f"told apart from noise above {TURN_SEEN_DEG:.0f}°", NO_PATH_NORM, r.index))


# ------------------------------------------------------------------ snatch / clean


def trajectory_type(x: np.ndarray, y: np.ndarray) -> int:
    """Bar path type relative to the vertical line through the start (Cunanan et al. 2020).

    1: toward the lifter, then away crossing the line, then toward
    2: toward, away, toward without ever crossing the line
    3: away from the lifter first, then toward, away, toward
    x is forward-positive from liftoff; y is height above liftoff. Pass liftoff..catch.
    """
    fwd, back = np.flatnonzero(x > 0.015), np.flatnonzero(x < -0.015)
    if len(fwd) and y[fwd[0]] < 0.30 and (not len(back) or fwd[0] < back[0]):
        return 3
    # The first-pull sweep toward the lifter happens low down; the catch is further back still,
    # so the most rearward point must be looked for in the lower half of the pull only.
    top = int(np.argmax(y))
    low = np.flatnonzero(y[: top + 1] <= 0.5 * y[top])
    i_back = int(np.argmin(x[: int(low[-1]) + 1])) if len(low) else 0
    return 1 if np.max(x[i_back: top + 1]) > 0.0 else 2


def _pull(ev: dict, k: BarKinematics, ang: JointAngles | None, pose: PoseTrack | None, lift: str,
          body_scale: float | None = None, step: tuple[float, float] | None = None):
    """`body_scale` is metres per pixel at the lifter's depth; None means the plate scale. `step` is how far
    the feet moved over the floor by the catch, forward and sideways, when the camera's tilt is known."""
    lo, pv, ph, catch, _rec = (ev[n] for n in ("liftoff", "peak_velocity", "peak_height", "catch", "recovery_end"))
    x = k.fwd - k.fwd[lo]
    y = k.y - k.y[lo]
    is_snatch = lift == "snatch"
    name = "snatch" if is_snatch else "clean"

    def ref(threshold: str, source: str) -> tuple[str, str]:
        # the published values are snatch values: a clean is described, not judged against them
        return (threshold, source) if is_snatch else (UNJUDGED, NO_CLEAN_NORM)

    i_back = lo + int(np.argmin(x[lo: pv + 1]))
    i_fwd = i_back + int(np.argmax(x[i_back: ph + 1]))
    m = {
        "peak_velocity_mps": float(k.vy[pv]),
        "peak_height_m": float(y[ph]),
        "drop_to_catch_m": float(y[ph] - y[catch]),
        # absolute heights: the bar centre starts one plate radius above the platform
        "catch_over_peak_pct": float(100 * (y[catch] + PLATE_DIAMETER_M / 2) / (y[ph] + PLATE_DIAMETER_M / 2)),
        "rearward_sweep_m": float(0.0 - x[i_back]),
        "forward_excursion_m": float(x[i_fwd] - x[i_back]),
        "loop_to_catch_m": float(x[i_fwd] - x[catch]),
        "net_horizontal_m": float(x[catch]),
        "pull_time_s": float(k.t[pv] - k.t[lo]),
        "turnover_time_s": float(k.t[catch] - k.t[pv]),
        "trajectory_type": float(trajectory_type(x[lo: catch + 1], y[lo: catch + 1])),
    }
    f: list[Finding] = [
        Finding("trajectory_type", "info",
                f"Bar path is type {int(m['trajectory_type'])}. "
                + ("Elite lifters use all types, so this is descriptive, not a fault." if is_snatch else
                   "The types were described for the snatch; for a clean this is descriptive only."),
                m["trajectory_type"], "", "types 1-3",
                CUNANAN if is_snatch else f"classification from {CUNANAN}; no clean norm")
    ]

    v = m["rearward_sweep_m"]
    if v < 0.02:
        f.append(Finding("bar_away_off_floor", "fault" if is_snatch else "info",
                         f"The bar did not sweep back toward you in the first pull ({v * 100:+.0f} cm)."
                         + (" Keep it close: push through the whole foot and bring the bar in as the knees clear."
                            if is_snatch else ""),
                         v, "m", *ref("elite 0.06 ± 0.03 m toward the lifter", CUNANAN)))
    else:
        f.append(Finding("bar_sweep", "good" if is_snatch else "info",
                         f"Bar swept {v * 100:.0f} cm toward you off the floor.",
                         v, "m", *ref("elite 0.06 ± 0.03 m", CUNANAN)))

    # the forward-swing and loop limits are elite snatch mean ± SD, so they are snatch checks only
    v = m["forward_excursion_m"]
    if is_snatch and v > 0.09:
        f.append(Finding("bar_loop_forward", "fault" if v > 0.12 else "warn",
                         f"The bar swung {v * 100:.0f} cm forward after the hips met it. Finish the pull upward and "
                         "keep the bar brushing the body instead of bumping it out.",
                         v, "m", "elite 0.06 ± 0.03 m; flagged above 0.09 m", CUNANAN))

    v = m["net_horizontal_m"]
    if v > 0.02:
        f.append(Finding("caught_forward", "fault" if is_snatch else "info",
                         f"You received the bar {v * 100:.0f} cm in front of where it started."
                         + (" Missed snatches in elite competition are typically lost forward like this."
                            if is_snatch else ""),
                         v, "m", *ref("elite catch 0.10-0.12 m behind the start", NAGAO)))
    elif is_snatch and m["loop_to_catch_m"] < 0.05 and v > -0.03:
        f.append(Finding("small_loop", "warn",
                         "The bar came back very little between the top of the pull and the catch.",
                         m["loop_to_catch_m"], "m", "elite 0.11 ± 0.05 m", NAGAO))

    v = m["peak_velocity_mps"]
    if is_snatch:
        if v < 1.6:
            f.append(Finding("slow_pull", "warn",
                             f"Peak bar speed was {v:.2f} m/s, low for a snatch. With heavy loads that leaves little "
                             "time to get under the bar.", v, "m/s", "elite 1.8-1.9 ± 0.13 m/s; flagged below 1.6", CUNANAN))
        else:
            f.append(Finding("pull_speed", "good", f"Peak bar speed {v:.2f} m/s.", v, "m/s",
                             "elite 1.8-1.9 ± 0.13 m/s", CUNANAN))
    else:
        f.append(Finding("pull_speed", "info", f"Peak bar speed {v:.2f} m/s.", v, "m/s", UNJUDGED, NO_CLEAN_NORM))

    v = m["drop_to_catch_m"]
    if is_snatch and v > 0.22:
        f.append(Finding("large_drop", "warn",
                         f"The bar dropped {v * 100:.0f} cm from its peak before you fixed it. You pulled it higher "
                         "than needed or were late getting under; meet the bar sooner.",
                         v, "m", "elite 0.15-0.17 ± 0.04 m; flagged above 0.22", NAGAO))
    elif is_snatch:
        f.append(Finding("drop", "good", f"Bar dropped {v * 100:.0f} cm into the catch.", v, "m",
                         "elite 0.15-0.17 ± 0.04 m", NAGAO))

    if ang is not None and pose is not None:
        f.extend(_pull_body(ev, k, ang, pose, m, name, k.m_per_px if body_scale is None else body_scale, step))
    return m, f


def _pull_body(ev: dict, k: BarKinematics, ang: JointAngles, pose: PoseTrack, m: dict, name: str,
               body_scale: float, step: tuple[float, float] | None = None) -> list[Finding]:
    lo, pv, catch = ev["liftoff"], ev["peak_velocity"], ev["catch"]
    f = []
    # early arm bend: elbow flexes while the bar is still being accelerated by the legs
    seg = ang.elbow[lo: pv + 1]
    if np.isfinite(seg[: max(1, len(seg) // 4)]).any():  # needs the straight arm at the start to compare with
        bend = float(np.nanmax(seg[: max(1, len(seg) // 4)]) - np.nanmin(seg[: max(1, int(0.85 * len(seg)))]))
        m["arm_bend_before_peak_deg"] = bend
        if bend > 30:
            f.append(Finding("early_arm_bend", "warn",
                             f"Your elbows bent about {bend:.0f}° before the bar reached top speed. Keep the arms long "
                             "until the hips and knees finish extending.", bend, "deg", "flagged above 30°", CONVENTION))
    # hips shooting up: torso tips forward between liftoff and the bar passing the knee
    s = ang.side
    knee_y = fill_gaps(pose.point(f"{s}_knee"))[:, 1]
    rise = k.y - k.y[lo]
    ank_y = fill_gaps(pose.point(f"{s}_ankle"))[:, 1]
    shin = (ank_y[lo: lo + 3] - knee_y[lo: lo + 3]) * body_scale
    knee_h = float(np.nanmedian(shin)) if np.isfinite(shin).any() else 0.0  # knee never seen: use the 10 cm floor
    past = np.flatnonzero(rise[lo: pv + 1] > max(0.1, knee_h - PLATE_DIAMETER_M / 2 + 0.08))
    if len(past) and np.isfinite(ang.torso_lean[lo]):
        i_knee = lo + int(past[0])
        tip = float(np.nanmax(ang.torso_lean[lo: i_knee + 1]) - ang.torso_lean[lo])
        m["torso_tip_first_pull_deg"] = tip
        if tip > 12:
            f.append(Finding("hips_rise_early", "warn",
                             f"Your chest tipped forward about {tip:.0f}° in the first pull, so the hips rose faster "
                             "than the shoulders. Hold the back angle until the bar passes the knees.",
                             tip, "deg", "flagged above 12°", CONVENTION))
    # feet: where they land relative to where they started
    heel = fill_gaps(pose.point(f"{s}_heel"))[:, 0]
    if np.isfinite(heel[[lo, catch]]).all():
        end = min(len(heel), catch + 5)
        jump = float((np.nanmedian(heel[catch:end]) - np.nanmedian(heel[max(0, lo - 3): lo + 1])) * body_scale * k.facing)
        if step is not None:
            jump, m["foot_sideways_m"] = step[0], step[1] * k.facing  # the nearer plate is on the right of a lifter facing right
        m["foot_displacement_m"] = jump
        if jump > 0.06:
            f.append(Finding("jump_forward", "warn",
                             f"Your feet landed {jump * 100:.0f} cm forward of where they started, chasing the bar.",
                             jump, "m", "flagged above 0.06 m forward", CONVENTION))
        elif jump < -0.12:
            f.append(Finding("jump_back", "info", f"Your feet landed {-jump * 100:.0f} cm behind the start.",
                             jump, "m", "", CONVENTION))
    # press-out: elbows still extending after the bar has been received overhead
    if name == "snatch":
        after = ang.elbow[catch: ev["recovery_end"] + 1]
        if len(after) > 3 and np.isfinite(after[0]):
            press = float(np.nanmax(after) - after[0])
            m["elbow_extension_after_catch_deg"] = press
            if after[0] < 150 and press > 20:
                f.append(Finding("press_out", "fault",
                                 f"The elbows were bent about {180 - after[0]:.0f}° at the catch and straightened "
                                 "afterwards. In competition that is a press-out and a no-lift.",
                                 press, "deg", "elbows must be locked when the bar is received", "IWF rule"))
    return f


# ---------------------------------------------------------------------------- jerk


def _jerk(ev: dict, k: BarKinematics, stature: float | None):
    ds, db, pv, ph, catch = (ev[n] for n in
                             ("jerk_dip_start", "jerk_dip_bottom", "jerk_peak_velocity", "jerk_peak_height", "jerk_catch"))
    dip = float(k.y[ds] - k.y[db])
    last = segment._descent_start(k.vy, db, ds)  # a dip that was paused is reversed from the bar's last sinking
    i_fast = last + int(np.argmin(k.vy[last: db + 1]))
    m = {
        "jerk_dip_depth_m": dip,
        "jerk_dip_time_s": float(k.t[db] - k.t[ds]),
        "jerk_braking_time_s": float(k.t[db] - k.t[i_fast]),
        "jerk_dip_forward_m": float(np.max(k.fwd[ds: pv + 1]) - k.fwd[ds]),
        "jerk_peak_velocity_mps": float(k.vy[pv]),
        "jerk_drive_height_m": float(k.y[ph] - k.y[ds]),
        "jerk_drop_to_catch_m": float(k.y[ph] - k.y[catch]),
    }
    f: list[Finding] = []
    if stature:
        pct = 100 * dip / stature
        m["jerk_dip_depth_pct_stature"] = pct
        if pct > 13:
            f.append(Finding("jerk_dip_deep", "warn",
                             f"Jerk dip was {pct:.0f}% of your height. A deep dip is slow to reverse and tips the chest "
                             "forward; keep it short and sharp.", pct, "%", "elite about 10%; flagged above 13%", GRABE))
        elif pct < 6:
            f.append(Finding("jerk_dip_shallow", "info", f"Jerk dip was shallow at {pct:.0f}% of your height.",
                             pct, "%", "elite about 10%", GRABE))
    v = m["jerk_dip_forward_m"]
    if v > 0.04:
        f.append(Finding("jerk_dip_forward", "warn",
                         f"The bar travelled {v * 100:.0f} cm forward in the dip and drive. Stay on the whole foot and "
                         "dip straight down so the bar goes up, not out.",
                         v, "m", "elite about 0.017 m; flagged above 0.04", GRABE))
    v = m["jerk_braking_time_s"]
    if v > 0.22:
        f.append(Finding("jerk_slow_reversal", "warn",
                         f"It took {v:.2f} s to stop the dip and reverse. A quicker change of direction uses the bar's "
                         "whip.", v, "s", "optimal about 0.14 s; flagged above 0.22", GRABE))
    v = m["jerk_peak_velocity_mps"]
    if v < 1.4:
        f.append(Finding("jerk_weak_drive", "warn", f"Drive speed peaked at {v:.2f} m/s.", v, "m/s",
                         "at least 1.4 m/s", GRABE))
    else:
        f.append(Finding("jerk_drive", "good", f"Jerk drive speed {v:.2f} m/s.", v, "m/s", "at least 1.4 m/s", GRABE))
    return m, f


def _push_press(ev: dict, k: BarKinematics, stature: float | None):
    """The dip and drive measured as in a jerk, but not judged: the published norms are for the jerk.

    Nothing is said about a catch, because the bar is pressed to the top and not dropped under.
    """
    m, _ = _jerk(ev, k, stature)
    del m["jerk_drop_to_catch_m"]
    f: list[Finding] = []
    pct = m.get("jerk_dip_depth_pct_stature")
    if pct is not None:
        f.append(Finding("press_dip", "info", f"Dip was {pct:.0f}% of your height.", pct, "%",
                         "jerk: elite about 10%", NO_PRESS_NORM))
    v = m["jerk_dip_forward_m"]
    f.append(Finding("press_dip_forward", "info", f"The bar travelled {v * 100:.0f} cm forward in the dip and drive.",
                     v, "m", "jerk: elite about 0.017 m", NO_PRESS_NORM))
    v = m["jerk_braking_time_s"]
    f.append(Finding("press_reversal", "info", f"The dip was stopped and reversed in {v:.2f} s.", v, "s",
                     "jerk: optimal about 0.14 s", NO_PRESS_NORM))
    v = m["jerk_peak_velocity_mps"]
    f.append(Finding("press_drive", "info", f"Drive speed peaked at {v:.2f} m/s.", v, "m/s",
                     "jerk: at least 1.4 m/s", NO_PRESS_NORM))
    return m, f


# --------------------------------------------------------------------------- squat


def _squat(i: int, r: segment.Rep, k: BarKinematics, ang: JointAngles | None, pose: PoseTrack | None, lift: str,
           body_scale: float | None = None):
    """`body_scale` is metres per pixel at the lifter's depth; None means the plate scale."""
    st, b, end = r.events["descent_start"], r.events["bottom"], r.events["ascent_end"]
    x = k.fwd - k.fwd[st]
    asc_v = k.vy[b: end + 1]
    m = {
        "depth_bar_travel_m": float(k.y[st] - k.y[b]),
        "eccentric_time_s": float(k.t[b] - k.t[st]),
        "concentric_time_s": float(k.t[end] - k.t[b]),
        "mean_concentric_velocity_mps": float((k.y[end] - k.y[b]) / max(1e-6, k.t[end] - k.t[b])),
        "peak_concentric_velocity_mps": float(np.max(asc_v)),
        "bar_horizontal_range_m": float(np.ptp(x[st: end + 1])),
        "bar_forward_at_bottom_m": float(x[b]),
    }
    f: list[Finding] = []

    # sticking region: velocity minimum between the first velocity peak out of the hole and the main peak
    main = int(np.argmax(asc_v))
    if main > 4:
        first = int(np.argmax(asc_v[: max(2, main // 2)]))
        low = first + int(np.argmin(asc_v[first: main + 1]))
        if first < low < main and 0.0 < asc_v[low] < 0.85 * asc_v[first]:
            m["sticking_velocity_mps"] = float(asc_v[low])
            m["sticking_height_m"] = float(k.y[b + low] - k.y[b])
            sev = "warn" if asc_v[low] < 0.1 else "info"
            f.append(Finding("sticking_point", sev,
                             f"Bar slowed to {asc_v[low]:.2f} m/s at {m['sticking_height_m'] * 100:.0f} cm above the "
                             "bottom" + (", which is close to a maximal grind." if sev == "warn" else "."),
                             float(asc_v[low]), "m/s", "1RM lifts dip to about 0.09 m/s at 0.21 m", TILLAAR))

    v = m["bar_horizontal_range_m"]
    if v > 0.08:
        fwd = x[b] > 0
        f.append(Finding("bar_path_drift", "warn",
                         f"The bar wandered {v * 100:.0f} cm horizontally" +
                         (" and was forward at the bottom. Keep the weight over mid-foot." if fwd else "."),
                         v, "m", "flagged above 0.08 m", CONVENTION))
    else:
        f.append(Finding("bar_path", "good", f"Bar stayed within {v * 100:.0f} cm of vertical.", v, "m",
                         "flagged above 0.08 m", CONVENTION))

    if ang is not None and pose is not None:
        s = ang.side
        hip = smooth(fill_gaps(pose.point(f"{s}_hip")), k_fps(k))
        knee = smooth(fill_gaps(pose.point(f"{s}_knee")), k_fps(k))
        scale = k.m_per_px if body_scale is None else body_scale
        below = float((hip[b, 1] - knee[b, 1]) * scale)  # image y grows downward
        # a joint hidden at the bottom (often the hip, behind the plates) gives NaN: report nothing for it
        for name, v in (("hip_below_knee_m", below), ("knee_angle_bottom_deg", ang.knee[b]),
                        ("torso_lean_bottom_deg", ang.torso_lean[b]), ("shin_lean_bottom_deg", ang.shin_lean[b])):
            if np.isfinite(v):
                m[name] = float(v)
        if below < -0.03:
            f.append(Finding("depth_high", "fault",
                             f"Hip joint stayed {-below * 100:.0f} cm above the knee at the bottom: above parallel.",
                             below, "m", "hip crease below the top of the knee", PARALLEL))
        elif below < 0.02:
            f.append(Finding("depth_borderline", "info",
                             "Depth is right around parallel; too close to call from keypoints alone.",
                             below, "m", "hip crease below the top of the knee", PARALLEL))
        elif np.isfinite(below):
            f.append(Finding("depth", "good", f"Hip dropped {below * 100:.0f} cm below the knee.", below, "m",
                             "hip crease below the top of the knee", PARALLEL))

        # good-morning squat: torso tips further forward on the way up than it was at the bottom
        third = b + max(2, (end - b) // 3)
        tip = float(np.nanmax(ang.torso_lean[b: third + 1]) - ang.torso_lean[b]) if np.isfinite(ang.torso_lean[b]) else np.nan
        if np.isfinite(tip):
            m["torso_tip_out_of_hole_deg"] = tip
        if tip > 10:
            f.append(Finding("hips_shoot_up", "warn",
                             f"Your chest dropped about {tip:.0f}° coming out of the bottom, so the hips rose before "
                             "the bar. Drive the shoulders up with the hips.", tip, "deg", "flagged above 10°", CONVENTION))
        diff = float(ang.torso_lean[b] - ang.shin_lean[b])
        if np.isfinite(diff):
            m["torso_minus_shin_deg"] = diff
        limit = 15 if lift == "front_squat" else 25
        if diff > limit:
            f.append(Finding("torso_forward", "info",
                             f"Torso leaned {diff:.0f}° more than the shins at the bottom" +
                             (", which makes a front rack hard to hold." if lift == "front_squat" else "."),
                             diff, "deg", f"flagged above {limit}°", CONVENTION))
    return RepAnalysis(index=i + 1, start=r.start, end=r.end, events=r.events, metrics=m,
                       findings=[_with_rep(x_, i + 1) for x_ in f])


def _with_rep(f: Finding, rep: int) -> Finding:
    f.rep = rep
    return f


def k_fps(k: BarKinematics) -> float:
    return 1.0 / (k.t[1] - k.t[0])


def _squat_set_findings(out: LiftAnalysis) -> None:
    v = [r.metrics["mean_concentric_velocity_mps"] for r in out.reps]
    if len(v) >= 3:
        loss = 100 * (max(v) - v[-1]) / max(v)
        out.notes.append(f"Velocity loss across the set: {loss:.0f}% (fastest rep {max(v):.2f} m/s, last {v[-1]:.2f} m/s).")
