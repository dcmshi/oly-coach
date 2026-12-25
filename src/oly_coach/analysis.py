"""Per-rep metrics and rule-based feedback.

Bar metrics are compared with published elite values. Pose-based checks use
coaching conventions with generous margins, because markerless joint angles
differ from marker-based ones by roughly 10-15 degrees in the snatch
(Thiele et al. 2024). Every finding carries its threshold and where it came from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import segment
from .kinematics import PLATE_DIAMETER_M, BarKinematics, JointAngles, bar_kinematics, facing_direction, joint_angles
from .signal import fill_gaps, smooth
from .types import BarTrack, Finding, LiftAnalysis, PoseTrack, RepAnalysis

CUNANAN = "Cunanan et al. 2020 (elite snatch bar paths)"
NAGAO = "Nagao et al. 2019 (successful vs unsuccessful snatches)"
GRABE = "Grabe & Widule 1988 (jerk norms)"
TILLAAR = "van den Tillaar et al. 2024 (1RM squat sticking region)"
CONVENTION = "coaching convention, not a published threshold"
IPF = "IPF depth rule"


@dataclass
class Result:
    analysis: LiftAnalysis
    bar: BarKinematics
    angles: JointAngles | None
    stature_m: float | None


HORIZONTAL = {"bar_away_off_floor", "bar_loop_forward", "caught_forward", "small_loop", "bar_path_drift",
              "jerk_dip_forward", "jump_forward", "jump_back", "bar_sweep", "bar_path", "trajectory_type"}


def analyse(
    bar: BarTrack,
    fps: float,
    pose: PoseTrack | None = None,
    lift: str | None = None,
    height_m: float | None = None,
) -> Result:
    """Full analysis. `height_m` is the lifter's real height; it sets the scale for body
    measurements, which matters when the camera is off to one side and the plate is
    nearer the lens than the lifter is."""
    facing = facing_direction(pose) if pose is not None else 1
    k = bar_kinematics(bar, fps, facing=facing)
    angles = joint_angles(pose, fps, facing) if pose is not None else None
    stature = None
    global _BODY_SCALE
    _BODY_SCALE = k.m_per_px
    if pose is not None:
        from .trackers.barbell import stature_px

        stature = stature_px(pose) * k.m_per_px
        if height_m:
            _BODY_SCALE = height_m / stature_px(pose)

    notes = []
    if lift is None:
        lift, why = segment.classify_lift(k, pose)
        notes.append(f"Detected lift: {lift.replace('_', ' ')} ({why}).")
    if pose is None:
        notes.append("No pose available: horizontal direction assumes the lifter faces image right; body checks skipped.")
    unreliable = False  # decided once the reps are known: only frames inside lifts matter
    oblique = k.view_aspect < 0.85
    if oblique:
        off = float(np.degrees(np.arccos(k.view_aspect)))
        notes.append(
            f"Camera is about {off:.0f}° off side-on (the plate appears as an ellipse). Vertical bar metrics hold up; "
            "horizontal bar travel cannot be measured reliably from here, so those checks are left out, and joint "
            "angles are approximate. Film from directly side-on, at hip height, for the full set of checks."
        )
    if height_m and stature is not None:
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
    if lift in ("back_squat", "front_squat"):
        reps = segment.squat_reps(k, pose=pose)
        out.reps = [_squat(i, r, k, angles, pose, lift) for i, r in enumerate(reps)]
        _squat_set_findings(out)
    elif lift == "jerk":
        reps = segment.jerk_reps(k, pose)
        out.reps = [_finish(i, r, _jerk(r.events, k, stature)) for i, r in enumerate(reps)]
    else:
        reps = segment.pull_reps(k, pose=pose, with_jerk=lift == "clean_and_jerk")
        for i, r in enumerate(reps):
            m, f = _pull(r.events, k, angles, pose, lift)
            if "jerk_end" in r.events:
                jm, jf = _jerk(r.events, k, stature)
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
    if unreliable:
        for r in out.reps:
            r.findings = [f for f in r.findings if f.severity == "info"]
    if oblique:  # horizontal measurements are not trustworthy enough to judge, well or badly
        for r in out.reps:
            r.findings = [f for f in r.findings if f.code not in HORIZONTAL]
    return Result(out, k, angles, stature)


_BODY_SCALE = 1.0  # metres per pixel at the lifter's depth; set per call by analyse()


def _finish(i: int, r: segment.Rep, mf: tuple[dict, list[Finding]]) -> RepAnalysis:
    metrics, findings = mf
    for f in findings:
        f.rep = i + 1
    return RepAnalysis(index=i + 1, start=r.start, end=r.end, events=r.events, metrics=metrics, findings=findings)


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


def _pull(ev: dict, k: BarKinematics, ang: JointAngles | None, pose: PoseTrack | None, lift: str):
    lo, pv, ph, catch, _rec = (ev[n] for n in ("liftoff", "peak_velocity", "peak_height", "catch", "recovery_end"))
    x = k.x - k.x[lo]
    y = k.y - k.y[lo]
    is_snatch = lift == "snatch"
    name = "snatch" if is_snatch else "clean"

    i_back = lo + int(np.argmin(x[lo: pv + 1]))
    i_fwd = i_back + int(np.argmax(x[i_back: ph + 1]))
    m = {
        "peak_velocity_mps": float(k.vy[pv]),
        "peak_height_m": float(y[ph]),
        "drop_to_catch_m": float(y[ph] - y[catch]),
        # absolute heights: the bar centre starts one plate radius above the platform
        "catch_over_peak_pct": float(100 * (y[catch] + PLATE_DIAMETER_M / 2) / (y[ph] + PLATE_DIAMETER_M / 2)),
        "rearward_sweep_m": float(-x[i_back]),
        "forward_excursion_m": float(x[i_fwd] - x[i_back]),
        "loop_to_catch_m": float(x[i_fwd] - x[catch]),
        "net_horizontal_m": float(x[catch]),
        "pull_time_s": float(k.t[pv] - k.t[lo]),
        "turnover_time_s": float(k.t[catch] - k.t[pv]),
        "trajectory_type": float(trajectory_type(x[lo: catch + 1], y[lo: catch + 1])),
    }
    f: list[Finding] = [
        Finding("trajectory_type", "info",
                f"Bar path is type {int(m['trajectory_type'])}. Elite lifters use all types, so this is descriptive, "
                "not a fault.", m["trajectory_type"], "", "types 1-3", CUNANAN)
    ]

    v = m["rearward_sweep_m"]
    if v < 0.02:
        f.append(Finding("bar_away_off_floor", "fault",
                         f"The bar did not sweep back toward you in the first pull ({v * 100:+.0f} cm). Keep it close: "
                         "push through the whole foot and bring the bar in as the knees clear.",
                         v, "m", "elite 0.06 ± 0.03 m toward the lifter", CUNANAN))
    else:
        f.append(Finding("bar_sweep", "good", f"Bar swept {v * 100:.0f} cm toward you off the floor.",
                         v, "m", "elite 0.06 ± 0.03 m", CUNANAN))

    v = m["forward_excursion_m"]
    if v > 0.09:
        f.append(Finding("bar_loop_forward", "fault" if v > 0.12 else "warn",
                         f"The bar swung {v * 100:.0f} cm forward after the hips met it. Finish the pull upward and "
                         "keep the bar brushing the body instead of bumping it out.",
                         v, "m", "elite 0.06 ± 0.03 m; flagged above 0.09 m", CUNANAN))

    v = m["net_horizontal_m"]
    if v > 0.02:
        f.append(Finding("caught_forward", "fault",
                         f"You received the bar {v * 100:.0f} cm in front of where it started."
                         + (" Missed snatches in elite competition are typically lost forward like this."
                            if is_snatch else ""),
                         v, "m", "elite catch 0.10-0.12 m behind the start", NAGAO))
    elif m["loop_to_catch_m"] < 0.05 and v > -0.03:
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
        f.append(Finding("pull_speed", "info", f"Peak bar speed {v:.2f} m/s.", v, "m/s",
                         "no verified clean norm; roughly 1.2-1.6 m/s is typical", "recalled from Garhammer, unverified"))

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
        f.extend(_pull_body(ev, k, ang, pose, m, name))
    return m, f


def _pull_body(ev: dict, k: BarKinematics, ang: JointAngles, pose: PoseTrack, m: dict, name: str) -> list[Finding]:
    lo, pv, catch = ev["liftoff"], ev["peak_velocity"], ev["catch"]
    f = []
    # early arm bend: elbow flexes while the bar is still being accelerated by the legs
    seg = ang.elbow[lo: pv + 1]
    if np.isfinite(seg).any():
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
    knee_h = float(np.nanmedian((ank_y[lo: lo + 3] - knee_y[lo: lo + 3]) * _BODY_SCALE))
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
        jump = float((np.nanmedian(heel[catch:end]) - np.nanmedian(heel[max(0, lo - 3): lo + 1])) * _BODY_SCALE * k.facing)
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
        if np.isfinite(after).any() and len(after) > 3:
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
    i_fast = ds + int(np.argmin(k.vy[ds: db + 1]))
    m = {
        "jerk_dip_depth_m": dip,
        "jerk_dip_time_s": float(k.t[db] - k.t[ds]),
        "jerk_braking_time_s": float(k.t[db] - k.t[i_fast]),
        "jerk_dip_forward_m": float(np.max(k.x[ds: pv + 1]) - k.x[ds]),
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


# --------------------------------------------------------------------------- squat


def _squat(i: int, r: segment.Rep, k: BarKinematics, ang: JointAngles | None, pose: PoseTrack | None, lift: str):
    st, b, end = r.events["descent_start"], r.events["bottom"], r.events["ascent_end"]
    x = k.x - k.x[st]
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
        below = float((hip[b, 1] - knee[b, 1]) * _BODY_SCALE)  # image y grows downward
        m["hip_below_knee_m"] = below
        m["knee_angle_bottom_deg"] = float(ang.knee[b])
        m["torso_lean_bottom_deg"] = float(ang.torso_lean[b])
        m["shin_lean_bottom_deg"] = float(ang.shin_lean[b])
        if below < -0.03:
            f.append(Finding("depth_high", "fault",
                             f"Hip joint stayed {-below * 100:.0f} cm above the knee at the bottom: above parallel.",
                             below, "m", "hip crease below the top of the knee", IPF))
        elif below < 0.02:
            f.append(Finding("depth_borderline", "info",
                             "Depth is right around parallel; too close to call from keypoints alone.",
                             below, "m", "hip crease below the top of the knee", IPF))
        else:
            f.append(Finding("depth", "good", f"Hip dropped {below * 100:.0f} cm below the knee.", below, "m",
                             "hip crease below the top of the knee", IPF))

        # good-morning squat: torso tips further forward on the way up than it was at the bottom
        third = b + max(2, (end - b) // 3)
        tip = float(np.nanmax(ang.torso_lean[b: third + 1]) - ang.torso_lean[b])
        m["torso_tip_out_of_hole_deg"] = tip
        if tip > 10:
            f.append(Finding("hips_shoot_up", "warn",
                             f"Your chest dropped about {tip:.0f}° coming out of the bottom, so the hips rose before "
                             "the bar. Drive the shoulders up with the hips.", tip, "deg", "flagged above 10°", CONVENTION))
        diff = float(ang.torso_lean[b] - ang.shin_lean[b])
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
