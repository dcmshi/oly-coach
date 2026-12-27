"""Annotated video: skeleton, plate, and the bar path coloured by speed."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from ..analysis import Result
from ..types import KP, SHAFT_CONF, SKELETON, BarTrack, PoseTrack
from ..video import Writer

MAX_SPEED = 2.5  # m/s mapped to the top of the colour scale
_LUT = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(256, 3)
PHASES = {
    "liftoff": "pull", "peak_velocity": "turnover", "peak_height": "turnover", "catch": "recovery",
    "recovery_end": "standing", "descent_start": "descent", "bottom": "ascent", "ascent_end": "standing",
    "jerk_dip_start": "jerk dip", "jerk_dip_bottom": "jerk drive", "jerk_peak_velocity": "jerk turnover",
    "jerk_catch": "jerk recovery", "jerk_end": "standing",
}


def speed_colour(v: float) -> tuple[int, int, int]:
    b, g, r = (int(c) for c in _LUT[int(np.clip(v / MAX_SPEED, 0, 1) * 255)])
    return b, g, r


def _phase(events: dict[str, int], frame: int) -> str:
    current = ""
    for name, f in sorted(events.items(), key=lambda kv: kv[1]):
        if name == "peak_velocity" and "bottom" in events:
            continue  # squats have no turnover
        if frame >= f and name in PHASES:
            current = PHASES[name]
    return current


def _text(img, text: str, org: tuple[int, int], scale: float, colour=(255, 255, 255)) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(2, int(scale * 5)), cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, max(1, int(scale * 2)), cv2.LINE_AA)


def render(
    frames: Iterable[np.ndarray],
    out_path: str | Path,
    fps: float,
    res: Result,
    bar: BarTrack,
    pose: PoseTrack | None = None,
) -> Path:
    k, an = res.bar, res.analysis
    # smoothed pixel path, rebuilt from the metric trajectory so overlay and metrics agree
    first = int(np.argmax(k.valid))
    origin = bar.xy_px[first]
    px = np.stack([origin[0] + k.x * k.view_aspect * k.facing / k.m_per_px, origin[1] - k.y / k.m_per_px], axis=1)
    px = px - (px[first] - origin)
    speed = k.speed
    rep_of = np.full(len(px), -1)
    for i, r in enumerate(an.reps):
        rep_of[r.start: r.end + 1] = i

    writer = None
    for t, frame in enumerate(frames):
        if t >= len(px):
            break
        h, w = frame.shape[:2]
        if writer is None:
            writer = Writer(out_path, fps, (w, h))
        u = max(1, round(h / 360))  # line-width unit so 4K and 480p look alike
        img = frame.copy()

        if pose is not None:
            pts, conf = pose.xy_px[t], pose.conf[t]
            for a, b in SKELETON:
                ia, ib = KP[a], KP[b]
                if conf[ia] > 0.3 and conf[ib] > 0.3:
                    cv2.line(img, tuple(map(int, pts[ia])), tuple(map(int, pts[ib])), (255, 255, 255), 2 * u, cv2.LINE_AA)
            for i in range(len(pts)):
                if conf[i] > 0.3 and i not in (1, 2, 3, 4):
                    cv2.circle(img, tuple(map(int, pts[i])), 3 * u, (60, 200, 255), -1, cv2.LINE_AA)

        ri = rep_of[t]
        if ri < 0:  # between reps, keep showing the last finished rep's path
            done = [i for i, r in enumerate(an.reps) if r.end < t]
            ri = done[-1] if done else -1
        if ri >= 0:
            r = an.reps[ri]
            x0 = int(px[r.start, 0])
            cv2.line(img, (x0, 0), (x0, h), (200, 200, 200), u, cv2.LINE_AA)
            end = min(t, r.end)
            for j in range(r.start + 1, end + 1):
                cv2.line(img, tuple(map(int, px[j - 1])), tuple(map(int, px[j])), speed_colour(speed[j]), 3 * u, cv2.LINE_AA)

        if np.isfinite(bar.xy_px[t]).all() and np.isfinite(bar.radius_px[t]):
            seen = bar.conf[t] > 0.5
            colour = (80, 255, 80) if seen else (255, 200, 0) if bar.conf[t] >= SHAFT_CONF else (0, 200, 255)
            if bar.ends_px is not None and np.isfinite(bar.ends_px[t]).all():  # the barbell, tip to tip
                a, b = bar.ends_px[t]
                cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), colour, u, cv2.LINE_AA)
            cv2.circle(img, tuple(map(int, bar.xy_px[t])), int(bar.radius_px[t]), colour, u, cv2.LINE_AA)
        cv2.circle(img, tuple(map(int, px[t])), 4 * u, (255, 255, 255), -1, cv2.LINE_AA)

        s = h / 900
        _text(img, an.lift.replace("_", " "), (int(20 * s), int(40 * s)), 1.0 * s)
        if rep_of[t] >= 0:
            r = an.reps[rep_of[t]]
            _text(img, f"rep {r.index}  {_phase(r.events, t)}", (int(20 * s), int(80 * s)), 0.8 * s)
        _text(img, f"{k.vy[t]:+.2f} m/s", (int(20 * s), int(120 * s)), 0.8 * s, speed_colour(speed[t]))
        writer.write(img)
    if writer is None:
        raise ValueError("no frames to render")
    writer.close()
    return Path(out_path)
