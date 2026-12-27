"""Static summary figure: bar path per rep and bar speed over time."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..analysis import Result

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
EVENT_LABELS = {
    "liftoff": "lift-off", "peak_velocity": "peak speed", "peak_height": "peak height", "catch": "catch",
    "recovery_end": "stood up", "bottom": "bottom", "jerk_dip_bottom": "dip", "jerk_peak_velocity": "drive",
    "jerk_catch": "jerk catch",
}


def _style(ax) -> None:
    ax.set_facecolor("#ffffff")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def summary_figure(res: Result, path: str | Path, title: str = "") -> Path:
    k, reps = res.bar, res.analysis.reps
    fig, (ax_path, ax_v) = plt.subplots(
        1, 2, figsize=(12, 6), dpi=130, gridspec_kw={"width_ratios": [1, 1.7]}, facecolor="#ffffff"
    )
    _style(ax_path)
    _style(ax_v)

    # ---- bar path, each rep re-referenced to its own start
    shown = reps[: len(SERIES)]
    for r, colour in zip(shown, SERIES):
        s = slice(r.start, r.end + 1)
        if r.path:  # as measured from: the camera's tilt, its angle and the lifter's own shift sideways taken out
            x, y = np.array(r.path["forward_m"]) * 100, np.array(r.path["height_m"]) * 100
        else:
            x, y = (k.fwd[s] - k.fwd[r.start]) * 100, (k.y[s] - k.y[r.start]) * 100
        ax_path.plot(x, y, color=colour, linewidth=2, label=f"Rep {r.index}", solid_capstyle="round")
        ax_path.plot(x[0], y[0], "o", color=colour, markersize=8, markeredgecolor="#ffffff", markeredgewidth=2)
    ax_path.axvline(0, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
    ax_path.set_aspect("equal", adjustable="datalim")
    ax_path.set_xlabel("horizontal from start (cm)   ← toward lifter | away →", color=INK2, fontsize=9)
    ax_path.set_ylabel("height from start (cm)", color=INK2, fontsize=9)
    ax_path.set_title("Bar path", color=INK, fontsize=12, loc="left", fontweight="bold")
    how = res.analysis.horizontal
    if how.get("quality") in ("approximate", "left_out"):
        margin = how.get("margin_overhead_m", 0.0) * 100
        ax_path.set_title(f"±{margin:.0f} cm forward or back, filmed {how['angle_deg']:.0f}° off side-on" if how["quality"] == "approximate" else
                          "forward and back not reliable from this angle", color=INK2, fontsize=9, loc="right")
    if len(shown) > 1:
        ax_path.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="best")
    if len(reps) > len(SERIES):
        ax_path.text(0.02, 0.02, f"first {len(SERIES)} of {len(reps)} reps shown", transform=ax_path.transAxes,
                     color=INK2, fontsize=8)

    # ---- vertical bar speed over time
    ax_v.axhline(0, color=AXIS, linewidth=1)
    # Between reps the bar is on the floor or racked and the track only follows the lifter's hands,
    # so nothing is drawn there.
    for r, colour in zip(shown, SERIES):
        s = slice(r.start, r.end + 1)
        ax_v.plot(k.t[s], k.vy[s], color=colour, linewidth=2)
    if reps:  # label events on the first rep only, to keep the plot readable
        r, last_t = reps[0], -np.inf
        for name, frame in sorted(r.events.items(), key=lambda kv: kv[1]):
            if name not in EVENT_LABELS or k.t[frame] - last_t < 0.35:
                continue
            last_t = k.t[frame]
            ax_v.plot(k.t[frame], k.vy[frame], "o", color=SERIES[0], markersize=8, markeredgecolor="#ffffff",
                      markeredgewidth=2, zorder=3)
            up = k.vy[frame] >= 0
            ax_v.annotate(EVENT_LABELS[name], (k.t[frame], k.vy[frame]), xytext=(0, 9 if up else -9),
                          textcoords="offset points", ha="center", va="bottom" if up else "top", color=INK, fontsize=8)
    if reps:
        ax_v.set_xlim(k.t[reps[0].start] - 1.0, k.t[reps[-1].end] + 1.0)
    ax_v.set_xlabel("time (s)", color=INK2, fontsize=9)
    ax_v.set_ylabel("vertical bar speed (m/s)", color=INK2, fontsize=9)
    ax_v.set_title("Bar speed", color=INK, fontsize=12, loc="left", fontweight="bold")

    if title:
        fig.suptitle(title, color=INK, fontsize=13, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)
    return path
