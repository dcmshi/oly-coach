"""Small 1D signal helpers: gap filling, smoothing, derivatives."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


def fill_gaps(x: np.ndarray, max_gap: int | None = None) -> np.ndarray:
    """Linearly interpolate NaN runs. Runs longer than max_gap frames stay NaN.

    Leading and trailing NaNs are held at the nearest valid value.
    Works on (N,) or (N, D) arrays.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim > 1:
        return np.stack([fill_gaps(x[:, i], max_gap) for i in range(x.shape[1])], axis=1)
    out = x.copy()
    ok = np.isfinite(x)
    if not ok.any():
        return out
    idx = np.arange(len(x))
    out[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    if max_gap is not None:
        run_start = None
        for i in range(len(x) + 1):
            missing = i < len(x) and not ok[i]
            if missing and run_start is None:
                run_start = i
            elif not missing and run_start is not None:
                if i - run_start > max_gap:
                    out[run_start:i] = np.nan
                run_start = None
    return out


def despike(x: np.ndarray, half: int = 3, k: float = 3.0) -> np.ndarray:
    """Hampel filter: replace samples far from the local median (tracker glitches) with that median."""
    x = np.asarray(x, dtype=float)
    if x.ndim > 1:
        return np.stack([despike(x[:, i], half, k) for i in range(x.shape[1])], axis=1)
    out = x.copy()
    n = len(x)
    for i in range(n):
        w = x[max(0, i - half): min(n, i + half + 1)]
        w = w[np.isfinite(w)]
        if len(w) < 3 or not np.isfinite(x[i]):
            continue
        med = np.median(w)
        mad = 1.4826 * np.median(np.abs(w - med))
        if abs(x[i] - med) > k * mad + 1e-9:
            out[i] = med
    return out


def _window(fps: float, seconds: float, n: int, order: int) -> int:
    w = round(fps * seconds) | 1  # force odd
    w = max(w, 5, order + 2 | 1)  # never fewer than 5 samples, whatever the frame rate
    if w > n:
        w = n if n % 2 else n - 1
    return w


def smooth(x: np.ndarray, fps: float, seconds: float = 0.17, order: int = 2, deriv: int = 0) -> np.ndarray:
    """Savitzky-Golay smoothing (or smoothed derivative, per second^deriv).

    A ~0.17 s quadratic window keeps the sharp reversal at the bottom of a
    catch while removing per-frame detector jitter.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < order + 2:
        return x.copy() if deriv == 0 else np.zeros_like(x)
    missing = ~np.isfinite(x)
    if missing.any():  # filter a gap-filled copy, then put the gaps back
        if missing.all():
            return x.copy()
        out = smooth(fill_gaps(x), fps, seconds, order, deriv)
        out[missing] = np.nan
        return out
    w = _window(fps, seconds, len(x), order)
    if w <= order:
        return x.copy() if deriv == 0 else np.gradient(x) * fps
    return savgol_filter(x, w, order, deriv=deriv, delta=1.0 / fps, axis=0, mode="interp")


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior angle at b for point tracks a-b-c, each (N, 2). Degrees."""
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, axis=-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def from_vertical_deg(lower: np.ndarray, upper: np.ndarray, facing: int = 1) -> np.ndarray:
    """Lean of the segment lower->upper from vertical, in image coords (y down).

    Positive means the upper point is ahead of the lower one in the direction
    the lifter faces (forward lean).
    """
    dx = (upper[..., 0] - lower[..., 0]) * facing
    dy = lower[..., 1] - upper[..., 1]
    return np.degrees(np.arctan2(dx, dy))
