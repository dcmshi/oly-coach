"""Small 1D signal helpers: gap filling, smoothing, derivatives."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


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


CUTOFF_HZ = 6.0  # the usual low-pass for bar kinematics from video (4-6 Hz in the weightlifting literature)


def _butter(x: np.ndarray, fps: float, cutoff_hz: float) -> np.ndarray:
    """Zero-lag 4th-order Butterworth low-pass: a 2nd-order filter run forwards and backwards.

    The cut-off of each pass is raised so the pair together is -3 dB at `cutoff_hz` (Winter's
    correction for two passes, applied to the pre-warped frequency so it also holds at low
    frame rates). Signals too short to filter are returned as they are.
    """
    if cutoff_hz >= 0.45 * fps:  # nothing left between the cut-off and the Nyquist frequency to remove
        return x.copy()
    wn = 2 / np.pi * np.arctan(np.tan(np.pi * cutoff_hz / fps) / 0.802)
    if len(x) < 10 or wn <= 0:
        return x.copy()
    coeffs = butter(2, wn)
    # pad by a few periods of the cut-off so the start-up transient has died away before the data begins
    pad = min(len(x) - 1, max(9, int(3 * fps / cutoff_hz)))
    return filtfilt(coeffs[0], coeffs[1], x, padlen=pad, axis=0)


def smooth(x: np.ndarray, fps: float, cutoff_hz: float = CUTOFF_HZ, deriv: int = 0) -> np.ndarray:
    """Low-pass filtered signal, or its derivative per second^deriv by central differences.

    A zero-lag Butterworth is what bar-kinematics papers filter with, so speeds computed here
    can be set beside published ones. NaN gaps are filled for the filter and put back after.
    """
    x = np.asarray(x, dtype=float)
    missing = ~np.isfinite(x)
    if missing.any():  # filter a gap-filled copy, then put the gaps back
        if missing.all():
            return x.copy()
        out = smooth(fill_gaps(x), fps, cutoff_hz, deriv)
        out[missing] = np.nan
        return out
    if len(x) < 4:
        return x.copy() if deriv == 0 else np.zeros_like(x)
    out = _butter(x, fps, cutoff_hz)
    for _ in range(deriv):
        out = np.gradient(out, axis=0) * fps
    return out


def residual_cutoff(x: np.ndarray, fps: float) -> float | None:
    """Cut-off frequency the signal itself asks for, by Winter's residual analysis.

    The RMS difference between the signal and its filtered self is found for a range of
    cut-offs. At high cut-offs only noise is being removed and the residual falls on a
    straight line; where that line meets zero frequency is the noise level, and the chosen
    cut-off is the lowest one whose residual has come down to it. None if there is too
    little signal to say.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 30 or np.ptp(x) == 0:
        return None
    freqs = np.arange(1.0, 0.4 * fps + 1e-9, 0.5)
    if len(freqs) < 6:
        return None
    resid = np.array([np.sqrt(np.mean((x - _butter(x, fps, f)) ** 2)) for f in freqs])
    tail = slice(len(freqs) * 3 // 5, None)
    slope, noise = np.polyfit(freqs[tail], resid[tail], 1)
    below = np.flatnonzero(resid <= max(noise, 0.0))
    return float(freqs[below[0]]) if len(below) and slope <= 0 else None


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
