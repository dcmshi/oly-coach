"""The bar's shaft as a line, read from the shaft map of the plate detector (when its model has one).

The map marks, per cell, how sure the model is that the lifter's bar passes through it. A bar
is straight, so the answer for a frame is one line: a point on it and its direction.
Only numpy and OpenCV are used here, so the training script can score a model with the same code.
"""

from __future__ import annotations

import cv2
import numpy as np

THRESHOLD = 0.4
MIN_CELLS = 6
MAX_THIN = 0.12  # width over length of the marked cells: more, and it is a blob, not a bar


def _fit(xs: np.ndarray, ys: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Weighted line through cells: centre, unit direction (pointing right), length and width in cells."""
    pts = np.stack([xs, ys], axis=1).astype(float)
    c = (pts * w[:, None]).sum(0) / w.sum()
    d = pts - c
    cov = (d * w[:, None]).T @ d / w.sum()
    val, vec = np.linalg.eigh(cov)
    u = vec[:, 1] if vec[0, 1] >= 0 else -vec[:, 1]
    along = d @ u
    return c, u, float(along.max() - along.min()), float(np.sqrt(max(val[0], 0.0)))


def fit_line(heat: np.ndarray, near: np.ndarray | None = None, reach: float | None = None,
             min_length: float = 8.0, threshold: float = THRESHOLD) -> np.ndarray | None:
    """(x, y, dx, dy, score) of the bar in a shaft map, in cells, or None if there is no bar to be seen.

    `near` and `reach` restrict the search to marks within `reach` cells of a point (the hands),
    so another bar in the room is not taken. The strongest run of marked cells is fitted, then
    refitted with any other run that lies on the same line, since the lifter's body breaks the
    bar into pieces.
    """
    mask = (heat > threshold).astype(np.uint8)
    n, lab = cv2.connectedComponents(mask, connectivity=8)
    best, best_sum = None, 0.0
    runs = []
    for k in range(1, n):
        ys, xs = np.nonzero(lab == k)
        if len(xs) < MIN_CELLS:
            continue
        if near is not None and reach is not None and np.min(np.hypot(xs - near[0], ys - near[1])) > reach:
            continue
        w = heat[ys, xs]
        runs.append((xs, ys, w))
        if w.sum() > best_sum:
            best, best_sum = len(runs) - 1, float(w.sum())
    if best is None:
        return None
    xs, ys, w = runs[best]
    c, u, length, _ = _fit(xs, ys, w)
    normal = np.array([-u[1], u[0]])
    for i, (ox, oy, ow) in enumerate(runs):  # pieces of the same bar on the far side of the lifter
        if i != best and np.max(np.abs((np.stack([ox, oy], 1) - c) @ normal)) < 2.5 + 0.05 * length:
            xs, ys, w = np.concatenate([xs, ox]), np.concatenate([ys, oy]), np.concatenate([w, ow])
    c, u, length, width = _fit(xs, ys, w)
    if length < min_length or width > MAX_THIN * length:
        return None
    return np.array([c[0], c[1], u[0], u[1], float(w.mean())])


def height_at(line: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """The point of the line nearest to where the bar was thought to be.

    For a bar that runs across the image this keeps the given x and takes the height from the
    line, because the height is what the line knows and the x is not. For one that runs up the
    image it is the perpendicular foot.
    """
    c, u = line[:2], line[2:4]
    if abs(u[0]) >= abs(u[1]):
        return np.array([xy[0], c[1] + (xy[0] - c[0]) * u[1] / u[0]])
    return c + ((xy - c) @ u) * u
