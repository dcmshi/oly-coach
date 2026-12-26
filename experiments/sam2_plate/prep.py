"""Stage 1: per clip, redo the project's plate detection + linking to get per-frame PLATE
centres (tracks.npz only stores the fused bar centre), pick the near-side plate track and
a prompt frame, and dump downscaled JPEG frames for SAM 2.

Reads the run folder (read only) and the source video; writes only under out/<key>/.
Usage: python prep.py <key> [<key> ...]
"""

from __future__ import annotations

import json
import sys
import time

import cv2
import numpy as np

from common import CLIPS, OUT, ROOT, SCALE, source_video


def main(key: str) -> None:
    from oly_coach.trackers import barbell as bb
    from oly_coach.trackers.plates import PlateDetector
    from oly_coach.types import PoseTrack

    run = ROOT / CLIPS[key]
    out = OUT / key
    (out / "frames").mkdir(parents=True, exist_ok=True)
    tracks = np.load(run / "tracks.npz")
    analysis = json.loads((run / "analysis.json").read_text())
    pose = PoseTrack(tracks["pose_xy"], tracks["pose_conf"])
    src = source_video(run)
    det = PlateDetector(ROOT / "models/plates.onnx", device="cpu")  # CPU: leave the GPU to the batch
    bg = bb.background_model(src, detector=det)
    priors = bb.priors_from_pose(pose)

    cap = cv2.VideoCapture(str(src))
    cands, raw = [], []
    t0 = time.time()
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= len(priors):
            break
        raw.append(det(frame))
        cands.append(bb.propose_learned(frame, priors[i], _Replay(raw[-1]), bg))
        small = cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "frames" / f"{i:05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
        i += 1
    cap.release()
    n = i
    print(f"{key}: {n} frames, detector {n / (time.time() - t0):.1f} fps (CPU, incl. decode + jpeg write)")
    priors = priors[:n]

    # same choice of plate tracks as barbell.track_bar
    def side(sign: int):
        res = []
        for c, p in zip(cands, priors):
            if len(c) and p.grip is not None:
                c = c[sign * (c[:, 0] - p.grip[0]) > 0.4 * p.r_expected]
            elif len(c):
                c = c[:0]
            res.append(c)
        return res

    def travels(track) -> bool:
        seen = track.conf > 0.5
        if seen.sum() < 5:
            return False
        r = float(np.median(track.radius_px[seen]))
        lo, hi = np.percentile(track.xy_px[seen], [5, 95], axis=0)
        return bool(np.max(hi - lo) > 0.5 * r)

    whole = bb._link_refined(cands, priors)
    halves = [bb._link_refined(side(s), priors) for s in (-1, 1)]
    halves = [h for h in halves if (h.conf > 0.5).mean() >= 0.08 and travels(h)]
    plates = halves if len(halves) == 2 or (halves and (halves[0].conf > 0.5).sum() > (whole.conf > 0.5).sum()) else [whole]
    plates = [t for t in plates if travels(t)] or plates
    # near-side plate = the bigger one in the image
    med_r = [float(np.nanmedian(p.radius_px[p.conf > 0.5])) for p in plates]
    near = plates[int(np.argmax(med_r))]
    print(f"  plate tracks: {len(plates)}, median radii {np.round(med_r, 1)}, "
          f"seen fractions {[round(float((p.conf > 0.5).mean()), 2) for p in plates]}")

    # per-frame box (w, h) of the chosen detection, from the raw detector rows
    wh = np.full((n, 2), np.nan)
    score = np.zeros(n)
    for t in np.flatnonzero(near.conf > 0.5):
        d = raw[t]
        j = int(np.argmin(np.hypot(d[:, 0] - near.xy_px[t, 0], d[:, 1] - near.xy_px[t, 1])))
        wh[t], score[t] = d[j, 2:4], d[j, 4]

    np.savez(
        out / "det.npz",
        plate_xy=near.xy_px[:n], plate_r=near.radius_px[:n], plate_conf=near.conf[:n], plate_wh=wh, plate_score=score,
        all_xy=np.stack([p.xy_px[:n] for p in plates]), all_conf=np.stack([p.conf[:n] for p in plates]),
        bar_xy=tracks["bar_xy"][:n], bar_conf=tracks["bar_conf"][:n], bar_r=tracks["bar_r"][:n],
        grip=np.array([p.grip if p.grip is not None else (np.nan, np.nan) for p in priors]),
        reps=np.array([(r["start"], r["end"]) for r in analysis["reps"]]).reshape(-1, 2),
        bg_plates=bg.plates if bg is not None and bg.plates is not None else np.empty((0, 5)),
        raw_n=np.array([len(d) for d in raw]),
    )
    np.save(out / "raw_dets.npy", np.array(raw, dtype=object), allow_pickle=True)
    if bg is not None and bg.bgr is not None:
        cv2.imwrite(str(out / "background.jpg"), cv2.resize(bg.bgr, None, fx=SCALE, fy=SCALE))


class _Replay:
    """Lets propose_learned reuse detector output already computed for the frame."""

    def __init__(self, rows):
        self.rows = rows

    def __call__(self, _frame):
        return self.rows


if __name__ == "__main__":
    for k in sys.argv[1:] or list(CLIPS):
        main(k)
