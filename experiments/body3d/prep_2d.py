"""Run with the PROJECT venv:  .venv/Scripts/python.exe experiments/body3d/prep_2d.py

Reads the existing run (read-only) and writes, under experiments/body3d/out/:
  boxes.json   - per-frame square person boxes for GEM-X `pose-video --boxes`
  angles2d.npz - the project's current 2D angles (both sides) for the same frames
  meta.json    - frame range, events, source video path
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from oly_coach.kinematics import joint_angles
from oly_coach.types import PoseTrack

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs" / "w1d2" / "PXL_20251017_005210921.TS"
OUT = Path(__file__).resolve().parent / "out"
STEM = "PXL_20251017_005210921.TS"
REP = 0  # rep 1
PRE_S, POST_S = 1.0, 0.25
BOX_ENLARGE = 1.35  # keypoint extent -> square crop (GEM uses 1.2x a detector box, which is looser than keypoints)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    analysis = json.loads((RUN / "analysis.json").read_text())
    fps = analysis["fps"]
    rep = analysis["reps"][REP]
    ev = rep["events"]
    z = np.load(RUN / "tracks.npz")
    xy, conf = z["pose_xy"], z["pose_conf"]
    f0 = max(0, ev["liftoff"] - int(round(PRE_S * fps)))
    f1 = min(len(xy) - 1, ev["recovery_end"] + int(round(POST_S * fps)))
    frames = np.arange(f0, f1 + 1)

    index = json.loads((ROOT / "data" / "pose" / "index.json").read_text())
    video = next(v["path"] for v in index.values() if Path(v["path"]).stem == STEM)

    # Person boxes from confident keypoints, lightly smoothed over time.
    raw = []
    for f in frames:
        ok = conf[f] > 0.3
        p = xy[f][ok]
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        raw.append([(x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * BOX_ENLARGE])
    raw = np.array(raw)
    k = 5
    pad = np.pad(raw, ((k // 2, k // 2), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(pad[:, i], np.ones(k) / k, mode="valid") for i in range(3)], 1)
    boxes = {
        "frames": {
            str(int(f)): {"instances": [{"track_id": "lifter", "bbox": [float(v) for v in b]}]}
            for f, b in zip(frames, sm)
        }
    }
    (OUT / "boxes.json").write_text(json.dumps(boxes))

    pose = PoseTrack(xy, conf)
    out = {"frames": frames}
    for s in ("l", "r"):
        ja = joint_angles(pose, fps, facing=analysis["facing"], side=s)
        out[f"knee_{s}"] = ja.knee[frames]
        out[f"hip_{s}"] = ja.hip[frames]
        out[f"trunk_{s}"] = ja.torso_lean[frames]
    np.savez(OUT / "angles2d.npz", **out)
    (OUT / "meta.json").write_text(
        json.dumps(
            {
                "video": video,
                "fps": fps,
                "f0": int(f0),
                "f1": int(f1),
                "events": ev,
                "facing": analysis["facing"],
                "project_side": pose.side(),
            },
            indent=1,
        )
    )
    print(f"frames {f0}..{f1} ({len(frames)}), project side={pose.side()}, events={ev}")


if __name__ == "__main__":
    main()
