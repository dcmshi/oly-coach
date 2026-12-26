"""Shared paths and clip table for the SAM 2 plate-tracking spike."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
CKPT = Path(__file__).resolve().parent / "checkpoints"
sys.path.insert(0, str(ROOT / "src"))

# key -> run folder (relative to the repo root). Chosen by pick_clips.py: lowest fraction
# of plate-detected frames inside reps, plus a jerk.
CLIPS = {
    "snatch2": "runs/volume_cycle/volume block 1/week 3 day 4/snatch set 2",
    "snatch3_135": "runs/volume_cycle/volume block 1/week 3 day 4/snatch set 3 @ 135",
    "tempo_cj1": "runs/volume_cycle/volume block 1/week 3 day 4/tempo clean + jerk set 1",
    "jerk_011804": "runs/w1d2/PXL_20251017_011804884.TS",
}
SCALE = 0.5  # frames handed to SAM 2 are downscaled by this (1080x1920 -> 540x960)


def source_video(run_dir: Path) -> Path:
    index = json.loads((ROOT / "data/pose/index.json").read_text())
    name = run_dir.name
    for v in index.values():
        p = Path(v["path"])
        if p.stem == name or p.name == name:
            return p
    raise FileNotFoundError(f"no source video for {name} in data/pose/index.json")
