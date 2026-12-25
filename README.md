# oly-coach

Track the lifter and the barbell in a single phone video and get automatic technique feedback for
**back squat, front squat, snatch, clean, jerk and clean & jerk**: bar path, bar speed, rep and phase
detection, rule-based coaching notes with their sources, an annotated video, and a 3D point-cloud
scene you can orbit and scrub.

Status: early. The analysis layer is tested against synthetic lifts with known answers. The trackers
have been run on two real clips so far; see [Known limits](#known-limits).

## Quick start

```
uv sync
uv run oly-coach analyze path/to/lift.mp4                 # report, plot, overlay video
uv run oly-coach analyze path/to/lift.mp4 --cloud --show  # also the 3D scene, opened in Rerun
uv run oly-coach batch path/to/folder                     # every video under a folder, plus an index
```

`batch` reads the lift type, set and load from file names such as `snatch set 3 @ 60kg.mp4` and writes
`index.md` with one row per clip. See [docs/usage.md](docs/usage.md).

Outputs go to `runs/<video name>/`:

| file | what |
|---|---|
| `report.md` | findings per rep, each with its threshold and source, plus all metrics |
| `analysis.json` | the same, machine-readable (events, metrics, findings) |
| `bar_path.png` | bar path per rep and vertical bar speed over time |
| `overlay.mp4` | skeleton, plate, and bar path coloured by speed |
| `scene.rrd` | metric point cloud + 3D skeleton + 3D bar path; open with `uv run rerun scene.rrd` |

Useful flags: `--lift snatch` (skip auto-detection), `--height-cm 175` (lifter height, improves body
measurements when the camera is not side-on), `--device cpu`, `--retrack`. The full list is in
[docs/usage.md](docs/usage.md).

**Filming:** tripod, directly side-on, about hip height, whole lift and both feet in frame, full-size
(450 mm) plates. The plate is the ruler, so it has to be visible. The reasons, and what is lost at
other angles, are in [docs/filming.md](docs/filming.md).

## Documentation

| page | what it covers |
|---|---|
| [Usage](docs/usage.md) | Install, `analyze` and `batch` with every flag, outputs, file-name metadata, opening the 3D scene |
| [Filming](docs/filming.md) | How to film a lift, and what degrades at oblique angles |
| [How it works](docs/how-it-works.md) | The pipeline stage by stage |
| [Metrics and findings](docs/metrics.md) | Every metric and finding, with thresholds and sources |
| [Training the plate detector](docs/training-plate-detector.md) | Training the optional learned plate detector on your own footage |
| [Development](docs/development.md) | Repo layout, tests, lint and type checks, adding a lift or a rule |

## How it works

| stage | method |
|---|---|
| Body | RTMPose (Halpe-26, body + feet) via `rtmlib`, ONNX Runtime |
| Barbell | ellipse fitting on image edges near the hands, scored by edge support, linked across frames with Viterbi; the hands carry the track through blur |
| Scale | the plate's semi-major axis is 225 mm at any camera angle |
| Segmentation | reps and events (lift-off, peak speed, peak height, catch, recovery; jerk dip and drive; squat bottom) from bar height and speed |
| Lift type | rules: where the bar starts, whether it ends overhead, whether it pauses at the shoulders, elbow position for front vs back squat |
| Feedback | rules on computed kinematics, compared with published elite values where they exist |
| 3D | Depth Anything 3 (Apache-2.0 ONNX) per frame; one focal length per clip, background-aligned scale, absolute scale from the plate; viewed in Rerun |

**Optional learned plate detector.** The default bar tracker needs no trained model. If you train a
plate detector on your own footage (`training/`, see
[docs/training-plate-detector.md](docs/training-plate-detector.md)) and put it at `models/plates.onnx`,
it replaces the per-frame ellipse fitting; linking and everything downstream stay the same. No trained
model is shipped. `--classical` ignores a model that is present.

Everything runs on ONNX Runtime, using DirectML on Windows, so it works on AMD, Intel and NVIDIA
GPUs alike. All model weights used are Apache-2.0.

## What the feedback is based on

Bar metrics are compared with published values; body checks are coaching conventions with wide
margins, because markerless joint angles differ from marker-based ones by roughly 10-15° in the
snatch (Thiele et al. 2024).

- Snatch bar path, peak speed, drop to catch: Cunanan et al. 2020; Nagao et al. 2019
- Jerk dip depth, braking time, drive speed: Grabe & Widule 1988 (old Soviet norms, treated as soft)
- Squat sticking region: van den Tillaar et al. 2024; depth: IPF rule
- Early arm bend, hips rising early, jumping forward, bar drift in the squat: coaching convention
- Clean: no verified norms were found, so clean speed is reported, not judged

Bar path type (Cunanan types 1-3) is reported and never penalised: elite lifters use all of them.

## Known limits

- **Bar tracking is the weak link.** It needs no trained model, which also means it is fragile. On a
  clean studio clip at about 40° off side-on it found the near plate in 87% of frames, but the path
  still jitters by a few centimetres, which shows up as noise in the speed curve. On a low-resolution,
  floor-level, 50° gym clip it failed (55% of frames, jumping between the two plates). The report
  marks such runs UNRELIABLE and withholds judgements.
- **Not yet tested on a true side-on clip**, which is the case the horizontal bar-path checks are
  designed for.
- Off side-on, horizontal bar travel and joint angles are approximate, and judgements on them are
  downgraded to notes.
- Static camera only. One lifter. Feedback thresholds have not been validated against coach ratings.
- The 3D scene is monocular depth, not a reconstruction: good for seeing the lift in space, not for
  measuring from.

## Roadmap

1. A trained plate detector (RF-DETR, Apache-2.0, exported to ONNX), with labels bootstrapped from
   SAM 3 text prompts. This replaces `propose()` in `trackers/barbell.py`; nothing else changes.
   A first, simpler version exists today as an opt-in: a small CenterNet-style detector you train
   yourself on auto-labelled frames (see [docs/training-plate-detector.md](docs/training-plate-detector.md)).
2. Validate bar speed and path against a reference (linear transducer or a marker-based clip).
3. Camera-motion compensation for handheld clips.
4. Optional LLM pass that phrases the computed findings as coaching cues. Published results say
   LLMs coach well from computed metrics and poorly from raw video, so it would only see the JSON.
5. Optional 3D body mesh (SAM 3D Body) for views that are not side-on.

## Development

```
uv run pytest
uv run ruff check
uv run ty check
```

See [docs/development.md](docs/development.md).
