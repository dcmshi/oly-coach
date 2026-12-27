# oly-coach

Track the lifter and the barbell in a single phone video and get automatic technique feedback for
**back squat, front squat, snatch, clean, jerk, push press and clean & jerk**: bar path, bar speed, rep and phase
detection, rule-based coaching notes with their sources, an annotated video, and a 3D point-cloud
scene you can orbit and scrub.

Status: early. The analysis layer is tested against synthetic lifts with known answers. The trackers
have only been tried on a small amount of real footage; see [Known limits](#known-limits).

## Quick start

```
uv sync
uv run oly-coach analyze path/to/lift.mp4                 # report, plot, overlay video
uv run oly-coach analyze path/to/lift.mp4 --cloud --show  # also the viewer: clip, 3D scene and coaching side by side
uv run oly-coach batch path/to/folder                     # every video under a folder, plus an index
```

`batch` reads the lift type, set and load from file names such as `snatch set 3 @ 60kg.mp4` and writes
`index.md` with one row per clip. [Getting started](docs/getting-started.md) walks through a first
session; every flag is in [docs/usage.md](docs/usage.md).

Outputs go to `runs/<video name>/`:

| file | what |
|---|---|
| `report.md` | findings per rep, each with its threshold and source, plus all metrics |
| `analysis.json` | the same, machine-readable (events, metrics, findings) |
| `bar_path.png` | bar path per rep and vertical bar speed over time |
| `keyframes.jpg` | the frame at each rep's events plus the bar height trace, for checking the reps by eye |
| `overlay.mp4` | skeleton, plate, and bar path coloured by speed |
| `scene.rrd` | the viewer recording: clip, point cloud, 3D skeleton, body model and coaching side by side; open with `uv run oly-coach view runs/<video name>` |

Useful flags: `--lift snatch` (skip auto-detection), `--height-cm 175` (lifter height, improves body
measurements when the camera is not side-on), `--device cpu`, `--retrack`, `--classical` (ignore a
trained plate detector). The full list is in [docs/usage.md](docs/usage.md).

**Filming:** tripod, directly side-on, about hip height, whole lift and both feet in frame, full-size
(450 mm) plates. The plate is the ruler, so it has to be visible. Leave headroom: in a snatch or a jerk
the bar and plates must still be in the picture overhead. The reasons, and what is lost at other
angles, are in [docs/filming.md](docs/filming.md).

## Documentation

| page | what it covers |
|---|---|
| [Getting started](docs/getting-started.md) | From a fresh clone to a checked session, in order: install, film, analyse, check the result, batch, optional passes |
| [Usage](docs/usage.md) | Install, `analyze` and `batch` with every flag, outputs, file-name metadata, opening the 3D scene |
| [Web UI](docs/web-ui.md) | `oly-coach serve`: analyse clips and go through sessions in the browser, with video, 3D figure, charts and coaching in step |
| [Filming](docs/filming.md) | How to film a lift, and what degrades at oblique angles |
| [How it works](docs/how-it-works.md) | The pipeline stage by stage |
| [Metrics and findings](docs/metrics.md) | Every metric and finding, with thresholds and sources |
| [Training the plate detector](docs/training-plate-detector.md) | Training the learned plate detector on your own footage |
| [Training the lift classifier](docs/training-lift-classifier.md) | Experimental pose-based lift-type classifier, used for clips whose file name does not say what the lift is |
| [Development](docs/development.md) | Repo layout, tests, lint and type checks, adding a lift or a rule |

## How it works

| stage | method |
|---|---|
| Body | RTMPose (Halpe-26, body + feet) via `rtmlib`, ONNX Runtime |
| Barbell | plate candidates per frame, from a learned plate detector when a model file is found, otherwise from ellipse fitting on image edges near the hands; linked across frames with Viterbi, one track per plate; fused with the hands, which carry the track where no plate is seen |
| Scale | the plate's semi-major axis is 225 mm at any camera angle; with `--height-cm`, the lifter's height at the distance they lift at |
| View angle | from the plate's shape and, when both plates are tracked, from how far apart they appear |
| Segmentation | reps and events (lift-off, peak speed, peak height, catch, recovery; jerk dip and drive; squat bottom) from bar height and speed, checked against the pose (knee bend for squats, hand position for pulls and jerks) |
| Lift type | `--lift`, else the file name, else an experimental learned classifier on the pose (only if you have trained one), else rules: where the bar starts, whether it ends overhead, whether it pauses at the shoulders, elbow position for front vs back squat, knees after the drive for push press vs jerk |
| Feedback | rules on computed kinematics, compared with published elite values where they exist |
| 3D | Depth Anything 3 (Apache-2.0 ONNX) per frame; one focal length for everything, background-aligned scale, absolute scale from the lifter; viewed in Rerun |

**Plate detector.** No trained model is shipped or published, so out of the box the bar tracker uses
classical ellipse fitting, which needs no model. If you train a plate detector on your own footage
(`training/`, see [docs/training-plate-detector.md](docs/training-plate-detector.md)), it is written to
`models/plates.onnx` and is then used automatically in place of the per-frame ellipse fitting; linking
and everything downstream stay the same. `analyze --classical` ignores a model that is present.

**Lift classifier (experimental).** A pose-based lift-type classifier (`src/oly_coach/liftclass.py`)
can be trained with the scripts in `training/`. No trained model is shipped or published, and no
accuracy has been reported for it. When a model file is present, `analyze` and `batch` consult it only
for clips whose file name does not say what the lift is, and only trust it above a probability of 0.6;
otherwise the rules decide. `--no-classifier` turns it off. See
[docs/training-lift-classifier.md](docs/training-lift-classifier.md).

Everything runs on ONNX Runtime, using DirectML on Windows, so it works on AMD, Intel and NVIDIA
GPUs alike. All model weights used are Apache-2.0.

## What the feedback is based on

Bar metrics are compared with published values; body checks are coaching conventions with wide
margins, because markerless joint angles differ from marker-based ones by roughly 10-15° in the
snatch (Thiele et al. 2024).

- Snatch bar path, peak speed, drop to catch: Cunanan et al. 2020; Nagao et al. 2019
- Jerk dip depth, braking time, drive speed: Grabe & Widule 1988 (old Soviet norms, treated as soft)
- Squat sticking region: van den Tillaar et al. 2024; depth: below parallel, hip crease under the top of the knee
- Early arm bend, hips rising early, jumping forward, bar drift in the squat: coaching convention
- Clean: no verified norms were found. The published bar-path and speed values are snatch values, so
  for a clean the same measurements are reported as observations, not judged
- Push press: no verified norms were found either. Its dip and drive are measured like a jerk's and shown
  beside the jerk values, not judged

Bar path type (Cunanan types 1-3) is reported and never penalised: elite lifters use all of them.

## Known limits

- **Bar tracking is the weak link.** The classical tracker needs no trained model, which also means it
  is fragile. On a clean studio clip at about 40° off side-on it found the near plate in 87% of frames,
  but the path still jittered by a few centimetres, which shows up as noise in the speed curve. On a
  low-resolution, floor-level, 50° gym clip it failed (55% of frames, jumping between the two plates).
  Those figures are for the classical tracker; there are no published figures for the learned detector,
  which is only as good as the footage and auto-labels it was trained on.
- When a plate is found in fewer than 30% of the frames inside the lifts, the report is marked
  UNRELIABLE and judgements are withheld. Between 30% and 70% it carries a note.
- If the bar reaches the top edge of the frame, the plates leave the picture and the top of the lift is
  not measured reliably. The report says so.
- **Not yet tested on a true side-on clip**, which is the case the horizontal bar-path checks are
  designed for.
- From about 32° to 50° off side-on, forward and backward bar travel is worked out from both plates and
  reported with a margin of a few centimetres; beyond that, or with one plate, it is left out. How well it
  does on real clips has only been checked for consistency on one lifter's footage, not against a measured
  bar path. Joint angles are approximate there, and the checks built on them still run.
- Static camera only. One lifter. Feedback thresholds have not been validated against coach ratings.
- The 3D scene is monocular depth, not a reconstruction: good for seeing the lift in space, not for
  measuring from.

## Roadmap

1. A stronger plate detector (RF-DETR, Apache-2.0, exported to ONNX), with labels bootstrapped from
   SAM 3 text prompts. A first, simpler version exists today: a small CenterNet-style detector you
   train yourself on auto-labelled frames (see
   [docs/training-plate-detector.md](docs/training-plate-detector.md)). It replaces `propose()` in
   `trackers/barbell.py` whenever its model file is present; nothing else changes.
2. Evaluate the pose-based lift classifier on more footage (see
   [docs/training-lift-classifier.md](docs/training-lift-classifier.md)).
3. Validate bar speed and path against a reference (linear transducer or a marker-based clip).
4. Camera-motion compensation for handheld clips.
5. Optional LLM pass that phrases the computed findings as coaching cues. Published results say
   LLMs coach well from computed metrics and poorly from raw video, so it would only see the JSON.
6. Check the optional 3D body pass (`--body3d`) and plate gap filling (`--fill-gaps`) on more
   footage, and on lifts with a bar against a reference. No open dataset with loaded barbell lifts,
   video and optical motion capture was found. To do: ask the authors of SU-EMD (barbell squat and
   deadlift with Vicon and multi-view video; available on request) for access.

## Development

```
uv run pytest
uv run ruff check
uv run ty check
```

See [docs/development.md](docs/development.md). `testbed/` scores the whole pipeline on your own
labelled clips (lift type and rep count); see [testbed/README.md](testbed/README.md).
