# Development

## Setup

```
uv sync
```

This installs the package in editable mode with the `dev` dependency group (pytest, ruff, ty).

## Repo layout

```
src/oly_coach/
  cli.py               command line: analyze, batch; track caching
  meta.py              lift, set and load from file names
  video.py             frame reader, video probe, H.264 writer
  types.py             BarTrack, PoseTrack, Finding, RepAnalysis, LiftAnalysis, keypoint names, LIFTS
  signal.py            gap filling, despiking, Savitzky-Golay smoothing, angles
  kinematics.py        metric scale from the plate, bar kinematics, joint angles
  segment.py           reps, events, lift classification
  analysis.py          per-rep metrics and findings
  report.py            report.md and analysis.json
  depth.py             Depth Anything 3 on ONNX Runtime
  trackers/
    pose.py            RTMPose via rtmlib, lifter selection
    barbell.py         plate candidates, Viterbi linking, fusion with the hands
    plates.py          optional learned plate detector (ONNX)
  viz/
    plots.py           bar_path.png
    overlay.py         overlay.mp4
    scene3d.py         scene.rrd for Rerun
tests/                 pytest suite; synth.py builds synthetic lifts with known answers
training/              scripts to train the plate detector (separate environment)
docs/                  this documentation
```

Git-ignored working folders: `runs/` (outputs), `samples/`, `data/` and `models/` (training data and
trained models), `training/.venv/`.

## Data flow

The modules pass a small set of dataclasses defined in `types.py`:

| type | produced by | holds |
|---|---|---|
| `PoseTrack` | `trackers/pose.track_lifter` | Keypoints and confidences per frame |
| `BarTrack` | `trackers/barbell.track_bar` | Bar position, plate radius, confidence, plate aspect per frame |
| `BarKinematics` | `kinematics.bar_kinematics` | Bar position, velocity and acceleration in metres |
| `JointAngles` | `kinematics.joint_angles` | Joint angles and segment leans per frame |
| `segment.Rep` | `segment.*_reps` | Start, end and named event frames of one rep |
| `RepAnalysis`, `LiftAnalysis` | `analysis.analyse` | Metrics, findings and notes |
| `analysis.Result` | `analysis.analyse` | The `LiftAnalysis` plus the kinematics, angles and lifter height |

Everything after tracking takes only a `BarTrack` and an optional `PoseTrack`. That is why the analysis
can be tested without video or models.

## Tests

```
uv run pytest
```

The tests do not need a GPU, model downloads or real videos. `tests/synth.py` builds synthetic inputs
with known answers: bar trajectories (snatch, clean, clean & jerk, jerks, squats), matching poses, and
frames of a moving plate. The tests check that the analysis recovers the known values and that the
classical tracker follows the plate.

When you change a threshold or a metric, add or update a synthetic case that pins the behaviour.

## Lint, format and type checks

```
uv run ruff check
uv run ruff format --check
uv run ty check
```

- `ruff check` lints. The line length is 120 (`[tool.ruff]` in `pyproject.toml`).
- `ruff format --check` reports files that the formatter would change. Use it if the project's CI
  enforces formatting; `uv run ruff format` applies the changes.
- `ty check` type-checks the code.

Continuous integration runs the same commands. Check the workflow files under `.github/workflows/` for
the exact invocations and paths, and run them locally before pushing.

## Adding a feedback rule

Rules live in `analysis.py`, in the function for the lift:

| lift | function |
|---|---|
| Snatch, clean, pull of a clean & jerk: bar | `_pull` |
| Snatch, clean, pull of a clean & jerk: body | `_pull_body` |
| Jerk | `_jerk` |
| Squats | `_squat` |

Steps:

1. Compute the number and store it in the metrics dict `m` under a new key. Put the unit in the key
   (`_m`, `_s`, `_mps`, `_deg`, `_pct`).
2. Append a `Finding(code, severity, message, value, unit, threshold, source)`:
   - `code`: a short stable identifier. It appears in `analysis.json` and in the batch index.
   - `severity`: `good`, `info`, `warn` or `fault`.
   - `message`: what was measured and what to do about it, with the number in it.
   - `threshold`: the reference range and the cut-off used, as text.
   - `source`: one of the constants at the top of the file (`CUNANAN`, `NAGAO`, `GRABE`, `TILLAAR`,
     `CONVENTION`, `IPF`), or a new constant. Use `CONVENTION` when there is no published threshold. Do
     not cite a paper for a number it does not contain.
3. If the rule depends on horizontal bar or foot travel, add its code to the `HORIZONTAL` set. Those
   findings are removed when the camera is not side-on.
4. If the rule converts keypoint distances to metres, multiply by `_BODY_SCALE`, not by the plate scale.
   `_BODY_SCALE` honours `--height-cm`.
5. Pose may be missing (`--no-pose`), and keypoints may be NaN. Body rules go inside the
   `if ang is not None and pose is not None` branches and should check `np.isfinite` before judging.
6. Add a test with a synthetic case that triggers the rule and one that does not.
7. Add the metric and the finding to [metrics.md](metrics.md).

## Adding a lift

A new lift touches these places:

| file | what to change |
|---|---|
| `types.py` | Add the name to `LIFTS`. This is the list of `--lift` choices |
| `meta.py` | Add or change a row in `_EXERCISES` so file names map to the new lift. Order matters: the first matching pattern wins. Rows with `None` are exercises that are recognised but have no analysis |
| `segment.py` | Write a function that returns `Rep` objects with named event frames, or reuse `squat_reps`, `pull_reps` or `jerk_reps` if the bar motion has the same shape |
| `segment.py` | Extend `classify_lift` if the lift should be auto-detected. Otherwise it is only reachable through `--lift` or the file name |
| `analysis.py` | Add a branch to the lift dispatch in `analyse`, and a function that returns `(metrics, findings)` for one rep. Wrap it with `_finish` to build the `RepAnalysis` |
| `viz/overlay.py` | Add any new event names to `PHASES` so the overlay can label the phase |
| `viz/plots.py` | Add any new event names to `EVENT_LABELS` so they are labelled on the speed plot |
| `cli.py` | The batch index takes its speed column from `peak_velocity_mps`, `peak_concentric_velocity_mps` or `jerk_peak_velocity_mps`. Reuse one of those keys or extend the lookup |
| `tests/synth.py`, `tests/` | Add a synthetic trajectory and tests for segmentation, classification and metrics |
| `docs/` | Update [metrics.md](metrics.md), the file-name table in [usage.md](usage.md), and the classification table in [how-it-works.md](how-it-works.md) |

Note that in `analyse`, any lift that is not a squat or a `jerk` falls through to the floor-pull branch
(`segment.pull_reps` and `_pull`). A new lift needs its own branch above that, unless it really is a pull
from the floor.

## Replacing a tracker

The trackers are isolated behind the two track types. A different pose model only has to return a
`PoseTrack` in the Halpe-26 keypoint order of `types.KEYPOINTS`. A different plate detector only has to
return per-frame candidate rows of `(x, y, semi-major axis, confidence, aspect, static)` in full-resolution
pixels, as `propose` and `propose_learned` in `trackers/barbell.py` do.
