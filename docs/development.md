# Development

## Setup

```
uv sync
```

This installs the package in editable mode with the `dev` dependency group (pytest, ruff, ty, and
scikit-learn, which only `training/train_lift_classifier.py` uses). The Python version comes from
`.python-version`.

## Repo layout

```
src/oly_coach/
  cli.py               command line: analyze, batch, view, serve, review; track caching; choosing the lift type
  worker.py            runs an optional pass that lives in its own Python environment, as a separate program
  meta.py              lift, set and load from file names
  video.py             frame reader, video probe, H.264 writer
  types.py             BarTrack, PoseTrack, Finding, RepAnalysis, LiftAnalysis, keypoint names, LIFTS
  signal.py            gap filling, despiking, Butterworth low-pass, angles
  kinematics.py        metric scale from the plate, bar kinematics, joint angles
  scale.py             the scale from the lifter's height, at the distance they lift at
  segment.py           reps, events, lift classification
  barpath.py           forward and backward bar travel from a camera off to one side, and how well it is known
  camera.py            the camera's tilt from the uprights in the room; the focal length
  liftclass.py         experimental pose-based lift classifier (features, model loading)
  analysis.py          per-rep metrics and findings
  report.py            report.md and analysis.json
  depth.py             Depth Anything 3 on ONNX Runtime
  body3d.py            optional 3D body pass (--body3d); the model runs in tools/body3d
  gapfill.py           optional pass that follows plates the detector lost (--fill-gaps); runs in tools/gapfill
  review.py            optional check of a finished run by a vision model through OpenRouter
  trackers/
    pose.py            RTMPose via rtmlib, lifter selection
    barbell.py         plate candidates, Viterbi linking, fusion with the hands
    plates.py          learned plate detector (ONNX); used when a model file is found
    shaft.py           the bar's shaft as a line, from the same detector when it has that output
  viz/
    plots.py           bar_path.png
    keyframes.py       keyframes.jpg, the contact sheet used to check reps by eye
    overlay.py         overlay.mp4
    scene3d.py         scene.rrd for Rerun
  web/                 `oly-coach serve`: a local web page over a folder of runs (standard library only)
    server.py          the HTTP server; reachable from this machine only
    library.py         the runs under a folder and where their videos are (source.json)
    details.py         what a person has said about a clip: load, date, tags, notes (meta.json)
    jobs.py, intake.py analyses started from the page, one clip at a time; clips dropped onto it
    tree.py            a program and all it starts, so that cancelling an analysis leaves nothing running
    tracks.py, cloud.py, media.py    per-frame data, point cloud and video for the clip page
    static/            the page itself: HTML, CSS and JavaScript, no build step
tests/                 pytest suite; synth.py builds synthetic lifts with known answers
testbed/               scores the pipeline on your own labelled clips; not part of pytest or CI
tools/                 body3d and gapfill: separate environments for the optional passes' models
training/
  sample_frames.py, autolabel.py, train_plates.py    plate detector (separate PyTorch environment)
  extract_pose.py, train_lift_classifier.py          lift classifier (main environment)
docs/                  this documentation
```

Git-ignored working folders: `runs/` (outputs), `samples/`, `data/` and `models/` (training data and
trained models), `training/.venv/`, `testbed/manifest.json` and `testbed/out/`. Footage, frames, labels
and trained models are never committed.

## Data flow

The modules pass a small set of dataclasses defined in `types.py`:

| type | produced by | holds |
|---|---|---|
| `PoseTrack` | `trackers/pose.track_lifter` | Keypoints and confidences per frame |
| `BarTrack` | `trackers/barbell.track_bar` | Bar position, plate radius, confidence and view aspect per frame |
| `BarKinematics` | `kinematics.bar_kinematics` | Bar position, velocity and acceleration in metres |
| `JointAngles` | `kinematics.joint_angles` | Joint angles and segment leans per frame |
| `segment.Rep` | `segment.*_reps` | Start, end and named event frames of one rep |
| `RepAnalysis`, `LiftAnalysis` | `analysis.analyse` | Metrics, findings and notes |
| `analysis.Result` | `analysis.analyse` | The `LiftAnalysis` plus the kinematics, angles, lifter height and whether that height was given |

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

### Test bed

`testbed/run.py` runs the whole pipeline over a list of real clips and scores lift type and rep count
against what you wrote down for each. It needs your own footage and the pose model, so it is not part
of `pytest` and does not run in CI.

```
uv run python testbed/make_manifest.py path/to/clips    # writes testbed/manifest.json to fill in
uv run python testbed/run.py                            # writes testbed/out/scorecard.md and .json
```

`run.py` takes `--manifest`, `--out`, `--limit`, `--match`, `--retrack`, `--no-pose`, `--classical`,
`--video`, `--device`, `--pose-model` and `--height-cm`. `make_manifest.py` takes `--out`, `--match` and
`--relative`. [testbed/README.md](../testbed/README.md) explains the manifest and the scorecard.

## Lint and type checks

```
uv run ruff check
uv run ty check
```

- `ruff check` lints with the rule sets selected in `[tool.ruff.lint]` in `pyproject.toml`. The line
  length is set to 120, but `E501` is ignored, so it is guidance and not a gate. `data/`, `models/`,
  `runs/` and `samples/` are excluded.
- `ruff format` is not used. The code is laid out by hand (aligned tables, packed argument lists), so
  do not run the formatter over it.
- `ty check` type-checks `src/` and `training/`. Missing imports are ignored under `training/`, because
  PyTorch and the other training dependencies live in `training/.venv`.

## Continuous integration

`.github/workflows/ci.yml` runs on pushes to `main` and on pull requests, on `windows-latest` and
`ubuntu-latest`:

```
uv sync --locked
uv run ruff check
uv run ty check
uv run pytest -q
```

`--locked` fails if `uv.lock` is out of date, so commit the lock file when you change dependencies. On
Linux the job first installs `libgl1` and `libglib2.0-0`, which OpenCV needs at import time. The tests
use synthetic data only: no GPU, no model downloads, no network. Run the same commands locally before
pushing.

## Adding a feedback rule

Rules live in `analysis.py`, in the function for the lift:

| lift | function |
|---|---|
| Snatch, clean, pull of a clean & jerk: bar | `_pull` |
| Snatch, clean, pull of a clean & jerk: body | `_pull_body` |
| Jerk | `_jerk` |
| Push press | `_push_press` |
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
     `CONVENTION`, `PARALLEL`), or a new constant. Use `CONVENTION` when there is no published threshold. Do
     not cite a paper for a number it does not contain.
3. If the rule depends on horizontal bar or foot travel, measure from `k.fwd`, not `k.x`, and add its code
   to the `HORIZONTAL` set. Those findings are removed when the camera is not side-on, unless the code is also in
   `OBLIQUE`, with its threshold and the largest margin it is still worth making at, and in `UNSURE`, with the
   words for a value too close to call.
4. If the rule converts keypoint distances to metres, multiply by the `body_scale` argument, not by the
   plate scale. `body_scale` honours `--height-cm`.
5. Pose may be missing (`--no-pose`), and keypoints may be NaN. Body rules go inside the
   `if ang is not None and pose is not None` branches and should check `np.isfinite` before judging.
   Leave a metric out of `m` when it is not finite.
6. Published norms in the code are snatch values. In `_pull`, a clean gets the same measurements as
   `info` findings, not judged against them. Do the same for any new bar rule that has no clean norm.
   A push press is treated the same way beside the jerk's norms.
7. Add a test with a synthetic case that triggers the rule and one that does not.
8. Add the metric and the finding to [metrics.md](metrics.md).

## Adding a lift

A new lift touches these places:

| file | what to change |
|---|---|
| `types.py` | Add the name to `LIFTS`. This is the list of `--lift` choices |
| `meta.py` | Add or change a row in `_EXERCISES` so file names map to the new lift. Order matters: the first matching pattern wins. Rows with `None` are exercises that are recognised but have no analysis |
| `segment.py` | Write a function that returns `Rep` objects with named event frames, or reuse `squat_reps`, `pull_reps` or `jerk_reps` if the bar motion has the same shape |
| `segment.py` | Extend `classify_lift` if the lift should be auto-detected. Otherwise it is only reachable through `--lift` or the file name |
| `training/train_lift_classifier.py` | Add a row to `CLASSES` if the experimental lift classifier should learn the new lift. `cli.py` only accepts classifier answers that are in `LIFTS` |
| `analysis.py` | Add a branch to the lift dispatch in `analyse`, and a function that returns `(metrics, findings)` for one rep. Wrap it with `_finish` to build the `RepAnalysis` |
| `viz/overlay.py` | Add any new event names to `PHASES` so the overlay can label the phase |
| `viz/plots.py` | Add any new event names to `EVENT_LABELS` so they are labelled on the speed plot |
| `cli.py` | The batch index takes its speed column from `peak_velocity_mps`, `peak_concentric_velocity_mps` or `jerk_peak_velocity_mps`. Reuse one of those keys or extend the lookup |
| `tests/synth.py`, `tests/` | Add a synthetic trajectory and tests for segmentation, classification and metrics |
| `docs/` | Update [metrics.md](metrics.md), the file-name table in [usage.md](usage.md), and the classification table in [how-it-works.md](how-it-works.md) |

Note that in `analyse`, any lift that is not a squat, a `jerk` or a `push_press` falls through to the floor-pull branch
(`segment.pull_reps` and `_pull`). A new lift needs its own branch above that, unless it really is a pull
from the floor.

## Replacing a tracker

The trackers are isolated behind the two track types. A different pose model only has to return a
`PoseTrack` in the Halpe-26 keypoint order of `types.KEYPOINTS`. A different plate detector only has to
return per-frame candidate rows of `(x, y, semi-major axis, confidence, aspect, static)` in full-resolution
pixels, as `propose` and `propose_learned` in `trackers/barbell.py` do.
