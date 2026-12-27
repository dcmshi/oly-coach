# Training the lift classifier (experimental)

`src/oly_coach/liftclass.py` contains a lift-type classifier that works from the lifter's pose alone. Two
scripts in `training/` train it on your own footage.

**Status: experimental.** No trained model is shipped with the repo or published, and no accuracy
figures are reported here: the training script prints an estimate for your own clips, and that is the
only number there is.

Without a model file, nothing changes: the lift type comes from `--lift`, the file name, or the rules
in `segment.classify_lift`. With a model file, `oly-coach analyze` and `oly-coach batch` consult the
classifier only for clips whose file name is not recognised, and fall back to the rules when it is
unsure. See [When the model is used](#when-the-model-is-used).

| step | script | output |
|---|---|---|
| 1. Extract poses | `training/extract_pose.py` | `data/pose/<hash>.npz` per clip, `data/pose/index.json` |
| 2. Train and evaluate | `training/train_lift_classifier.py` | `models/lift_classifier.npz` |

Run both from the repo root. The default paths are relative to it.

## Privacy

`data/` and `models/` are git-ignored. The cached poses, the index and the trained model stay on your
machine. `data/pose/index.json` records the path of every clip as you passed it, so do not copy it
anywhere public.

## Environment

Both scripts run in the main project environment, not in `training/.venv`. They import `oly_coach`, and
the training script uses scikit-learn, which is in the `dev` dependency group that `uv sync` installs.
PyTorch is not needed.

## Labels come from file names

There is no labelling step. Each clip's label is read from its file name by `meta.parse_name`, the same
parser `analyze` and `batch` use (see [File names](usage.md#file-names)). A clip only gets a label if
its name is recognised there.

The training script then maps the exercise text to a class with its own table (`CLASSES` in
`train_lift_classifier.py`). A clean and jerk is checked first, on the whole name. Otherwise a complex
written with `+` is labelled by its last part (`snatch pull + hang snatch` is a snatch, `pull to hip +
clean ext` is a pull), and the first match wins:

| the exercise contains | class |
|---|---|
| `overhead squat` or `snatch balance` | none: left out of training |
| `press in split` or `snatch push press` | `press` |
| `push press` | `jerk` |
| the word `ext`, `extension` or `pull` | `pull` |
| `snatch` | `snatch` |
| `jerk` | `jerk` |
| `clean` | `clean` |
| `front squat` | `front_squat` |
| `squat` | `back_squat` |

This table is not the same as the one `analyze` uses:

- `press` and `pull` are classes here, but there is no analysis for them (see
  [When the model is used](#when-the-model-is-used) for what happens when the classifier answers with
  one).
- A push press is a `jerk` here, though `analyze` has a separate analysis for it. The two share the dip and
  drive, and the features say little about what follows it. When the classifier answers `jerk`, the knees
  after the drive decide which of the two it is (`segment.pressed_out`), so no retraining is needed.
- Overhead squats and snatch balances are left out of training and listed with the unlabelled clips.

Check the class counts the script prints, and rename or move clips whose label would be wrong before
you trust the result.

## 1. Extract poses

```
uv run python training/extract_pose.py path/to/clips --step 5
```

| flag | default | meaning |
|---|---|---|
| `folder` (positional) | | Folder of videos. Subfolders are included. `.mp4`, `.mov`, `.webm`, `.mkv` |
| `--out` | `data/pose` | Where the cached poses and the index go |
| `--step` | `5` | Run pose on every Nth frame |

For each clip it runs RTMPose (the `balanced` model, on the first available GPU provider or the CPU) on
every Nth frame, picks the lifter as the main pipeline does, and writes:

- `data/pose/<hash>.npz` with `xy` (keypoints), `conf` (confidences), `fps` (of the video), `step` and
  `size` (frame width and height). The hash is the first eight hex digits of the SHA-1 of the clip's
  path as given on the command line.
- `data/pose/index.json`, which maps each hash to the clip's `path`, the `exercise` text and `lift`
  parsed from the file name, and whether the name was `recognised`.

This is the slow step. It can be interrupted and re-run: a clip whose `.npz` already exists is not
processed again, and the index is saved after every clip. Two consequences:

- Changing `--step` does not redo clips that are already cached. Delete their `.npz` files (or use a
  new `--out`) to extract them again.
- The hash depends on how the path is written. Pass the folder the same way each time, or the same
  clip is cached twice under two hashes and counted twice in training.

## 2. Train and evaluate

```
uv run python training/train_lift_classifier.py
```

| flag | default | meaning |
|---|---|---|
| `--pose` | `data/pose` | Folder written by `extract_pose.py` |
| `--out` | `models/lift_classifier.npz` | The trained model |

What it does:

1. Computes a feature vector per clip with `liftclass.features`. Clips where the lifter was not seen
   well enough are skipped and listed (`skipped (lifter not seen well enough): ...`).
2. Leaves clips without a label (unrecognised name, or no matching class) out of training.
3. Prints the number of labelled clips, sessions and features, and the number of clips per class.
4. Estimates accuracy by leave-one-session-out cross-validation, where a session is the folder a clip
   is in. A clip is never judged by a model that saw other clips from the same folder. This needs
   labelled clips in at least two folders. A class filmed in one session only cannot be measured this
   way (holding its session out leaves nothing to learn it from), so it is listed separately and left
   out of that figure.
5. Also prints leave-one-clip-out accuracy for every class. This is flattering: other sets from the
   same session, with the same camera position and clothing, are in training.
6. Does both for two models, a logistic regression on standardised features and an extra-trees
   classifier (400 trees), and prints the accuracy per class with the number of clips, and every clip
   misclassified with its session held out as `wrong: <file>: <label> -> <prediction>`.
7. Fits the logistic regression on all labelled clips and writes it to `--out`. The extra-trees model
   is only there for comparison and is not saved.
8. Lists the unlabelled clips with the saved model's top two predictions and their probabilities.

Read the printed accuracy with care. It is measured on your clips, against labels taken from file
names, and with few clips per class it is a rough estimate. A class with a handful of examples has no
meaningful accuracy.

### The model file

`models/lift_classifier.npz` holds plain arrays: `classes`, `mean` and `scale` (feature
standardisation), `coef` and `intercept` (the logistic regression), and `features` (the feature names).
Using it needs only numpy.

## Features

`liftclass.features(pose, fps)` describes how the body moved over the whole clip. `fps` is the rate of
the pose samples: the video frame rate divided by the step. Everything is normalised by the lifter's
standing height in pixels, so camera distance and resolution do not matter.

Only frames with the lifter standing at their usual spot count (ankles within 8% of standing height of
their median position, wrists visible). If there are fewer than two seconds of such frames (and never
fewer than ten frames), there is no feature vector and the clip is skipped.

Hand height above the ankles, as a fraction of standing height, is split into zones: floor (below 0.30),
between (0.30 to 0.62), rack (0.62 to 1.02) and overhead (1.02 and above). The features, named in
`FEATURE_NAMES`, are:

| group | features |
|---|---|
| Percentiles (5, 25, 50, 75, 95) | hand height, hip height, knee angle |
| Time in each zone | fraction of frames at the floor, between, at the rack, overhead |
| Ranges | hand height range, hip height range |
| Journeys between zones | floor to overhead, floor to rack, rack to overhead, dips at the rack, rises from the floor |
| Motion | 95th percentile of hand speed, correlation of hand height with hip height |
| Hip depth | lowest hip height while the hands are at the rack, and while overhead |
| Grip | grip width at the floor, at the rack, overhead |
| Arms at the rack | elbow height and wrist height relative to the shoulders |
| Timing | longest time held overhead, typical time at the rack before going overhead |

## When the model is used

`find_model` looks in this order and returns the first file that exists:

1. The path in the `OLY_COACH_LIFT_MODEL` environment variable
2. `models/lift_classifier.npz`, relative to the directory you run `oly-coach` from
3. `~/.cache/oly-coach/lift_classifier.npz`

The training script writes to the second location by default, so running `oly-coach` from the repo root
picks the model up.

`analyze` (and `batch`, which calls it per clip) asks the classifier only when all of these hold:

- `--lift` was not passed;
- the file name is not recognised at all. If the name is recognised, the classifier is not asked, even
  when the name is an exercise with no analysis;
- pose was tracked (not `--no-pose`);
- `--no-classifier` was not passed.

What happens with its answer:

| answer | `analyze` | `batch` |
|---|---|---|
| Probability below 0.6 | The rules decide. The console line says `classifier unsure: ...` | The same |
| One of `snatch`, `clean`, `clean_and_jerk`, `jerk`, `front_squat`, `back_squat` | That analysis is run, or the push press analysis for a `jerk` whose knees stay straight after the drive. The report gets the note `Lift type from the pose classifier: <lift> (<probability>).` | The same. The index shows `<lift> (classifier, <probability>)` |
| `press` or `pull` | The rules decide. The report gets the note `The pose classifier reads this as a ...` | The clip is skipped: `skipped: no analysis for this exercise yet` |
| No answer (pose too sparse) | The rules decide | The same |

A model file that cannot be read, or that was trained with a different feature list, is ignored with
the message `lift classifier ignored (...)`.

To compare with the rules on the same clip, run `analyze` again with `--no-classifier` and a different
`--out`. The cached tracks do not depend on the classifier.

## Calling the model from Python

The classifier can also be run directly on the pose track that `analyze` caches in `tracks.npz`:

```python
import numpy as np
from oly_coach.liftclass import LiftClassifier, find_model
from oly_coach.types import PoseTrack

z = np.load("runs/<video name>/tracks.npz")
pose = PoseTrack(z["pose_xy"], z["pose_conf"])
print(LiftClassifier(find_model()).predict(pose, fps=30.0))  # the video's frame rate
```

`predict` returns `(class name, probability)`, or `None` when the pose is too sparse. `find_model`
returns `None` when there is no model file. `tracks.npz` has no pose arrays if the clip was analysed
with `--no-pose`.

`LiftClassifier` raises `ValueError` for a model whose stored feature names differ from the current
`FEATURE_NAMES`. Retrain after changing the features.
