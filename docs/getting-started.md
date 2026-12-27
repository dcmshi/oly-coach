# Getting started

A walk through the tool from a fresh clone to a checked session. Every flag and output is listed in
[Usage](usage.md); this page is the order to do things in.

## 1. Install

```
git clone https://github.com/dcmshi/oly-coach
cd oly-coach
uv sync
```

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. Pose models are downloaded the first
time you analyse a clip.

No plate detector model ships with the repo. Without one the bar is found by classical ellipse
fitting, which works on a clean side view. To train a detector on your own footage, see
[Training the plate detector](training-plate-detector.md).

## 2. Film

Tripod, about hip height, whole lift and both feet in frame, full-size (450 mm) plates, headroom for
the bar overhead. Side-on gives the most; an oblique view still gives vertical bar metrics. Details
in [Filming](filming.md).

Name the files after the lift if you can: `snatch set 3 @ 60kg.mp4`, `back squat set 1 @ 100kg.mp4`.
The lift, set and load are read from the name (see [File names](usage.md#file-names)).

## 3. Analyse one clip

```
uv run oly-coach analyze "path/to/snatch set 3 @ 60kg.mp4" --height-cm 175
```

`--height-cm` is your height without shoes. It is optional but worth giving: off side-on it sets the
scale for distances and speeds more accurately than the plate does (see [The scale](usage.md#the-scale)).

The first run tracks the body and the bar, which is the slow part (roughly real time to a few times
slower on a GPU). The tracks are cached in the output folder, so later runs on the same clip take
seconds.

Outputs go to `runs/<video name>/`:

| look at | for |
|---|---|
| `keyframes.jpg` | whether the reps are real and the events are on the right frames. Look at this first |
| `report.md` | notes about the clip, then findings and metrics per rep |
| `bar_path.png` | bar path and bar speed per rep |
| `overlay.mp4` | the video with skeleton, bar and path drawn on |

## 4. Check it before you believe it

On `keyframes.jpg`:

- Each boxed stretch of the height trace should be one lift. A lift with no box was missed; a box
  over walking or re-racking was invented.
- The bar dot should sit on the bar in every tile, and the line through it should lie along the
  barbell. Green means a plate was seen in that frame, blue that the bar's shaft was, and amber that
  the position was carried by the hands.

In `report.md`, read the lines starting with `>` first. `UNRELIABLE`, `Scale check` and
`Camera is about N° off side-on` each say what not to trust. The table of notes is in
[Usage](usage.md#reportmd).

If the lift type is wrong, pass it: `--lift clean_and_jerk`.

## 5. Analyse a session

```
uv run oly-coach batch path/to/session --height-cm 175 --no-video
```

This analyses every video under the folder and writes `runs/<folder>/index.md`, one row per clip with
reps, peak speeds and flags. `--no-video` skips the overlay videos, which saves time; the keyframe
sheets are still written.

- A batch can be stopped and started again: clips that already have results are only listed.
- `--again` re-analyses them from their cached tracks (after an update to the code, say).
- `--match snatch` or `--limit 5` runs part of a folder.
- Exercises with no analysis yet (pulls, presses) are skipped and say so in the index.
- `uv run oly-coach serve runs/<folder> --open` shows the session in the browser, clip by clip. See [Web UI](web-ui.md).

## 6. Optional passes

Both are off by default and each needs its own environment of about 5 GB with PyTorch, on a GPU that
PyTorch can use.

| pass | what it adds | set up |
|---|---|---|
| `--body3d` | knee, hip, ankle, trunk and shin angles from a 3D body model, so they hold at any camera angle | `python tools/body3d/install.py` |
| `--fill-gaps` | follows each plate through frames the detector missed, so fewer frames depend on the wrists | `python tools/gapfill/install.py` |

```
uv run oly-coach analyze clip.mp4 --body3d --fill-gaps
```

Each adds a few minutes per clip. As a guide, a 51-second phone clip (1080 x 1920, 30 frames a second)
with both passes, the point cloud and the overlay took 15 minutes from nothing on an AMD RX 7900 XT;
tracking alone was about 3 of those. If an environment is missing the pass is skipped with a message
and the analysis finishes without it. An environment somewhere else is found through
`OLY_COACH_BODY3D_PYTHON` and `OLY_COACH_GAPFILL_PYTHON` (the path of its Python). What each pass
does and how far it has been checked: [3D body pass](usage.md#3d-body-pass),
[Plate gap filling](usage.md#plate-gap-filling).

Two more:

- `--cloud --show` builds the viewer and opens it: the clip, a 3D point cloud, the body model (with
  `--body3d`) and the coaching for the rep under the cursor, side by side. Open it again later with
  `oly-coach view runs/<clip>`. The point cloud is for looking, not for measuring.
- `--review` asks a vision model to check the keyframe sheet. **It sends frames of your video to a
  third party** and needs an OpenRouter key. See [Review by a vision model](usage.md#review-by-a-vision-model).

## 7. After changing something

If you retrain the detector or change the code, these tell you whether a session got better or worse.
They are described in [the test bed README](../testbed/README.md).

| command | question it answers |
|---|---|
| `uv run python testbed/check_truth.py runs/session --truth truth.json` | are the rep counts and lift types what a person saw on the sheets? |
| `uv run python testbed/check_scale.py runs/session --height-cm 175` | is the metric scale right, judged by gravity and by your height? Better: by [a tape measure](../testbed/README.md#against-a-tape-measure) |
| `uv run python testbed/validate_body3d.py ...` | how close are the joint angles to motion capture? |

To bring a session up to date after a change to bar tracking, without redoing pose:

```
uv run oly-coach batch path/to/session --retrack-bar     # track the bar again, then re-analyse
uv run oly-coach batch path/to/session --again           # re-analyse only, from cached tracks
```
