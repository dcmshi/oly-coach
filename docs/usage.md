# Usage

## Install

The project uses [uv](https://docs.astral.sh/uv/) and needs Python 3.12 or newer.

```
git clone https://github.com/dcmshi/oly-coach
cd oly-coach
uv sync
```

`uv sync` creates `.venv` and installs the `oly-coach` command. Run it with `uv run oly-coach ...`.

Inference runs on ONNX Runtime. On Windows the DirectML build is installed, which works on any
DirectX 12 GPU (AMD, Intel, NVIDIA). On other platforms the standard `onnxruntime` package is
installed.

Model weights are downloaded on first use: the RTMPose models by `rtmlib`, and the Depth Anything 3
model (only when you pass `--cloud`) into `~/.cache/oly-coach/`.

## `oly-coach analyze`

Analyses one video.

```
uv run oly-coach analyze path/to/lift.mp4
uv run oly-coach analyze path/to/lift.mp4 --lift snatch --height-cm 175
uv run oly-coach analyze path/to/lift.mp4 --cloud --show
```

| flag | default | meaning |
|---|---|---|
| `video` (positional) | | Path to the video file. |
| `--lift` | auto | One of `back_squat`, `front_squat`, `snatch`, `clean_and_jerk`, `clean`, `jerk`, `push_press`. Skips auto-detection and overrides the lift read from the file name. |
| `--height-cm` | none | The lifter's height in centimetres, without shoes. Sets the scale for body measurements, and for the bar's distances and speeds when both plates are tracked (see [The scale](#the-scale)). Recommended whenever you know it. |
| `--out` | `runs/<video name>` | Output directory. The default uses the file name without its extension. |
| `--focal-px` | 0.86 of the longer side | The camera's focal length, in pixels of the video. See [The camera's focal length](#the-cameras-focal-length). |
| `--device` | `auto` | `auto`, `directml`, `cuda` or `cpu`. `auto` takes the first available of CUDA, DirectML, then CPU. |
| `--pose-model` | `balanced` | RTMPose size: `lightweight`, `balanced` or `performance`. |
| `--no-pose` | off | Track the bar only. Body checks are skipped and the lifter is assumed to face image right. |
| `--no-video` | off | Do not render `overlay.mp4`. |
| `--no-keyframes` | off | Do not write `keyframes.jpg`. |
| `--body3d` | off | Read leg and trunk angles from a 3D body model. See [3D body pass](#3d-body-pass). |
| `--fill-gaps` | off | Follow the plates through frames the detector missed. See [Plate gap filling](#plate-gap-filling). |
| `--review` | off | Ask a vision model to check the reps on `keyframes.jpg`. See [Review by a vision model](#review-by-a-vision-model). |
| `--review-model` | see below | OpenRouter model id for `--review`. |
| `--retrack` | off | Ignore the cached tracks and run pose and bar tracking again. |
| `--retrack-bar` | off | Track the bar again but keep the cached pose. For clips cached by an older version or with a different plate model. |
| `--classical` | off | Use classical ellipse fitting for the plate even if a learned plate detector model is found. |
| `--no-classifier` | off | Do not use the learned lift classifier even if a model is found. See [How the lift type is chosen](#how-the-lift-type-is-chosen). |
| `--cloud` | off | Also build the viewer recording `scene.rrd`: clip, 3D point cloud, body model and coaching side by side. See [the viewer](#scenerrd-the-viewer). |
| `--cloud-every` | `2` | Use every Nth frame for the point cloud. |
| `--show` | off | Open the Rerun viewer when the recording is ready. Only has an effect with `--cloud`. |

### The scale

Pixels are turned into metres in one of two ways, and the report's `Scale` line says which.

- **From the plate** (the default): a 450 mm plate of known size in the image. It is exact for a
  plate seen side-on at the lifter's distance. Off side-on the two plates are at different
  distances, and the far one is small and often measured short.
- **From the lifter's height** (with `--height-cm`): the lifter's standing height in the image. It
  is used for the bar when the bar track has been brought to the lifter's distance, which is the
  case when both plates are tracked, or one plate whose depth could be read from the lift. A
  track that still follows a single plate at its own distance keeps the plate's scale.

The height is read where the lifter stands upright, which is mostly between lifts. People step back
from the bar, and from an oblique camera that is a step nearer or farther away, up to 7% of scale in the
clips tried. So the scale is then moved to where the lifts are done, judged by how far down the picture the
ankles are ([how](how-it-works.md#the-scale-where-the-lift-is)). That takes a camera within 5° of
level, uprights in the room that show it is, and both ankles in view. Otherwise the scale stays as read where
the lifter stands, and the `Scale` line says why.

On 84 lifts from the floor to overhead by one lifter, filmed about 40° off side-on, this is the bar's travel
over what the lifter's height allows (`testbed/check_scale.py`; 1.00 would be right, but that yardstick is itself only
good to about 3%):

| scale | snatch | sd between clips | clean and jerk | sd between clips |
|---|---|---|---|---|
| plate | 0.87 | 0.017 | 0.90 | 0.019 |
| height, where they stand | 0.96 | 0.045 | 0.96 | 0.015 |
| height, where they lift | 0.97 | 0.017 | 0.96 | 0.019 |

What moving the scale buys is snatch speeds that can be compared from one session to the next: filmed from in front they
had read up to 7% high, from behind up to 5% low. It does not help the clean and jerk. In squats, jerks from the
rack and push presses it makes the scale about 1% larger, 3% at most.
Speeds scale the same way as distances, so pass the height when you have it.

Reps and their events are found with the lifter's own body as the ruler, not with this scale, so their number and
their events do not depend on it.

If the two scales differ by more than 20%, the report carries a `Scale check` note.

### The camera's focal length

How wide the camera sees. The point cloud, the 3D body pass and the forward travel of the bar all use the same
one: 0.86 of the video's longer side (1651 pixels for 1080x1920), which suits a phone's main camera with video
stabilisation on. Heights, speeds and the reps do not depend on it. A wrong one makes the point cloud too deep or
too shallow by as much as it is off, and changes forward travel slightly; heights and widths at the lifter stay right.

If you know better, pass `--focal-px`. It is kept in the clip's `camera.json` and used from then on, also by
`--retrack` and by analyses started from the web page. `--focal-px 0` goes back to the usual one. Ways to find it:

- From the lens: one of `N` mm (35 mm equivalent) is `N / 36` of the longer side, times what stabilisation crops
  off, often 1.1 to 1.2. A 26 mm lens is about 1390 pixels without the crop. A 0.5x or 2x lens is far from the usual one,
  so give it.
- From the room, if it has plenty of straight edges square to each other:
  `experiments/scale_calibration/calibrate_rooms.py` prints one per clip. On 90 clips from one phone it gave 1650 or
  1700 each time.

### Cached tracks

Tracking is the slow part, so its result is saved as `tracks.npz` in the output directory. A later
run on the same output directory loads it and prints `using cached tracks`.

The cache records which pose model was used (or none) and which plate tracker (classical, or the
detector's model file name). If a later run asks for something else, through `--pose-model`,
`--no-pose`, `--classical`, or because a plate model has appeared or gone, it prints
`cached tracks do not match this run (...); retracking` and tracks again.

Pass `--retrack` yourself when:

- you retrained the plate detector under the same file name, or changed tracker code;
- the cache was written by an older version that did not record its settings. For such a cache only
  the presence of pose can be checked.

`--device` does not invalidate the cache. `--lift`, `--height-cm`, `--focal-px`, `--no-classifier`, `--no-video` and
`--cloud` take effect on a cached run.

### Which plate tracker runs

The command prints one of:

```
bar: classical ellipse fitting
bar: learned plate detector (models/plates.onnx)
```

The learned detector is the default whenever a model file is found in one of the locations listed in
[Training the plate detector](training-plate-detector.md#where-the-model-goes). No model is shipped
with the repo or published, so until you train one the classical tracker is used. `--classical` forces
the classical tracker when a model is present.

The line is printed when the clip is tracked, not when cached tracks are reused.

### How the lift type is chosen

In this order:

1. `--lift`.
2. The file name, if it names a lift that has an analysis (see [File names](#file-names)).
3. The learned lift classifier, only when the file name is not recognised at all, pose is available, a
   classifier model is found, and `--no-classifier` was not passed. Its answer is used when its
   probability is at least 0.6 and the class is a lift with an analysis. A push press is a jerk to the
   classifier; if the knees stay straight after the drive, the clip is analysed as a push press.
4. The rules on the bar path and pose (`segment.classify_lift`).

The command prints the result and where it came from, for example `lift: snatch (file name)`,
`lift: clean (classifier, 0.87)` or `lift: back squat (auto-detected)`.

The classifier is experimental, and no model is shipped or published. Without a model file, step 3 is
skipped. See [Training the lift classifier](training-lift-classifier.md).

## `oly-coach batch`

Analyses every video under a folder and writes an index.

```
uv run oly-coach batch path/to/session
uv run oly-coach batch path/to/session --match snatch --limit 5 --no-video
```

| flag | default | meaning |
|---|---|---|
| `folder` (positional) | | Folder to search. Subfolders are included. |
| `--out` | `runs/<folder name>` | Output root. |
| `--match` | none | Only files whose path (relative to the folder) contains this text. Case-insensitive. |
| `--limit` | none | Stop after this many files (after `--match`, in sorted order). |
| `--height-cm` | none | As for `analyze`. Applied to every clip. |
| `--focal-px` | 0.86 of the longer side | As for `analyze`. Applied to every clip that is analysed. |
| `--device` | `auto` | As for `analyze`. |
| `--pose-model` | `balanced` | As for `analyze`. |
| `--no-video` | off | Do not render overlay videos. |
| `--no-keyframes` | off | Do not write the keyframe contact sheets. |
| `--retrack` | off | Re-run tracking and analysis for every clip. |
| `--retrack-bar` | off | Track the bar again in every clip, keeping each clip's cached pose. |
| `--update-tracks` | off | Track the bar again only in clips whose bar track is out of date: cached by an older version, or made with a different plate model from the one found now. The cached pose is kept and the rest are left alone. Safe to rerun after an interruption. |
| `--again` | off | Analyse clips that already have results again, from their cached tracks. Without it (or a retrack flag) such clips are only listed. |
| `--fill-gaps`, `--body3d` | off | As for `analyze`, on every clip. |
| `--no-classifier` | off | As for `analyze`. |
| `--in-process` | off | Analyse every clip in the batch's own process instead of one process per clip. A crash then ends the batch. |

What it does:

- Finds files ending in `.mp4`, `.mov`, `.webm`, `.mkv` or `.avi`, in sorted order.
- Takes the lift type from each file name (see [File names](#file-names)). A file whose name says
  nothing about the lift is analysed with auto-detection.
- Skips a clip whose name is a recognised exercise that has no analysis yet. The index row says
  `skipped: no analysis for this exercise yet`.
- For a file whose name is not recognised, uses the learned lift classifier if a model is found (see
  [How the lift type is chosen](#how-the-lift-type-is-chosen)). If the classifier is confident that the
  clip is an exercise with no analysis (`press`, meaning a press without a dip or from behind the neck, or a pull), the clip is tracked, then skipped with the
  same index note.
- Writes each clip's outputs to `<out>/<relative path without extension>/`.
- Skips the analysis of a clip that already has `analysis.json` in its output folder, and reuses that
  file for the index. Pass `--retrack` to redo it. A changed `--height-cm` alone does not trigger a
  re-run.
- Does not stop on a failing clip. The error is printed and the index row says `failed: ...`.
- Runs each clip in a process of its own. If that process dies (a fault inside a native library, or
  the system killing it for memory), the clip is tried once more. If it dies again the index row says
  `failed: crashed (...)`, the batch carries on with the next clip, and it exits with code 1 at the
  end. Where the clip was when it died is in `crash.log` in its output folder.
- To resume after a crash or after stopping a batch, run the same command again. Finished clips are
  only listed; a clip that was in progress (it still has a `crash.log`) or never started is analysed.
- Never builds the 3D scene. Use `analyze --cloud` on a single clip for that.
- Uses the learned plate detector whenever one is found. There is no `--classical` flag here.

At the end it writes `<out>/index.md`, a table with one row per clip:

| column | content |
|---|---|
| clip | Relative path, linked to that clip's `report.md` |
| lift | The lift that was analysed, followed by `(classifier, 0.87)` when the classifier chose it. For skipped and failed clips, the exercise name from the file, or the classifier's class |
| load | Load from the file name |
| reps | Number of reps found |
| peak speed (m/s) | One value per rep: `peak_velocity_mps`, else `peak_concentric_velocity_mps`, else `jerk_peak_velocity_mps` |
| flags | Codes of all `warn` and `fault` findings in the clip |
| notes | `UNRELIABLE` when the clip's report carries that note |

## Outputs

Each analysed video gets a folder with these files:

| file | what |
|---|---|
| `report.md` | Notes, then per rep: findings and a table of all metrics |
| `analysis.json` | The same data, machine-readable |
| `bar_path.png` | Bar path per rep and vertical bar speed over time |
| `body3d.npz` | 3D joints for the frames inside lifts (only with `--body3d`) |
| `gapfill.npz` | Where the segmentation model followed each plate (only with `--fill-gaps`) |
| `review.md`, `review.json` | A vision model's check of the reps (only with `--review` or `oly-coach review`) |
| `keyframes.jpg` | Contact sheet for checking the reps by eye (not with `--no-keyframes`). See below |
| `overlay.mp4` | The video with skeleton, plate and bar path drawn on it (not with `--no-video`) |
| `scene.rrd` | The viewer recording (only with `--cloud`); open with `oly-coach view` |
| `tracks.npz` | Cached pose and bar tracks |
| `source.json` | Where the run's video is, so that the viewer and the web page can find it |
| `meta.json` | What you told the web page about the clip: load, date, tags, notes (only once you have) |
| `camera.json` | The camera's roll and pitch, read from the uprights in the room, or `null` if there were too few; and its focal length, with `focal_px` if you gave one |

`analyze` also prints the report to the console.

To go through a folder of runs in the browser, with the video, the charts and the coaching side by side, and to
analyse more clips from the page:

```
uv run oly-coach serve runs/session --open
```

It listens on this machine only. See [Web UI](web-ui.md).

### `report.md`

The header gives the lift, the number of reps found, the scale in millimetres per pixel, and the
lifter height. The height line reads `Lifter height implied by that scale` when it comes from the plate
scale, and `Lifter height as given` when you passed `--height-cm`. The `Scale` line says whether the
metres come from the plate or from that height, read where the lifter lifts or only where they stand, and what the
others would have been (see [The scale](#the-scale)).

Lines starting with `>` are notes about the whole clip. Read them first:

| note | meaning |
|---|---|
| `From the file name: ...` | Exercise, set and load parsed from the file name |
| `Lift type from the pose classifier: ...` | The learned classifier chose the lift, with its probability |
| `The classifier does not tell a push press from a jerk ...` | It said jerk, but the knees stayed straight after the drive, so the clip was analysed as a push press |
| `The pose classifier read this as a ..., but no such lift was found ...` | The classifier was confident, but its lift gave no reps, so the rule-based guess was used instead |
| `Ignored N movement(s) that looked like a lift ...` | A candidate rep was dropped because no plate was in view for it, or the lifter's feet were far from where they stand for the rest of the clip (walking to or past the camera) |
| `The pose classifier reads this as a ...` | The classifier is confident the clip is an exercise with no analysis (`press`, which does not include the push press, or a pull). The lift type was then guessed by the rules |
| `Detected lift: ...` | The lift type was guessed, with the reason |
| `Filmed about N° off side-on ...` | The view is 32° to 50° off side-on, judged from the plate's shape and, when both plates are tracked, from how far apart they appear. Forward and backward bar travel is measured, with the margin the note gives. See [Filming](filming.md) |
| `Camera is about N° off side-on ...` | The view is more than 50° off side-on, or oblique with too little to go on; the note says which. Horizontal bar and foot checks are left out |
| `The room shows too few uprights ...` | Nothing in the background tells whether the camera was level, so forward and backward travel may be off by several centimetres at the top of a lift |
| `Bar path across the N reps ...` | Three or more reps (in a clean and jerk, `the N cleans` or `the N jerks`): how far their paths differ at the same height and at the catch. See [Metrics](metrics.md#across-the-reps-of-a-clip) |
| `Scale check: ...` | The plate scale implies a lifter height outside 1.45-2.05 m. Either the camera is oblique (pass `--height-cm`), or the tracked ring is not a 450 mm plate |
| `The bar reached the top edge of the frame during a lift ...` | Inside a rep the bar came within three quarters of a plate radius of the top of the picture, so the plates were cut off there. Lockout and catch height are not measured reliably. Move the camera back or lower |
| `A plate was visible in N% of the frames inside lifts ...` | Between 30% and 70% of in-rep frames had a detected plate. The rest of the path follows the hands |
| `UNRELIABLE: ...` | Fewer than 30% of in-rep frames had a detected plate. All findings except `info` ones are removed. Check `overlay.mp4` |
| `No complete rep was found in the bar trajectory.` | Segmentation found nothing. Check the lift type and the overlay |
| `Velocity loss across the set: ...` | Squats with three or more reps: drop in mean concentric speed from the fastest rep to the last |
| `No pose available ...` | Run with `--no-pose` |

Each rep then lists its findings, most serious first:

| mark | severity | meaning |
|---|---|---|
| `✗` | `fault` | Outside the threshold by a clear margin |
| `!` | `warn` | Worth attention |
| `·` | `info` | Descriptive, not a judgement |
| `✓` | `good` | Within the reference range |

Each finding ends with its reference: the threshold used and where it comes from. The table under the
findings lists every metric for that rep. [Metrics and findings](metrics.md) explains each one.

### `analysis.json`

```
{
  "lift": "snatch",
  "fps": 60.0,
  "m_per_px": 0.0045,
  "facing": 1,                 // +1 lifter faces image right, -1 image left
  "reps": [
    {
      "index": 1,
      "start": 30, "end": 170, // frame indices
      "events": {"liftoff": 30, "peak_velocity": 78, ...},
      "metrics": {"peak_velocity_mps": 1.9, ...},
      "failed": false,         // true: an attempt that was not completed (missed lockout); not counted as a rep
      "path": {                // the bar's path, for drawing reps over each other
        "phases": ["liftoff", "peak_velocity", "peak_height", "catch", "recovery_end"],
        "points_per_phase": 20,
        "forward_m": [0.0, ...],   // from the start of the rep; + is away from the lifter
        "height_m": [0.0, ...],    // above the start of the rep
        "quality": "approximate"   // as in "horizontal" below
      },
      "findings": [
        {"code": "pull_speed", "severity": "good", "message": "...", "value": 1.9,
         "unit": "m/s", "threshold": "...", "source": "...", "rep": 1}
      ]
    }
  ],
  "notes": ["..."],
  "horizontal": {              // how far forward and backward distances can be trusted
    "quality": "approximate",  // "measured" (near side-on), "approximate", or "left_out": do not show them as fact
    "why": "",                 // the reason, when left out
    "angle_deg": 42.0,         // camera off side-on
    "camera_roll_deg": 1.2,    // null: not known, taken as level
    "margin_low_m": 0.025,     // two standard errors after 0.5 m of bar travel ...
    "margin_overhead_m": 0.035 // ... and at the catch, after 1.1 m
  },
  "consistency": {"reps": 3, "of": "cleans",   // what was compared: "cleans", "jerks" or "reps"
                  "path_spread_m": 0.014, "path_spread_max_m": 0.021, "path_spread_max_height_m": 1.3,
                  "catch_spread_m": 0.019},   // {} with fewer than three reps, or when left out
  "stature_m": 1.75,
  "stature_source": "given",   // "given" (--height-cm), "plate" (from the plate scale), or null
  "scale_source": "height_at_lift", // what m_per_px came from: "plate", "height" (where the lifter stands), or
                               // "height_at_lift" (moved to where they lift)
  "plate_m_per_px": 0.0042,    // the plate's own scale when the height's is in use, else null
  "height_m_per_px": 0.0045,   // the height's scale where the lifter stands, when it was moved, else null
  "scale_why": "",             // with "height": why it was not moved
  "filter": {"type": "butterworth", "order": 4, "zero_lag": true, "cutoff_hz": 6.0,
             "residual_analysis_cutoff_hz": 3.0}   // see How it works; the last is a diagnostic
}
```

The values above only illustrate the structure. Events are frame indices into the video.

`path` has `points_per_phase` points for each phase, from one event in `phases` to the next, evenly spaced in time,
and one more for the last event. Point `i * points_per_phase` is therefore event `i`, and the same index is the
same moment of every rep. A squat has the phases `descent_start`, `bottom`, `ascent_end`; a jerk starts at
`jerk_dip_start`; a clean and jerk has both sets of events in one path. Runs made by an older version have none of
`path`, `horizontal` and `consistency`.

### `bar_path.png`

Left panel: the bar path of each rep (up to eight), in centimetres from where that rep started. The
dashed vertical line passes through the start. Negative x is toward the lifter, positive is away. The
axes have equal scale. From an oblique camera the panel says how far off the horizontal positions may be, or that
they are not reliable.

Right panel: vertical bar speed over time, one coloured segment per rep. Nothing is drawn between reps.
Events are labelled on the first rep only.

### `keyframes.jpg`

The quickest way to check that the reps are real and the events sit where they should. It shows the
video frame at every event of every rep (start, bottom, peak speed, catch and so on), labelled with the
frame number and event, with the skeleton and the bar position drawn on. The bar dot is green where a
plate was detected, blue where the bar was placed on its detected shaft, and amber where the position
was carried by the hands. When both plates are tracked, the barbell is drawn as a line from tip to tip.

Under the frames is the bar height over the whole clip, in the same three colours, with each rep
boxed. A lift with no box is a missed rep; a box over walking or re-racking is an invented one; two dips
inside one jerk box mean the dip timing belongs to the wrong dip.

If no rep was found, the sheet shows ten frames spread evenly over the clip instead, which is enough to
see what the lift was.

To redo the sheet after a change to the analysis, run `analyze` again: it reuses the cached tracks, so
it takes seconds.

## Plate gap filling

Optional, off by default, and it needs a separate environment (see `tools/gapfill/README.md`).

The plate detector looks at one frame at a time, so it loses a plate that is blurred in the pull or
half hidden at the catch, and the bar is then placed from the wrists (amber on the keyframe sheet).
With `--fill-gaps`, a confident detection of each plate is handed to a video segmentation model
(SAM 2.1), which follows that one object through the clip. Its position is used on the frames in
which no plate was detected.

```
uv run oly-coach analyze clip.mp4 --fill-gaps
```

- It adds a few minutes per clip on a GPU. On a CPU it is too slow to use.
- The model's track is not taken on trust. A plate's track is used only if it agrees with the
  detector where both saw the plate (within a quarter of a plate radius, typically) and never
  strays more than a radius from it. Within it, a frame is used only if the mask is about the
  size and as convex as it was where the detector agreed, which rules out a half-hidden plate,
  and if it continues the detections next to it. Everything else still follows the wrists.
- The report says how many frames were filled, and names any plate whose track was refused.
- The result is saved as `gapfill.npz` in the run folder and reused; `--retrack` recomputes it.
- It needs the separate plate tracks, which are saved with the tracks since this pass was added.
  For a clip cached before that, pass `--retrack-bar` once.
- It makes plate-less frames plate-based; it does not by itself fix a bar that is in the wrong
  place while a plate is seen.
- Checked so far on a handful of clips from one lifter. Not tested: a plate that leaves the frame,
  plates changed between reps, steel plates.

## 3D body pass

Optional, off by default, and it needs a separate environment (see `tools/body3d/README.md`).

Joint angles are normally measured in the image, which is only right from a true side view. With
`--body3d`, a monocular body-mesh model (GEM-X) is run on the frames inside each lift, with 0.75 s
either side, and knee, hip, ankle, trunk-lean and shin-lean angles are read from its 3D joints, so
they do not depend on where the camera stood. Left and right legs are averaged.

```
uv run oly-coach analyze clip.mp4 --body3d
uv run oly-coach batch path/to/session --body3d
```

- The joints are saved as `body3d.npz` in the run folder and reused; `--retrack` recomputes them.
- It adds minutes per clip and needs a GPU that PyTorch can use.
- Elbow angles, hip-below-knee depth and everything about the bar are unchanged. Reps and events
  do not move.
- If the environment is missing or the model fails, `3D body pass skipped: ...` is printed and the
  analysis finishes with the image-plane angles.
- Trunk and shin lean are measured from the lifter's own standing posture (the median over frames
  with straight knees and hips), not from the model's vertical. On real clips the model placed a
  lifter standing straight 6 to 11° behind vertical, and it is least certain along the line of
  sight, which is where a lifter filmed from behind leans. The report gives the amounts taken off.
- Accuracy: checked against marker motion capture on unloaded squats (108 squats, nine recordings,
  two cameras; `testbed/validate_body3d.py`). Mean absolute error over all views: knee 5.5°, hip
  5.9°, ankle 4.7°, and no worse than 8° from any one view. The image-plane angles were close to
  that only from the side (knee 7°, hip 8°) and 24 to 36° off from the half-profile and the front,
  always reading the joint as straighter than it was. Trunk lean is the weak spot: at the bottom of
  the squat the 3D pass read the trunk 8° (side), 11° (half-profile) and 16° (front) more upright
  than it was. Treat trunk findings with care.
- Another model was tried for the trunk and is not offered. Meta's SAM 3D Body, on the same 108
  squats, read the knee, hip and ankle 1 to 2° closer (3.9°, 4.2° and 3.6°) but the trunk no better:
  10.9° too upright at the bottom on average, against 11.4°. Its weights also need Meta's approval
  for each user. See `experiments/sam3d_body/README.md`.
- Limits: the model takes the camera to be level and [its focal length](#the-cameras-focal-length) to be the usual one
  unless you give it, and it has not been checked on lifts with a bar and plates in front of the body. The focal
  length matters little: with 1650 instead of 1920 pixels the angles in two lifts moved by 1.1° at most. Saved
  results are therefore not redone when it changes. The report says when these angles
  are in use and gives the mean left-right difference as a sanity check.

## Review by a vision model

Optional, off by default. `--review` sends `keyframes.jpg` and the rep events to a vision model
through [OpenRouter](https://openrouter.ai) and asks what a person would check on the sheet: is each
boxed rep a real lift, is there a lift with no box, are the events on the right frames, is the lift
type right. The answer is written to `review.md` and `review.json` in the run folder, and `batch` puts
it in the notes column of `index.md`.

```
export OPENROUTER_API_KEY=...            # PowerShell: $env:OPENROUTER_API_KEY = "..."
                                         # or a line OPENROUTER_API_KEY=... in a .env file in the
                                         # folder you run from (.env is git-ignored)
uv run oly-coach analyze clip.mp4 --review
uv run oly-coach batch path/to/session --review
uv run oly-coach review runs/session     # review runs that already exist; --again to redo
```

Things to know:

- **It sends frames of your video to a third party** (OpenRouter and the model's provider). The file
  name, path and load are not sent. Nothing is sent without `--review` or the `review` command.
- It never changes the measurements or the rep count. It is a prompt to look at the sheet, and it can
  be wrong in both directions.
- A failed review (no key, network, a model that will not answer in the expected shape) prints
  `review skipped: ...` and the analysis finishes normally.
- The model is `--review-model` / `--model`, else `$OLY_COACH_REVIEW_MODEL`, else the default in
  `review.py`. Any OpenRouter model that takes images and supports structured output can be used.

To choose a model, `testbed/compare_reviewers.py` runs several over the same runs and scores them
against answers you write down (see the top of that file).

### `overlay.mp4`

| element | meaning |
|---|---|
| White lines and dots | The tracked skeleton |
| Green circle | The tracked bar position, drawn with the plate's radius. A plate was detected in this frame |
| Amber circle | No plate detected in this frame. In a short dropout (under about 0.3 s) the position is interpolated between the plate positions on either side; in a longer one it follows the wrists |
| Blue circle | No plate detected, but the bar's shaft was, and the position was put on it. Only with a plate model that has a shaft map |
| Line through the circle | The barbell from tip to tip, when both plates are tracked. Same colour as the circle |
| White dot | The smoothed bar position used for the metrics |
| Coloured line | Bar path of the current rep, coloured by bar speed (0 to 2.5 m/s) |
| Grey vertical line | Vertical through the bar position at the start of the rep |
| Text, top left | Lift type, rep number and phase, vertical bar speed |

Between reps the path of the last finished rep stays on screen.

When pose is available the circle is at the middle of the bar, not on a plate. With two plates tracked
it is placed between them; with one, the plate's motion is followed and anchored at the grip. With
`--no-pose` it sits on the plate.

The overlay is the quickest way to check whether to trust a report. If the circle and the path do not
follow the bar, the numbers are wrong.

### `scene.rrd`: the viewer

A [Rerun](https://rerun.io) recording of the whole analysis. Build it with `--cloud` and open it with:

```
uv run oly-coach analyze clip.mp4 --cloud --body3d     # --body3d adds the body model; optional
uv run oly-coach view runs/clip
```

or pass `--show` to `analyze` to open the viewer as soon as it is built. Nothing leaves your machine,
and no API key is involved: the coaching text is the rule-based report.

Side by side, left to right:

| panel | content |
|---|---|
| Clip | The video, with the skeleton, the bar's position and the barbell drawn on. The bar is green where a plate was seen, blue where it was put on the detected shaft, amber where it follows the hands |
| Point cloud | The room and the lifter in 3D, with a 3D skeleton and the bar path of the current rep coloured by speed. Drag to orbit |
| Body model | The 3D body model's joints, during lifts only. Present if the run was made with `--body3d`, now or earlier |
| Coaching: this rep | The findings for the rep under the time cursor. It changes as you scrub |
| Report / Bar height / Bar speed | Tabs: the whole report, and the two time series |

Scrub the timeline at the bottom (`time` in seconds or `frame`) and every panel follows.


| entity | content |
|---|---|
| `world/background` | Static point cloud of the room |
| `world/lifter` | Points of the lifter and barbell, per frame |
| `world/skeleton`, `world/joints` | The 2D keypoints lifted to 3D with the depth map |
| `world/bar_path/rep_N` | 3D bar path of each rep, coloured by speed |
| `world/bar_end` | Current bar position |
| `world/camera/image` | The video frame; `skeleton` and `bar/...` under it are the 2D tracking |
| `body/skeleton`, `body/joints` | The 3D body model, in its own camera frame |
| `coaching/now`, `coaching/report` | The coaching text for the current rep, and the whole report |
| `bar/height_m`, `bar/vertical_speed_mps` | Time series |

The scene comes from single-camera depth estimation. It shows the lift in space. It is not accurate
enough to measure from:

- Heights, widths and the bar path at the lifter's distance are to scale, the same scale as the report's. That
  scale is only as good as what it comes from, so pass `--height-cm`.
- How far away each thing is, is the depth model's guess. A plate can come out a third too large or too small because
  the model puts it too far off or too near, most of all in front of a rack full of plates. A dark head in front of a dark
  background can end up in that background.
- The body model has a panel of its own and is not placed in the cloud.

Recordings made before the focal length was one for the whole scene are squashed by 17% from top to bottom, and may be
the wrong size altogether. Run `analyze --cloud` on the clip again to replace one; the tracking is reused.

## File names

`analyze` and `batch` read metadata from the file name (without extension, lower-cased). Example:

```
tempo clean + jerk set 2 @ 165lbs.mp4
```

gives exercise `tempo clean + jerk`, lift `clean_and_jerk`, set 2, load 165 lb (74.8 kg).

| part | rule |
|---|---|
| separators | Underscores and hyphens are read as spaces, so `snatch_set_2` is the same as `snatch set 2`. |
| load | `@` followed by a number, then optionally `lb`, `lbs`, `kg` or `kgs`. Without a unit the number is taken as pounds. |
| set | The word `set` followed by a number (`set 2`, `set2`). |
| exercise | Everything before the first `set N` or `@`. |

The exercise text is tested against these patterns in order. The first match wins.

| the exercise contains | result |
|---|---|
| `press in split` | recognised, not analysed |
| `snatch push press` | recognised, not analysed |
| the word `ext`, `extension` or `pull` | recognised, not analysed |
| `overhead squat` or `snatch balance` | recognised, not analysed |
| `clean` then `jerk`, with or without `+`, `and` or `&` between them; or `c&j` | `clean_and_jerk` |
| `push press` | `push_press` |
| `jerk` | `jerk` |
| `snatch` | `snatch` |
| `clean` | `clean` |
| `front squat` | `front_squat` |
| `back squat`, or the word `squat` | `back_squat` |

Consequences worth knowing:

- `front_squat.mp4` and `front-squat.mp4` are read as `front squat`.
- Because order matters, `snatch pull` and `clean pull` are "recognised, not analysed", and a
  `push press + jerk` complex is analysed as a push press.
- `clean jerk` and `clean-jerk` are a clean & jerk. A clean followed by anything else before the jerk
  (for example `clean + front squat + jerk`) matches the `jerk` row.
- Any other name containing the word `squat` (for example a pause squat) is analysed as a back squat.
- Modifiers such as `tempo`, `pause`, `power`, `hang` are read but do not change the analysis.

"Recognised, not analysed" means the name is understood but there is no analysis for that exercise yet.
`batch` skips such clips. `analyze` still runs, guesses the lift type from the bar path, and says so in
the report. Pass `--lift` to choose the analysis yourself.

A name that matches nothing (a camera file name, for instance) is not recognised. The lift type is then
auto-detected: by the learned classifier if a model is found, otherwise by the rules.

`--lift` on `analyze` always overrides the file name.
