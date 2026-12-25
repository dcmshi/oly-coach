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
| `--lift` | auto | One of `back_squat`, `front_squat`, `snatch`, `clean_and_jerk`, `clean`, `jerk`. Skips auto-detection and overrides the lift read from the file name. |
| `--height-cm` | none | The lifter's height in centimetres. Sets the scale for body measurements. Matters when the camera is not side-on. See [Filming](filming.md). |
| `--out` | `runs/<video name>` | Output directory. The default uses the file name without its extension. |
| `--device` | `auto` | `auto`, `directml`, `cuda` or `cpu`. `auto` takes the first available of CUDA, DirectML, then CPU. |
| `--pose-model` | `balanced` | RTMPose size: `lightweight`, `balanced` or `performance`. |
| `--no-pose` | off | Track the bar only. Body checks are skipped and the lifter is assumed to face image right. |
| `--no-video` | off | Do not render `overlay.mp4`. |
| `--retrack` | off | Ignore the cached tracks and run pose and bar tracking again. |
| `--classical` | off | Use classical ellipse fitting for the plate even if a learned plate detector is present. |
| `--cloud` | off | Also build the 3D point-cloud recording `scene.rrd`. |
| `--cloud-every` | `2` | Use every Nth frame for the point cloud. |
| `--show` | off | Open the Rerun viewer when the recording is ready. Only has an effect with `--cloud`. |

### Cached tracks

Tracking is the slow part, so its result is saved as `tracks.npz` in the output directory. A later
run on the same output directory loads it and prints `using cached tracks`.

The flags that only affect tracking (`--pose-model`, `--no-pose`, `--classical`, and `--device` for
the trackers) do nothing when a cache is loaded. Pass `--retrack` together with them.
`--lift`, `--height-cm`, `--no-video` and `--cloud` take effect on a cached run.

### Which plate tracker runs

The command prints one of:

```
bar: classical ellipse fitting
bar: learned plate detector (models/plates.onnx)
```

The learned detector is optional and is not shipped with the repo. It is used when a model file is
found in one of the locations listed in
[Training the plate detector](training-plate-detector.md#where-the-model-goes). Otherwise the classical
tracker is used.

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
| `--device` | `auto` | As for `analyze`. |
| `--pose-model` | `balanced` | As for `analyze`. |
| `--no-video` | off | Do not render overlay videos. |
| `--retrack` | off | Re-run tracking and analysis for every clip. |

What it does:

- Finds files ending in `.mp4`, `.mov`, `.webm`, `.mkv` or `.avi`, in sorted order.
- Takes the lift type from each file name (see [File names](#file-names)). A file whose name says
  nothing about the lift is analysed with auto-detection.
- Skips a clip whose name is a recognised exercise that has no analysis yet. The index row says
  `skipped: no analysis for this exercise yet`.
- Writes each clip's outputs to `<out>/<relative path without extension>/`.
- Skips the analysis of a clip that already has `analysis.json` in its output folder, and reuses that
  file for the index. Pass `--retrack` to redo it. A changed `--height-cm` alone does not trigger a
  re-run.
- Does not stop on a failing clip. The error is printed and the index row says `failed: ...`.
- Never builds the 3D scene. Use `analyze --cloud` on a single clip for that.
- Uses the learned plate detector whenever one is found. There is no `--classical` flag here.

At the end it writes `<out>/index.md`, a table with one row per clip:

| column | content |
|---|---|
| clip | Relative path, linked to that clip's `report.md` |
| lift | The lift that was analysed (or the exercise name from the file, for skipped and failed clips) |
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
| `overlay.mp4` | The video with skeleton, plate and bar path drawn on it (not with `--no-video`) |
| `scene.rrd` | 3D recording for Rerun (only with `--cloud`) |
| `tracks.npz` | Cached pose and bar tracks |

`analyze` also prints the report to the console.

### `report.md`

The header gives the lift, the number of reps found, the scale in millimetres per pixel, and the
lifter height. The height is the one implied by the plate scale, or the value of `--height-cm` if you
passed it.

Lines starting with `>` are notes about the whole clip. Read them first:

| note | meaning |
|---|---|
| `From the file name: ...` | Exercise, set and load parsed from the file name |
| `Detected lift: ...` | The lift type was guessed, with the reason |
| `Camera is about N° off side-on ...` | The plate looks like an ellipse. Horizontal bar checks are left out. See [Filming](filming.md) |
| `Scale check: ...` | The plate scale implies a lifter height outside 1.45-2.05 m. Either the camera is oblique (pass `--height-cm`), or the tracked ring is not a 450 mm plate |
| `A plate was visible in N% of the frames inside lifts ...` | Between 30% and 70% of in-rep frames had a detected plate. The rest of the path follows the wrists |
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
      "findings": [
        {"code": "pull_speed", "severity": "good", "message": "...", "value": 1.9,
         "unit": "m/s", "threshold": "...", "source": "...", "rep": 1}
      ]
    }
  ],
  "notes": ["..."],
  "stature_m": 1.75
}
```

The values above only illustrate the structure. Events are frame indices into the video.

### `bar_path.png`

Left panel: the bar path of each rep (up to eight), in centimetres from where that rep started. The
dashed vertical line passes through the start. Negative x is toward the lifter, positive is away. The
axes have equal scale.

Right panel: vertical bar speed over time, one coloured segment per rep. Nothing is drawn between reps.
Events are labelled on the first rep only.

### `overlay.mp4`

| element | meaning |
|---|---|
| White lines and dots | The tracked skeleton |
| Green circle | The tracked bar position, drawn with the plate's radius. A plate was detected in this frame |
| Amber circle | No plate detected in this frame; the position is the midpoint of the wrists |
| White dot | The smoothed bar position used for the metrics |
| Coloured line | Bar path of the current rep, coloured by bar speed (0 to 2.5 m/s) |
| Grey vertical line | Vertical through the bar position at the start of the rep |
| Text, top left | Lift type, rep number and phase, vertical bar speed |

Between reps the path of the last finished rep stays on screen.

When pose is available the circle is centred where the hands hold the bar, not on the plate itself: the
tracker follows the plate's motion but anchors it at the grip. With `--no-pose` it sits on the plate.

The overlay is the quickest way to check whether to trust a report. If the circle and the path do not
follow the bar, the numbers are wrong.

### `scene.rrd`

A [Rerun](https://rerun.io) recording. Open it with:

```
uv run rerun runs/<video name>/scene.rrd
```

or pass `--show` to `analyze` to open the viewer directly.

The layout has a 3D view on the left and, on the right, the video, the bar height and the vertical bar
speed. Scrub the timeline (`time` in seconds or `frame`) to move through the lift.

| entity | content |
|---|---|
| `world/background` | Static point cloud of the room |
| `world/lifter` | Points of the lifter and barbell, per frame |
| `world/skeleton`, `world/joints` | The 2D keypoints lifted to 3D with the depth map |
| `world/bar_path/rep_N` | 3D bar path of each rep, coloured by speed |
| `world/bar_end` | Current bar position |
| `world/camera/image` | The video frame |
| `bar/height_m`, `bar/vertical_speed_mps` | Time series |

The scene comes from single-camera depth estimation. It shows the lift in space. It is not accurate
enough to measure from.

## File names

`analyze` and `batch` read metadata from the file name (without extension, lower-cased). Example:

```
tempo clean + jerk set 2 @ 165lbs.mp4
```

gives exercise `tempo clean + jerk`, lift `clean_and_jerk`, set 2, load 165 lb (74.8 kg).

| part | rule |
|---|---|
| load | `@` followed by a number, then optionally `lb`, `lbs`, `kg` or `kgs`. Without a unit the number is taken as pounds. |
| set | The word `set` followed by a number (`set 2`, `set2`). |
| exercise | Everything before the first `set N` or `@`. |

The exercise text is tested against these patterns in order. The first match wins.

| the exercise contains | result |
|---|---|
| `press in split` | recognised, not analysed |
| `snatch push press` | recognised, not analysed |
| the word `ext`, `extension` or `pull` | recognised, not analysed |
| `clean` then `+`, `and` or `&` then `jerk` | `clean_and_jerk` |
| `push press` | `jerk` |
| `jerk` | `jerk` |
| `snatch` | `snatch` |
| `clean` | `clean` |
| `front squat` | `front_squat` |
| `back squat`, or the word `squat` | `back_squat` |

Consequences worth knowing:

- Words must be separated by spaces. `front_squat.mp4` is not recognised.
- Because order matters, `snatch pull` and `clean pull` are "recognised, not analysed", and a push press
  is analysed as a jerk.
- `clean jerk` without `+`, `and` or `&` matches the `jerk` row.
- Any other name containing the word `squat` (for example an overhead squat) is analysed as a back squat.
- Modifiers such as `tempo`, `pause`, `power`, `hang` are read but do not change the analysis.

"Recognised, not analysed" means the name is understood but there is no analysis for that exercise yet.
`batch` skips such clips. `analyze` still runs, guesses the lift type from the bar path, and says so in
the report. Pass `--lift` to choose the analysis yourself.

A name that matches nothing (a camera file name, for instance) is not recognised. The lift type is then
auto-detected.

`--lift` on `analyze` always overrides the file name.
