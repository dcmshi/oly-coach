# How it works

The pipeline turns a video into two pixel tracks (the lifter's keypoints and the bar), converts the bar
track to metres using the plate as a ruler, finds reps and events in the bar's vertical motion, and
applies rules to the result.

```mermaid
flowchart TD
    V[Video] --> P[Pose: RTMPose, pick the lifter]
    V --> BG[Background model]
    V --> C[Plate candidates per frame<br/>classical ellipse fitting or learned detector]
    P --> C
    BG --> C
    C --> L[Viterbi linking, one or two plates]
    P --> F[Fuse plate tracks with the hands]
    L --> F
    F --> K[Metric scale from the plate,<br/>smoothing, velocities]
    P --> J[Joint angles]
    K --> S[Rep segmentation and events]
    S --> CL[Lift classification]
    CL --> A[Metrics and findings]
    J --> A
    A --> R[report.md, analysis.json]
    A --> PL[bar_path.png]
    A --> O[overlay.mp4]
    A --> D[scene.rrd: depth + Rerun]
```

| stage | module |
|---|---|
| Command line, caching, batch | `cli.py` |
| Video reading and writing | `video.py` |
| Pose and lifter selection | `trackers/pose.py` |
| Plate candidates, linking, fusion | `trackers/barbell.py` |
| Learned plate detector | `trackers/plates.py` |
| Scale, bar kinematics, joint angles | `kinematics.py` |
| Gap filling, despiking, smoothing | `signal.py` |
| Reps, events, lift classification | `segment.py` |
| Metrics and findings | `analysis.py` |
| File-name metadata | `meta.py` |
| Report files | `report.py` |
| Plot, overlay, 3D scene | `viz/plots.py`, `viz/overlay.py`, `viz/scene3d.py` |
| Monocular depth | `depth.py` |
| Shared data containers | `types.py` |

All paths are relative to `src/oly_coach/`.

## 1. Pose and lifter selection

`trackers/pose.py`

`PoseEstimator` wraps `rtmlib.BodyWithFeet`: RTMPose with the Halpe-26 keypoint layout (17 body points
plus head, neck, pelvis, toes and heels), run on ONNX Runtime. It returns keypoints for every person in
each frame.

`track_lifter` then decides who the lifter is:

1. People with fewer than six confident keypoints are ignored.
2. Each person is matched to an existing track by nearest box centre, if the box is of similar size and
   the track was seen in the last 20 frames. Otherwise a new track starts.
3. The main track is the one with the largest `median box area × sqrt(number of frames)`: the person who
   is biggest in frame for longest.
4. Other tracks are stitched onto it if they are at least 40% of its size, last at least 15 frames, and
   do not overlap it in time. This covers the lifter walking out of shot and back.

The result is a `PoseTrack`: keypoints and confidences per frame. Keypoints below confidence 0.3 are
treated as missing everywhere downstream.

`PoseTrack.side()` picks the camera-side limbs (left or right) by mean keypoint confidence.
`kinematics.facing_direction` decides which way the lifter faces from toe-versus-heel and nose-versus-hip
positions.

## 2. Bar tracking

`trackers/barbell.py`, entry point `track_bar`

What is tracked is the plate at the end of the bar, not the bar itself.

### Where to look

`priors_from_pose` builds a prior per frame from the pose:

- The expected plate radius in pixels is `0.225 m / 1.70 m × standing height in pixels`. Standing height
  comes from `stature_px` (ankles to head, frames where the lifter is upright at their usual spot).
  Radii from 0.6 to 1.6 times that are allowed.
- The wrists say where the bar is. Candidates far from the hands (3.5 expected radii) are not considered.

Without pose, the whole frame is searched for radii between 4% and 22% of the frame height.

### Background model

`background_model` reads 40 frames spread through the clip and takes their per-pixel median. With a fixed
camera this is the scene with nothing moving in it. Plates stored on racks are in it. The bar being
lifted is not, except where it rests.

It is used in two ways: to look at moving edges first, and to flag a candidate as `static` when the same
shape is also present in the empty scene.

### Plate candidates: classical ellipse fitting

`propose` runs when no learned detector is used. For each frame, at a working size of 960 pixels on the
long side and inside a window around the hands:

1. Blur, Sobel gradients, Canny edges.
2. Fit ellipses to the longest edge contours. If that finds nothing convincing, add circle Hough seeds.
3. Refit each seed to the edge pixels lying near it, so a partial arc snaps onto the whole rim.
4. Reject ellipses that are the wrong size, too flat (short/long axis below 0.3), or strongly tilted. A
   plate seen from an angle is an ellipse with a near-vertical long axis.
5. Score each ellipse by edge support: the fraction of 64 points round it that sit on an image edge
   running along it. At least 0.4 is required.
6. Bumper plates have raised inner rings. Each hit is grown outward to see whether a larger ring fits,
   and rings nested inside a larger well-supported one are dropped.

Edges that differ from the background are tried first. All edges are tried only when nothing convincing
is moving, which is the case when the bar is at rest before a lift.

Up to eight candidates per frame are kept, each as (x, y, semi-major axis, support, aspect, static).

### Plate candidates: learned detector (optional)

`trackers/plates.py`

If a model file is found (`find_model`), `propose_learned` replaces `propose`. `PlateDetector` runs a
small CenterNet-style network on the whole frame at 960 pixels on the long side. It outputs a centre
heatmap, box sizes and sub-cell offsets at quarter resolution. Heatmap peaks above 0.3 become boxes.

Each box becomes a candidate in the same format: the longer side is the plate diameter, the ratio of the
sides is the aspect. A box that overlaps (IoU above 0.5) a plate detected in the background image is
flagged `static`. The size and distance-from-hands limits from the prior apply as before.

No model is shipped. See [Training the plate detector](training-plate-detector.md). Pass `--classical` to
`analyze` to ignore a model that is present.

### Viterbi linking

`link` picks one candidate per frame, or "not visible", so that the total cost over the clip is lowest.

- Unary cost: low support, being `static`, being far from the hands, and being the wrong size all cost.
- Transition cost: jumping in position or changing size costs. Position change is judged two ways and
  the smaller is used: movement in the image (a bar at rest stays put), and movement relative to the grip
  (a bar in the hands moves with them). Plates on a rack behind the lifter fail the second test however
  plate-like they look.
- "Not visible" has a fixed cost, so a frame with only poor candidates is left empty.

`_link_refined` links twice. The first pass settles on a plate size for the clip. The second pass keeps
only candidates within about 25% of that size. `drop_inconsistent` then removes detections whose offset
from the grip disagrees with their neighbours in time by more than 0.6 plate radii.

### Two plates and fusion with the hands

Off side-on, both plates are visible, one each side of the hands, and each is hidden at different times.
`track_bar` therefore links three tracks: all candidates, candidates left of the grip, and candidates
right of the grip. If both sides give a track (a plate in at least 8% of frames), both are used.
Otherwise the single best track is used.

`fuse_with_hands` combines the plate tracks with the wrists:

- For each plate, the offset from the grip (midpoint of the wrists) is median-filtered over about a
  second. That slow offset is geometry. The bar position is the plate position minus it: the plate's
  precise frame-to-frame motion, anchored where the hands hold the bar.
- With two plates the two estimates are averaged, and the radius is the mean of the two, which is the
  scale at the lifter's depth.
- Frames with no plate use the grip alone, with confidence 0.35. Frames with a plate carry the
  detector's confidence.

The result is a `BarTrack`: position, radius, confidence and aspect per frame. Without pose there is no
fusion, and the track is the single linked plate.

## 3. Metric scale from the plate

`kinematics.metres_per_pixel`

A plate seen off-axis projects to an ellipse whose major axis is still the true diameter. The scale is
`0.450 m / (2 × median semi-major axis in pixels)` over frames with confidence above 0.3.

`BarTrack.view_aspect` is the median short/long axis ratio over frames with confidence above 0.5. It is
the cosine of how far the camera is from side-on, and is clipped to 0.3-1.0.

## 4. Smoothing and kinematics

`kinematics.bar_kinematics`, `signal.py`

1. Frames with confidence below 0.3 are dropped.
2. Gaps up to 0.5 s are interpolated linearly. Longer gaps are filled too, but marked invalid.
3. A Hampel filter replaces isolated spikes with the local median.
4. Pixels become metres. x is forward (the way the lifter faces), y is up, and the origin is the first
   valid frame. Horizontal travel is divided by the view aspect to undo foreshortening.
5. Position and velocity come from a Savitzky-Golay filter (quadratic, about 0.17 s, never fewer than
   five samples). Vertical acceleration uses a 0.2 s window.

`kinematics.joint_angles` does the same gap filling and smoothing on the camera-side keypoints and
computes knee, hip, elbow and ankle angles (180° is straight) and torso and shin lean from vertical
(positive is forward).

## 5. Rep segmentation and events

`segment.py`

Everything here works on bar height and vertical speed. The bar counts as still below 0.08 m/s.

### Squats: `squat_reps`

A bottom is a minimum of bar height with at least 0.25 m prominence, at least 0.6 s from the next one.
From each bottom the code walks back to where the descent began and forward to where the ascent ended.

Events: `descent_start`, `bottom`, `peak_velocity`, `ascent_end`.

### Lifts from the floor: `pull_reps`

The floor level is the bar height while the lifter is set at the bar: hands at shin height and bar still
(`floor_level`). Without pose it is the lowest sustained height in the clip.

A rep is found wherever the bar rises at least 0.6 m above the floor:

| event | definition |
|---|---|
| `liftoff` | last frame the bar was near the floor and still |
| `peak_velocity` | maximum upward bar speed in the pull |
| `peak_height` | first frame after that where the bar stops rising |
| `catch` | where the bar stops descending. If the drop is under 1 cm, the catch is the peak |
| `recovery_end` | the bar comes to rest above the catch |

Reps with a pull shorter than 0.25 s or a rise below 0.6 m are discarded. The attempt ends when the bar
is back at the floor or the video ends.

### Jerk: `_find_jerk`, `jerk_reps`

After the recovery of a clean (or from the start of the clip, for a jerk from the rack), the code looks
for a dip of 4 to 40 cm followed by a rise of more than 15 cm above the rack height.

Events: `jerk_dip_start`, `jerk_dip_bottom`, `jerk_peak_velocity`, `jerk_peak_height`, `jerk_catch`,
`jerk_end`.

## 6. Lift classification

`segment.classify_lift`. Skipped when the lift comes from `--lift` or the file name.

| test, in order | result |
|---|---|
| A rep starts from the floor, and it contains a jerk | `clean_and_jerk` |
| A rep starts from the floor, and the wrists end above the nose | `snatch` |
| A rep starts from the floor, otherwise | `clean` |
| A squat rep is found, and the elbows point forward of the shoulders | `front_squat` |
| A squat rep is found, otherwise | `back_squat` |
| A jerk is found | `jerk` |
| Nothing found | `back_squat`, with a note that it is a default |

"Starts from the floor" means the hands are below the shoulders and within about a shin's length of the
ankles at lift-off. Without pose, it means the bar starts the clip near its lowest point. Without pose,
snatch versus clean is decided by whether the bar ends more than 1.25 m above the floor, and front
versus back squat cannot be told apart (back squat is reported).

The reason for the choice is written into the report.

## 7. Analysis

`analysis.analyse`

1. Facing direction, bar kinematics, joint angles.
2. Body scale: the plate scale, or `height / standing height in pixels` when `--height-cm` is given.
3. Lift type, if not given.
4. Reps for that lift type, then per-rep metrics and findings (`_pull`, `_pull_body`, `_jerk`, `_squat`).
5. Reliability: the share of in-rep frames with a detected plate (confidence above 0.5). Below 30% the
   run is marked `UNRELIABLE` and only `info` findings are kept. Below 70% a note is added.
6. Oblique view: if the view aspect is below 0.85, findings that rely on horizontal travel are removed.

Each finding carries a code, a severity, a message, the measured value, the threshold and the source.
[Metrics and findings](metrics.md) lists them all.

## 8. Outputs

| output | module | notes |
|---|---|---|
| `report.md`, `analysis.json` | `report.py` | The JSON is the `LiftAnalysis` dataclass plus `stature_m` |
| `bar_path.png` | `viz/plots.py` | Matplotlib figure |
| `overlay.mp4` | `viz/overlay.py` | Frames are piped to the ffmpeg binary bundled with `imageio-ffmpeg` (H.264) |
| `scene.rrd` | `viz/scene3d.py` | Only with `--cloud` |

## 9. 3D scene

`viz/scene3d.log_scene`, `depth.py`

There is one static camera, so there is no parallax to reconstruct from. The geometry comes from
per-frame monocular depth (Depth Anything 3, ONNX, run at 518 pixels on the long side), made consistent
as follows:

1. Depth is estimated for every Nth frame (`--cloud-every`).
2. One focal length is used for the whole clip: the median of the model's per-frame estimates.
3. Each frame's depth is rescaled so that its static background agrees with the first frame. The static
   background is everything outside a generous box around the lifter and the plate.
4. Absolute scale comes from the plate. A disc of 225 mm radius that appears `r` pixels wide is at
   distance `focal × 0.225 / r`. The ratio of that distance to the estimated depth at the plate, taken
   as a median over frames with a detected plate, scales the whole scene.
5. The background point cloud is the per-pixel median over time of the frames where that pixel is not
   covered by the lifter. It is logged once. Low-confidence pixels and depth edges are left out.
6. Per frame, only points inside the lifter's box that stand at least 8 cm in front of the background
   are logged, capped at 12,000 points.
7. The skeleton is lifted to 3D by reading the depth map at each keypoint.
8. The bar path is placed at one fixed distance for the whole clip, from the typical plate radius. The
   per-frame radius is too noisy to resolve small changes in distance.

The recording also contains the video frames and time series of bar height and vertical speed.
