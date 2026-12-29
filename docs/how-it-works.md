# How it works

The pipeline turns a video into two pixel tracks (the lifter's keypoints and the bar), converts the bar
track to metres using the plate as a ruler, finds reps and events in the bar's vertical motion, and
applies rules to the result.

```mermaid
flowchart TD
    V[Video] --> P[Pose: RTMPose, pick the lifter]
    V --> BG[Background model]
    V --> C[Plate candidates per frame<br/>learned detector if a model is found, else ellipse fitting]
    P --> C
    BG --> C
    C --> L[Viterbi linking, one or two plates]
    P --> F[Fuse plate tracks with the hands]
    L --> F
    F --> K[Metric scale from the plate,<br/>smoothing, velocities]
    P --> J[Joint angles]
    K --> S[Rep segmentation and events]
    S --> CL[Lift type: --lift, file name,<br/>learned classifier, or rules]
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
| The scale where the lift is, from the lifter's height | `scale.py` |
| The camera's tilt | `camera.py` |
| Forward and backward bar travel from an oblique camera | `barpath.py` |
| Gap filling, despiking, smoothing | `signal.py` |
| Reps, events, lift classification | `segment.py` |
| Learned lift classifier (experimental) | `liftclass.py` |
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

1. People with fewer than six confident keypoints, or whose box has no area, are ignored.
2. Each person is matched to an existing track by nearest box centre, if the box is of similar size and
   the track was seen in the last 20 frames. Otherwise a new track starts.
3. The main track is the one with the highest score: `median box area × sqrt(number of frames)`, which
   favours whoever is biggest in frame for longest, times two signs of being the one who lifts. One is how
   far the wrists travel up and down against the ankles, in body heights. The other is the share of frames
   in which a plate of a fitting size is within 2.5 plate radii of the wrists; the plate detector looks at
   40 frames of the clip for this. Without a plate detector only the first counts. Size alone picks the
   spotter beside the rack or the spectator next to the camera when they are nearer than the lifter.
4. Other tracks are stitched onto it, best score first, if they are at least 40% of its size, last at
   least 15 frames, and do not overlap it in time. This covers the lifter walking out of shot and back.

The choice is made when the pose is tracked and is cached with it. `--retrack` makes it again for a clip
analysed before this was so.

The result is a `PoseTrack`: keypoints and confidences per frame. Keypoints below confidence 0.3 are
treated as missing everywhere downstream.

Someone walking in front of the lifter can still take the skeleton with them for a second.
`only_the_lifter` marks those frames as not seen, on fresh and on cached tracks alike. The track is cut
where the body jumps more than a quarter of its height at more than four body heights a second. What lies
between two stretches of at least 1.5 s is someone else if it lasts no more than 3 s and the body then is
back within half its height of where it was. The lifter walking to the camera does not come back like
that, so those frames are kept.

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
  Radii from 0.5 to 2.3 times that are allowed for the learned detector, and from 0.6 to 1.6 times for ellipse
  fitting, where every round thing in the room is a candidate. The range is wide because the plates are 0.7 m to
  either side of the lifter: filmed from the side at 1.5 to 2 m, the nearer one looks 1.5 to 1.9 times its size there.
- The wrists say where the bar is. Candidates far from the hands (3.5 expected radii) are not considered.

Without pose, the whole frame is searched for radii between 4% and 22% of the frame height.

### Background model

`background_model` reads 40 frames spread through the clip and takes their per-pixel median. With a fixed
camera this is the scene with nothing moving in it. Plates stored on racks are in it. The bar being
lifted is not, except where it rests.

It is used in two ways: to look at moving edges first, and to flag a candidate as `static` when the same
shape is also present in the empty scene.

### Plate candidates: classical ellipse fitting

`propose` runs when no detector model is found, or when `--classical` is passed. For each frame, at a working size of 960 pixels on the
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

### Plate candidates: learned detector

`trackers/plates.py`, `propose_learned` in `trackers/barbell.py`

This is the default whenever a model file is found (`find_model`): `propose_learned` then replaces
`propose`. `PlateDetector` runs a small CenterNet-style network on the whole frame at 960 pixels on the
long side. It outputs a centre heatmap, box sizes and sub-cell offsets at quarter resolution. Heatmap
peaks above 0.3 become boxes.

Each box becomes a candidate in the same format: half the longer side is the radius, the ratio of the
sides is the aspect, and the confidence is `0.5 + 0.5 × heatmap score`. A box that overlaps (IoU above
0.5) a plate the detector finds in the background image is flagged `static`. The size (the wider range) and
distance-from-hands limits from the prior apply as before.

No model is shipped or published. You train one on your own footage: see
[Training the plate detector](training-plate-detector.md). Pass `--classical` to `analyze` to ignore a
model that is present.

### Viterbi linking

`link` picks one candidate per frame, or "not visible", so that the total cost over the clip is lowest.

- Unary cost: low support, being `static`, being far from the hands, and being the wrong size all cost.
- Transition cost: jumping in position or changing size costs. Position change is judged two ways and
  the smaller is used: movement in the image (a bar at rest stays put), and movement relative to the grip
  (a bar in the hands moves with them). Plates on a rack behind the lifter fail the second test however
  plate-like they look.
- "Not visible" has a fixed cost, so a frame with only poor candidates is left empty.

For the learned detector this is done twice, for candidates of the usual size (0.6 to 1.6 times the expected one) and
for all, and the longer track is taken. A track that starts on small plates parked on a rack would otherwise
stay with that size.

`_link_refined` links twice. The first pass settles on a plate size for the clip. The second pass keeps
only candidates within about 25% of that size. `drop_inconsistent` then removes detections whose offset
from the grip disagrees with their neighbours in time by more than 0.6 plate radii.

### Two plates and fusion with the hands

Off side-on, both plates are visible, one each side of the hands, and each is hidden at different times.
`track_bar` therefore links three tracks: all candidates, candidates left of the grip, and candidates
right of the grip. A side track counts if it has a plate in at least 8% of frames and the plate
actually travels (by more than half a plate radius; a plate parked on a rack never moves). If both
sides give a track, and together they cover at least half as many frames as the single best one, both are
used. Otherwise the single best track is used. The coverage test is for the view from the side: there the near plate
is in front of the hands, on neither side of them, and what shows left and right is the far plate now and then. Two
such tracks used to replace a single one that had the plate in nearly every frame.

`fuse_with_hands` combines the plate tracks with the wrists:

- With two plates, the bar's sleeve is first taken out of the boxes (`without_sleeve`). Off side-on the
  sleeve sticks out past the nearer plate, and the detector now and then includes it: in nearly every
  frame near the floor, in few overhead. That put the plate's centre 35 to 60 px too far out low down and
  not higher up, which read as 3 to 6 cm of travel in every pull, forward with the camera in front of the
  lifter and backward with it behind. The plate's inner edge is not touched
  by it, so the centre is taken from there and the plate's own width (the 20th percentile over the clip).
  A farther plate that reads narrower than usual is half hidden by the lifter; there the outer edge counts.
- Each plate is first brought to the scale of the middle of the bar, where the hands are. A plate
  nearer the lens than the hands travels further across the image than they do, and a farther one
  less, in proportion to its size in the image. Without this step the near plate ran ahead of the bar
  and the far one lagged, and the path stepped by up to half a plate radius whenever one took over
  from the other, which showed up as peak speeds a third too high.
  - With two plates, how much further off the far one is is read from the lift when it can be: the
    slope of the far plate's height against the near plate's (`_hands_per_plate`), accepted only
    when they were seen together over at least three radii of travel and moved together (r above
    0.99). The near plate's radius, brought to the middle of the bar, then sets the scale. The far
    plate's own radius is a few dozen pixels and tends to come out small; on one clip it disagreed
    with the travel by 20%.
  - Otherwise the scale at the middle of the bar is the harmonic mean of the two radii (it is midway
    between the plates in depth, and image size goes as one over depth).
  - With one plate the ratio is the slope of wrist height against plate height, under the same
    conditions, and the reported radius is the plate's own times that ratio.
- With two plates seen together in at least ten frames, the bar is placed from the plates alone:
  each scaled plate sits a fixed distance from the midpoint of the two, learnt where both were seen
  (median over about four seconds) and applied where only one was. The wrists are not used. Wrist
  keypoints are the least reliable thing in the picture once the arms are overhead and seen from
  behind; anchored to them, the bar showed at shoulder height under a bar that was overhead.
- With one plate, the bar is the scaled plate minus its offset from the grip (midpoint of the
  wrists), the median over the whole clip. So the path is the plate's, and the hands only say where along
  the bar to draw it. The wrists need not be seen in a frame that has the plate. When the scale at the
  hands was not found, the plate stays at its own depth and keeps its own radius: measured in plate radii the path is
  the same, and `at_lifter` is false, so the plate's scale is used and not the lifter's height. The offset used to follow
  the wrists over a second in that case, which made the bar go where the wrist keypoints went. From the side,
  where the plate hides the hands, they are often wrong or missing at the bottom of a squat.
- With two plates that do not keep their distance (one of them is something else), each is tied to the hands by an
  offset that is median-filtered over about a second up the picture and over eight across it.
- With two plates the two estimates are averaged.
- Frames with a plate carry the detector's confidence. Frames without one are filled in two ways, both
  with confidence 0.35:
  - Short dropouts, up to about 0.3 s, are interpolated between the plate-based positions on either
    side. Wrist keypoints jump by several centimetres when the hands are half hidden (in a front rack,
    for example), so dropping a wrist sample into a plate-based path would look like the bar stalling.
  - Longer gaps, and the frames before the first and after the last detection, follow the grip,
    median-filtered over five frames. A correction is added: the difference between the plate-based
    path and the grip at the edges of the gap, interpolated across it (gaps up to 1.5 s, or of any length
    with one plate whose scale at the hands is not known). The path
    therefore has no step where plate tracking drops out or resumes.
  - If the plate model has a shaft map (see
    [Training the plate detector](training-plate-detector.md#the-bars-shaft)), each frame also has the
    bar as a line: the marked cells within six plate radii of the grip are fitted with a straight
    line, joining the pieces either side of the lifter (`trackers/shaft.py`). In the longer gaps the
    wrist-based position is then moved onto that line, keeping its x and taking the height from the
    line (`height_at`), with confidence 0.45. Any standing difference between the line and the
    plate-based positions either side of the gap is carried across it. A line more than five radii
    from the wrist-based position is ignored. The lines of a clip are only used if they agree with the plates:
    in at least ten frames that have both, and in 90% of those, the line has to be within 0.6 plate radii of
    where the plates put the bar, once the standing difference is taken out. The safety bars of a rack
    fail this, because they do not move. Where a plate is detected the line is not used. Where the
    wrists are not seen either (someone is in front of the lifter), the position to look near is
    interpolated between those on either side, over gaps up to 1.5 s.
- When both plates place the bar, the positions of its two tips are also worked out, from the middle
  and each plate's place about it, allowing for the nearer half looking longer (`_bar_ends`). They are
  only drawn, not measured from.
- The view aspect is the mean of the plates' median short/long axis ratios. With two plates it is
  also estimated from their separation, and with one from its distance to the hands. The smaller value is used. See
  [section 3](#3-metric-scale-and-view-angle).

The result is a `BarTrack`: position, radius, confidence and aspect per frame. After fusion the radius
and the aspect are single values for the whole clip. Without pose there is no fusion, and the track is
the single linked plate with per-frame values.

## 3. Metric scale and view angle

`kinematics.metres_per_pixel`, `BarTrack.view_aspect` in `types.py`

A plate seen off-axis projects to an ellipse whose major axis is still the true diameter. The scale is
`0.450 m / (2 × median semi-major axis in pixels)` over frames with confidence above 0.3.

The view aspect is the cosine of how far the camera is from side-on. `BarTrack.view_aspect` returns the
median of the track's aspect values over frames with confidence above 0.5, clipped to 0.3-1.0 (1.0 if
there are none). Where those aspect values come from depends on the track:

- Without pose, they are the per-frame short/long axis ratios of the linked plate.
- With pose, `fuse_with_hands` sets one value for the clip. It starts from the plates' short/long axis
  ratios. When two plates are tracked and both are seen in at least five frames, it also uses how far
  apart they appear. Seen at an angle θ off side-on, two plates `PLATE_SEPARATION_M` = 1.36 m apart on
  the bar are `1.36 × sin θ` apart in the image. The median horizontal distance between the two plate
  tracks, converted to metres with the plate radius, gives θ, and the view aspect is the smaller of
  `cos θ` and the shape-based value. The separation is a sturdier measure than the shape of one plate.

### The scale where the lift is

`scale.stature_at_the_lift`

With `--height-cm` and a bar track at the lifter's distance (`BarTrack.at_lifter`), the scale is the height over the
standing height in pixels (`stature_px`: ankle to top of the head, 90th percentile over the clip, over 0.96). That is the
scale at the distance where the lifter stands upright. If they lift at another distance it is off by the ratio of the two.

For a level camera at height `c`, a point on the floor at distance `d` is `f c / d` below the middle of the picture, and
someone of height `H` standing there is `f H / d` tall. Their ratio does not contain `d`, or the focal length. So:

1. In every frame, ankle-to-head height over how far the ankles are below the middle. Its 90th percentile is the lifter
   upright, wherever that was. Frames with the feet more than 12% nearer or farther than usual do not count.
2. That, times the median of how far the ankles are below the middle in the frames inside lifts, over 0.96, is how
   tall the lifter would look standing where they lift. The height over this is the scale.

The ankles are seen all through a lift, when the lifter is bent over or under the bar and their height cannot be read.
It is one scale for the clip, not one per rep or frame. The bar and the body measurements use it.

It is not done, and the scale stays that of the standing height, when the camera's tilt is not known or more than
5° in pitch or roll, when the ankles are less than a quarter of the lifter's height below the middle of the picture
(a camera so low that a few pixels count for more than a step), when both ankles are seen in fewer than ten frames of the
lifts, or when it would change the scale by more than 15%.

Assuming level what is tilted by 3°, as the clips tried were at most, changes the result by about 1% at most. Lift
type, reps and their events are found before this, on the bar's path as it would be if the lifter stood 1.70 m tall
([reps and events](#6-rep-segmentation-and-events)), so they do not depend on it. The tests are in
`tests/test_scale.py`; `experiments/scale_calibration` compares it with other ways and has its limits.

## 4. Smoothing and kinematics

`kinematics.bar_kinematics`, `signal.py`

1. Frames with confidence below 0.3 are dropped.
2. Gaps are interpolated linearly and the ends are held. Frames filled this way are marked invalid.
3. A Hampel filter replaces isolated spikes with the local median.
4. Pixels become metres. x is forward (the way the lifter faces), y is up, and the origin is the first
   valid frame. Horizontal travel is divided by the view aspect to undo foreshortening. This `x` is what the
   overlays draw. What is measured is `fwd`: the same travel with the camera's tilt and perspective taken
   out as well ([section 5](#5-forward-and-backward-travel)). Without a camera tilt the two are equal.
5. Position is low-pass filtered with a 4th-order zero-lag Butterworth at 6 Hz (a 2nd-order filter run
   forwards and backwards, with the cut-off corrected for the two passes). Velocity and acceleration
   are central differences of the filtered position. This is the filter the weightlifting bar-path
   literature uses (4 to 6 Hz), so speeds here can be set beside published ones. Tracks shorter than
   ten samples are left unfiltered.

The cut-off is `CUTOFF_HZ` in `signal.py` and is written to the report and to `analysis.json`. The
JSON also carries `residual_analysis_cutoff_hz`: the cut-off Winter's residual analysis picks for the
clip's vertical bar path. It is there as a check, not used. On 30 fps phone clips it comes out at 2 to
4 Hz, lower than the fixed value, partly because most of a clip is the bar standing still. A lower
cut-off smooths more and lowers peak speeds; 6 Hz is the conservative end of the published range.

With `--body3d`, `body3d.merge` replaces the leg and trunk angles inside lifts with ones computed from
a 3D body model's joints (see [3D body pass](usage.md#3d-body-pass)). Otherwise:

`kinematics.joint_angles` does the same gap filling and smoothing on the camera-side keypoints and
computes knee, hip, elbow and ankle angles (180° is straight) and torso and shin lean from vertical
(positive is forward).

## 5. Forward and backward travel

`camera.py`, `barpath.py`, `kinematics._forward`

### Geometry

Take a level camera with focal length `f` in pixels. A point `X` to the right of its axis and `Z` in front of
it is seen at `x = f X / Z` across the picture, whatever its height. The bar is level, its middle at `(X, Z)`,
and the camera's axis is an angle `a` away from the bar's direction (`a = 0` is side-on). The lifter's forward
direction is square to the bar: `±(cos a, ± sin a)` in `(X, Z)`. The first sign is the way they face in the
picture, the second depends on which side of the picture the nearer plate is on. After going `s` forward from
`(X0, Z0)` the middle of the bar is at

```
x / f = (X0 ± s cos a) / (Z0 ± s sin a)      so      s = Z0 (x - x0) / (± f cos a - (±) x sin a)
```

The first term is foreshortening. The second is perspective: going forward also brings the bar nearer the lens
or takes it farther off, worth up to a tenth of `s` for a lifter a quarter of the way out from the middle of the
picture. `Z0 / f` is the scale in metres per pixel at the lifter's depth, so the focal length itself only enters
the second term. It is taken to be 0.86 of the picture's longer side unless `--focal-px` gives it (`camera.FOCAL`).

The middle of the bar comes from the two plates, each brought to the scale of the middle by its depth
([above](#two-plates-and-fusion-with-the-hands)). Three things look like forward travel, or could:

| what happens | what it does in the picture | how it is told apart |
|---|---|---|
| The bar turns about the vertical by `t` | One plate goes nearer, the other farther off. Their spacing goes from `sin a` to `sin (a + t)` of the bar's length; the middle stays where it is | It is not mistaken for travel, to first order. The spacing gives the turn |
| The lifter and the bar shift sideways by `d`, along the bar | The middle moves by `d sin a`, the same as `d tan a` of forward travel. At 42° that is 0.9 of it | One bar position cannot say which it was. The feet can: see below |
| The camera is rolled by `r` | Height `h` turns into `h tan r` across the picture, so `h tan r / cos a` of forward travel: 8 cm for 3° and 1.2 m at 42° | The roll is read from the room |

**Roll.** `camera.from_video` takes the median of 15 frames, in which the lifter has gone, finds straight
steep edges, and looks for the roll and pitch under which the most of their length is vertical. At least 12
edges with a total length of one picture height have to agree within 1.2°, or nothing is said and the camera is
taken as level. The result is kept in `camera.json`. On 90 clips it always found enough. Where the phone had been
moved between two clips of one day, the change in roll agreed within 0.15° with the turn needed to lay one
background over the other.

**Shifting sideways.** The feet are on the floor, and a point on the floor is as far away as it is near the
horizon in the picture: at depth `Z` it is `f c / Z` below it, for a camera `c` up. So where the middle of both feet
(heels and big toes) is seen gives both parts of how they moved between lift-off and the catch. The part along
the bar times `tan a` is taken off the bar's travel, spread over the time from peak bar speed, when the feet leave
the floor, to the top of the pull or the catch, when they are down again. This assumes that the bar goes with the
feet. Before that the feet are planted and nothing is taken off.

**Viewing angle.** The plates' spacing gives the angle between the bar and the line of sight to it. With the
camera's tilt known, the angle to the camera's axis follows from where in the picture the bar is
(`kinematics._true_aspect`). In a gym laid out square, where the bar should be in line with the walls, the angle
found from the plates was within 2° of that of the walls in eight of thirteen session and lift groups, and 4° from
it in one. In the other four it was 6 to 10° larger. With heavy bars that is probably because the two stacks are thick,
and their middles farther apart than the 1.36 m assumed. An angle 5° too large at 42° makes forward travel 9% too long.

### How well it works

Made-up lifts with a known path (`tests/synth.filmed`, `tests/test_barpath.py`), seen by a camera rolled by 2.5°,
with plate and foot noise as measured in real tracks (3 px and 2.4 px), the sleeve in the near plate's box, the
lifter landing 5 cm forward and 4 cm to one side, and the roll known to 0.3°:

| angle off side-on | largest error without noise | rms error with noise | worst moment of a lift, median of 20 | margin stated at the catch |
|---|---|---|---|---|
| 0° | 0.2 cm | 0.6 cm | 0.8 cm | 1.7 cm |
| 20° | 0.5 cm | 0.6 cm | 1.1 cm | 2.1 cm |
| 40° | 0.6 cm | 0.9 cm | 1.6 cm | 3.4 cm |
| 50° | 0.6 cm | 1.2 cm | 2.1 cm | 4.6 cm |
| 55° | 0.7 cm | 1.3 cm | 2.4 cm | 5.4 cm |

Without the roll, 2.5° of it puts the catch 5 cm off side-on and 8 cm off at 40°.

There is no ground truth for real clips. What can be checked is whether the numbers follow the camera or the
lifter. In 102 snatches and cleans by one lifter, filmed on five days from 37 to 45° off, sometimes from in front
and sometimes from behind:

| metric | spread within a day | spread between days (snatch) | correlation with the side filmed from |
|---|---|---|---|
| Sweep toward the lifter | 2.9 → 1.9 cm | 3.5 → 1.3 cm | +0.60 → +0.19 |
| Forward swing | 3.2 → 2.4 cm | 3.8 → 1.5 cm | -0.67 → +0.22 |
| Furthest forward of the start | 3.1 → 2.4 cm | 8.0 → 0.6 cm | -0.74 → +0.06 |
| Catch against the start | 6.9 → 3.4 cm | 5.8 → 4.1 cm | -0.20 → +0.16 |
| Feet, catch against lift-off | 3.5 → 2.9 cm | 6.9 → 1.5 cm | +0.66 → -0.02 |

The first number is with the travel only divided by the view aspect, the second as it is now. The last column is 0 if a
number does not depend on where the camera stood. The sweep still goes a little with the camera's roll (correlation
0.38, before 0.48), which with five camera positions may be the lifter or a remainder of the roll.

Two more checks on the same footage: in 33 front squats the bar moved 9 cm forward from standing to the bottom and the
shoulders, which carry it, 7 cm. And by the end of the jerk the bar had turned to the lifter's left on both days there
were jerks, though the nearer plate was the right one on the first day and the left one on the second: by 8° in 24
reps, and by about 13° in the five of 13 reps of the second day where both plates were seen, at an angle too great to
report it.

### What is reported

`barpath.horizontal` decides for the clip, `analysis._from_an_angle` per finding:

- Up to 32° off side-on (view aspect 0.85): **measured**. Thresholds apply as they are.
- From there to 50°, with both plates tracked and seen in at least 70% of the frames inside reps:
  **approximate**. Each finding has a margin, two standard errors: the plates' centres (6 mm), the tilt left over
  (0.3°, or 1.5° when the room did not show it) times the height travelled, and the sideways shift not accounted for
  (1 cm, or 1.5 cm once the feet have moved), each as magnified by the angle. At 42° that is 2.5 cm low in the pull
  and 3.5 cm at the catch. A value on the wrong side of its threshold by more than the margin is judged, with
  the margin in the text. One within the margin becomes an `info` finding that says it is too close to call. If
  the margin is wider than about the size of the thing measured, nothing is said.
- Beyond 50°, or with one plate: **left out**. The made-up lifts would allow 55°, but in real squats filmed at 54°
  and more the path has a bump of 3 to 6 cm at the same height in every rep, probably where the rack hides the
  edge of a plate.

Two things are not reported because they did not pass:

- **Tilt of the bar** (one end higher). The farther plate also looks lower or higher through perspective, in
  proportion to height, and a tilt that comes on as the bar goes up looks the same. In made-up lifts 5 cm of
  tilt read as 1 cm.
- **The trajectory type** off side-on. It turns on 1.5 cm either side of the start line, less than the margin.

## 6. Rep segmentation and events

`segment.py`

Everything here works on bar height and vertical speed. The bar counts as still below 0.08 m/s.

The distances below are what a body does: how deep a dip is, how far a pull goes. So with pose, reps and events are
looked for on the bar's path as it would be if the lifter stood 1.70 m tall (`on_body_scale`), whatever scale the
measurements use. The plates are a poor ruler for this. With iron plates of 25 cm, read as 45 cm ones, a jerk's dip
came out deeper than the deepest that is allowed and a pull faster than any pull, and the reps were lost. It also means that
which reps are found, and where their events are, does not depend on `--height-cm`. What is measured at the
events is measured in the clip's own scale. Without pose the clip's scale is used here too.

### Squats: `squat_reps`

A bottom is a minimum of bar height with at least 0.25 m prominence, at least 0.6 s from the next one.
From each bottom the code first steps out of the bottom 5 cm (the bar often bounces a centimetre
there), then walks back to where the descent began and forward to where the ascent ended. The descent
began, and the ascent ended, where the bar was not moving that way for 0.15 s in a row, so a frame or
two of tracker flicker part-way does not cut the rep short. If the bar slows almost to a stop on the
way up (a sticking point) but later gets back to within 5 cm of where it started, the ascent ends there
and not at the first slow frame, though never later than the next squat's bottom.

A candidate is kept only if:

- the bar went down at least 0.25 m and came back up at least 0.125 m;
- the descent lasted at least 0.35 s and the ascent at least 0.3 s;
- with pose, the more bent knee is under 125° within three frames of the bottom. This rejects the bar
  track dipping while the lifter walks to the rack or unracks. If the knees are not seen there, the rep
  is kept.

Events: `descent_start`, `bottom`, `peak_velocity`, `ascent_end`.

### Lifts from the floor: `pull_reps`

Hand height is measured relative to the body: the height of the grip above the ankles as a fraction of
standing height (`hands_height_rel`).

The floor level is found for each time the bar is down (`floor_levels`): whenever the hands are below 0.2 of
standing height, as they only are with the bar on the floor, it is the lowest the bar was then (10th
percentile), and in between it is interpolated. A bar put down nearer the camera or farther away rests at another
height in the picture, by 10 to 25 cm between the reps of a set filmed from close by. A level more than 35 cm from the
clip's usual one is left out: that is the lifter bent over something else. Where the hands
never are that low, and for telling the lifts apart, there is one level for the clip (`floor_level`): the median
bar height with the hands below 0.25 of standing height and the bar still, in at least five
frames. Otherwise, and without pose, it is the lowest sustained height in the clip (the 2nd percentile of bar height).

The bar counts as on the floor when it is within 8 cm of that level and the hands are below 0.3 of
standing height. Without pose the tolerance is 3 cm and there is no hand test.

A rep is found wherever the bar rises at least 0.6 m above the floor:

| event | definition |
|---|---|
| `liftoff` | last frame the bar was near the floor and still |
| `peak_velocity` | maximum upward bar speed in the pull |
| `peak_height` | first frame after that where the bar stops rising. A bar that is caught without dropping at all may never quite stop: then where it was slowest, below 0.08 m/s, before going on up with the lifter (`_rise_end`) |
| `catch` | the lowest point after the peak, before the bar climbs 8 cm back above it (`_trough`). Waiting for a real rebound keeps tracker jitter at the top of the pull from being taken for the catch. If the drop is under 1 cm, the catch is the peak |
| `recovery_end` | the bar comes to rest above the catch and does not climb another 8 cm within the next second (a pause in the squat is passed over, and with pose any stop with both knees under 125°; a dip first means a jerk is starting, which is not). If the bar goes into that dip without coming to rest, the top it dips from. Overhead, in a snatch, [where the bar is held highest](#the-end-of-a-lift-overhead) |

Reps with a pull shorter than 0.25 s or a rise below 0.6 m are discarded. The attempt ends when the bar
is back at the floor or the video ends.

A drop of under 1 cm at the catch, of a pull or of a jerk, counts as none. Small drops do not fall into two groups: in some
180 lifts by one lifter, drops of 0 to 4 cm are spread evenly, and a drop measured from two trackings of the same clip differs by a
median of 1.2 mm. So a lift whose drop is within a millimetre or two of the limit can be read either way, and its catch is then 3
or 4 frames apart. The jitter of the track is smaller than that (1 to 2 mm from frame to frame), so it does not say where
the limit should be.

### Jerk: `_find_jerk`, `jerk_reps`

`_find_jerk` looks, from a given frame, for a dip of 4 to 40 cm followed by a rise of more than 15 cm
above the height the bar started at (the rack height). The jerk catch is found like the catch of a
pull, with a 5 cm rebound.

The dip starts where the descent to its lowest point began (`_dip_start`). A pause jerk holds the dip low, and the bar
sinks a few centimetres more just before the drive. So a stop on the way counts as part of the dip when the bar had
come down to it, within the three seconds before, by more than it still had to go. A bar that settles onto the shoulders after a
clean has most of the dip still ahead of it, and one that comes up to the stop from below was a rehearsed dip.

If the bar is still coming down fast when the 0.6 s look-ahead for the catch runs out, nothing was
caught: the bar is being brought back to the shoulders, as in a set of push presses. The rep then
ends at the top.

In a clean & jerk it is applied from the end of the clean's recovery (`_jerk_after`). Standing up out of a deep catch,
a snatch's included, is a dip and a rise as well, so with pose the hands decide: the camera-side wrist has to be below the
top of the head when the dip starts and above the nose at the end (medians over five frames). A candidate they
contradict is passed over, and the search goes on from there. One they confirm may have a dip of up to 60 cm, because a
plate much nearer the lens than the lifter moves up to half as far again in the picture as the bar does. In some 150 jerks and
push presses, filmed from all sides, the wrists were never within 0.14 trunk lengths of these limits. Any further jerk done
before the bar goes back to the floor (lowered to the shoulders and driven up again) is then looked
for with `jerk_reps` (`further_jerks`) and reported as a rep of its own with jerk events only.

For a jerk from the rack, `jerk_reps` scans the whole clip, moving on by half a second wherever nothing
is found. Each candidate has to pass `_looks_like_jerk`:

- peak drive speed no higher than 3.5 m/s and a dip lasting at least 0.12 s (anything faster is a
  tracking jump);
- the bar not already moving down faster than 0.16 m/s when the dip starts;
- the bar ending at least 15 cm above its highest point in the 1.5 s before the dip. Standing up out of
  a squat also looks like a dip and a drive, but only returns the bar to where it was;
- with pose, the camera-side wrist within 0.45 torso lengths of shoulder height when the dip starts,
  and above the nose at the end. Each is the median over five frames, because a wrist is now and then
  misplaced for one. If those keypoints are missing the candidate is rejected.

After a jerk, the scan resumes once the bar is back within 8 cm of the height it started from.

A push press is the same dip and drive, so its reps are found by `jerk_reps` too, with the same event
names. It is not caught, so `jerk_peak_height`, `jerk_catch` and `jerk_end` are all the lockout (`_lockout`): the first
frame within 2 cm of the highest the bar gets before it is brought down, in which it is not rising. The bar may slow or stop on
the way there. That is where the press was hard, not its top.

Events: `jerk_dip_start`, `jerk_dip_bottom`, `jerk_peak_velocity`, `jerk_peak_height`, `jerk_catch`,
`jerk_end`.

### The end of a lift overhead

`_held_highest`, `_from_one_spot`

`jerk_end`, and `recovery_end` in a snatch, are first placed like the recovery of a clean: where the bar comes to rest and
is not about to climb another 8 cm. In a split jerk that is often on legs still split, 2 to 5 cm short of full height. So the
highest 0.3 s in which the bar stays within 2 cm is looked for in the three seconds after it, and the event is the
first frame there within 1 cm of that. If nothing is more than 1 cm higher, it stays where it was. Three seconds, because
some lifters wait in the split for over a second before they stand up; with two, the search ended before they held the top.

A lifter who then walks towards the camera also raises the bar in the picture, by about 3 cm for every 3% they come
nearer. That is taken out with the feet: below the horizon the ankles are as far as they are near, whatever the rest of the body
does. A rise has to be there both in the picture and with this taken out. It needs the camera's tilt, for the horizon; where that
is not known, only the picture counts. In a snatch the search also ends at the first step.
The lifter stands straight by then (in 70 snatches by one lifter the knees were at a median of 176°), and a foot moved within
two seconds in every one of them, to draw the feet together or to walk. What the bar gains from the first is about a centimetre
and cannot be told from the second. So the bar may still be 1 to 3 cm higher in the picture after `recovery_end`.

Against marks made by people on 48 clean and jerks (8 sets, each filmed from the front and from the side at 30 frames a second),
the median distance to the mark is 1 frame for the start of the dip, 3 for the catch and 9 for the end. The end was 28 frames
off before this and is still a median of 7 early. That is a difference of definition, not a lag. In the jerks where
the event is more than 3 frames early, the bar is no more than a centimetre below where it is at the mark in 9 of 10, and a
foot is still moving, at a median of 1 m/s at its fastest: the bar is at full height on legs that are still split, and people
mark the hold once the feet are together and still. The first 0.2 s after the event with both ankles below 0.15 m/s is a
median of 6 frames from the mark, as often after it as before. The event is left as the bar's, because what is measured at it is the bar's.

Where the camera's tilt is not known, a lifter who walks towards the camera with the bar overhead draws the event later, by
up to the three seconds of the search.

## 7. Lift classification

`segment.classify_lift`. Skipped when the lift comes from `--lift`, the file name or the learned
classifier.

| test, in order | result |
|---|---|
| Reps start from the floor, and any of them contains a jerk | `clean_and_jerk` |
| A rep starts from the floor, and the wrists end above the nose | `snatch` |
| A rep starts from the floor, otherwise | `clean` |
| A jerk is found, and the knees stay straight after the drive (`pressed_out`) | `push_press` |
| A jerk is found, otherwise | `jerk` |
| A squat rep is found in which the hands do not hang, and the elbows point forward of the shoulders | `front_squat` |
| A squat rep is found in which the hands do not hang, otherwise | `back_squat` |
| Nothing found | `back_squat`, with a note that it is a default |

"Starts from the floor" means the hands are below the shoulders and within about a shin's length of the
ankles at lift-off. Without pose, it means the bar starts the clip near its lowest point. Without pose,
snatch versus clean is decided by whether the bar ends more than 1.25 m above the floor, and front
versus back squat cannot be told apart (back squat is reported).

Jerks are looked for before squats because the evidence for one is the stronger: the hands start at the
shoulders and end above the head (`_looks_like_jerk`), which no squat does. The dip of a jerk, on the
other hand, is a shallow squat. In the clips this was checked on it was up to 0.22 m deep, just short
of the 0.25 m that makes a squat rep, and a scale 10 to 30% too large is enough to take it past that.
Without pose the end of the drive cannot be checked, so there squats are looked for first.

A squat rep counts here only if the hands can have been on a bar at the shoulders: it is dropped when the
camera-side wrist is more than 0.45 torso lengths below the shoulder at the start, the bottom or the end
of the rep (median over five frames; `_hands_hang`). Where no plate is seen the bar track follows the
hands, and those of a lifter walking to the rack, or to the camera to stop it, go down and up again
beside the hips while the knees bend. In 68 squat reps by one lifter the wrists stayed within 0.23 torso
lengths of the shoulders; in the nine such walks they were at least 0.55 below them at the bottom. Hands
that are not seen do not rule a squat out. This test is only for choosing the lift type; `squat_reps`
itself does not apply it.

In a jerk the lifter drops under the bar, so the knees bend again after the drive, split or not; in a
push press they stay straight. `pressed_out` takes the smallest knee angle between peak drive speed and
the catch in each rep (the more bent knee, median over five frames) and calls it a push press when the
typical rep stays above 160°. That cut-off was set on one lifter's clips, where push presses stayed above
170° and jerks went below 147°. Without pose the answer is `jerk`.

The reason for the choice is written into the report.

### Learned classifier (experimental)

`liftclass.py`, called from `cli.py`

`cli.analyze` asks a learned classifier before falling back to the rules, but only when all of these
hold: no `--lift`, the file name is not recognised, pose was tracked, a model file is found
(`liftclass.find_model`), and `--no-classifier` was not passed. The classifier is a logistic regression
on features of the pose track alone (where the hands spend their time relative to the body, how they
travel between floor, shoulders and overhead, hip depth, grip width).

- Probability below 0.6 (`CLASSIFIER_MIN_PROB`): the answer is dropped and the rules decide.
- A lift with an analysis: it is used, and the report gets a `Lift type from the pose classifier` note.
- `jerk` covers the push press as well: the two share a dip and drive, and the classifier learns them as
  one class. If `pressed_out` finds that the knees stayed straight in the reps, the clip is analysed as a
  push press, and a second note says so.
- A class with no analysis (`press`, `pull`): `analyze` lets the rules decide and adds a note; `batch`
  skips the clip. `press` is learnt from presses in the split and snatch push presses. It is not the push
  press: the first has no dip to measure, and the second starts from behind the neck.
- A model that cannot be loaded is ignored with a message.

No model is shipped or published, and no accuracy has been reported for it. See
[Training the lift classifier](training-lift-classifier.md).

## 8. Analysis

`analysis.analyse`

1. Facing direction, bar kinematics, joint angles.
2. Body scale: the plate scale, or `height / standing height in pixels` when `--height-cm` is given. The same for the bar if
   its track is at the lifter's distance. Once the reps are known both are moved to
   [where the lift is](#the-scale-where-the-lift-is).
3. Lift type, if not given.
4. Reps for that lift type, then per-rep metrics and findings (`_pull`, `_pull_body`, `_jerk`,
   `_push_press`, `_squat`).
5. Top of the frame: if, inside a rep, the bar's pixel position comes within 0.75 plate radii of the
   top edge, a note says the top of the lift is not measured reliably.
6. Reliability: the share of in-rep frames with a detected plate (confidence above 0.5; bridged and
   wrist-following frames have 0.35 and do not count). Below 30% the run is marked `UNRELIABLE` and
   only `info` findings are kept. From 30% up to 70% a note is added.
7. The path of each rep for drawing, how far it leaves the vertical, and the spread between reps
   (`_path`, `barpath.consistency`).
8. Oblique view: if the view aspect is below 0.85, findings that rely on horizontal travel (the
   `HORIZONTAL` set) are marked approximate, turned into "too close to call", or removed. See
   [What is reported](#what-is-reported).

Each finding carries a code, a severity, a message, the measured value, the threshold and the source.
[Metrics and findings](metrics.md) lists them all.

## 9. Outputs

| output | module | notes |
|---|---|---|
| `report.md`, `analysis.json` | `report.py` | The JSON is the `LiftAnalysis` dataclass plus the lifter's height and where the scale came from |
| `bar_path.png` | `viz/plots.py` | Matplotlib figure |
| `keyframes.jpg` | `viz/keyframes.py` | Frames at each rep's events, plus the bar height trace with the reps boxed |
| `overlay.mp4` | `viz/overlay.py` | Frames are piped to the ffmpeg binary bundled with `imageio-ffmpeg` (H.264) |
| `scene.rrd` | `viz/scene3d.py` | Only with `--cloud` |

## 10. 3D scene

`viz/scene3d.log_scene`, `depth.py`

There is one static camera, so there is no parallax to reconstruct from. The geometry comes from
per-frame monocular depth (Depth Anything 3, ONNX, run at 518 pixels on the long side), made consistent
as follows (`Z` is the depth at a pixel `(u, v)`, `(cx, cy)` the middle of the picture and `f` the focal length;
the pixel's point is `((u - cx) Z / f, (v - cy) Z / f, Z)`):

1. Depth is estimated for every Nth frame (`--cloud-every`).
2. One focal length `f` is used, the same up and down as across. It is the one in `camera.py` that the bar path uses
   ([Forward and backward travel](#5-forward-and-backward-travel)), or the one given with `--focal-px`. The depth map is not quite in the
   video's proportions (its sides are multiples of 14 pixels), which is allowed for.
3. Each frame's depth is rescaled so that its static background agrees with the first frame. The static
   background is everything outside a generous box around the lifter and the plate.
4. Absolute scale comes from the lifter. Where the report's scale is `m` metres per pixel, things are `f m` away.
   With `--height-cm`, `m` is the lifter's height over their standing height in pixels; without it, the plates' scale. The ratio of
   that distance to the estimated depth of the trunk (shoulders, neck, hips), as a median over the frames in which
   they stand upright, scales the whole scene. With `--no-pose` the depth is read at the plate that was followed.
5. The model puts the lifter some 5 to 10% nearer or farther from one frame to the next, which made them grow and
   shrink. Each frame's lifter and barbell are moved along the line of sight so that the trunk is at its median
   distance over one second. Frames more than 25% off are left alone: there it is somebody walking past.
6. The background point cloud is the per-pixel median over time of the frames where that pixel is not
   covered by the lifter. It is logged once. Low-confidence pixels and depth edges are left out.
7. Per frame, only points inside the lifter's box that stand at least 8 cm in front of the background
   are logged, capped at 12,000 points.
8. The skeleton is lifted to 3D by reading the depth map at each keypoint.
9. The bar path is placed at the lifter's distance, one for the whole clip. What the pictures say about small changes
   in it is too noisy to use.

**Why not the depth model's own focal length.** It gives two, one across and one up and down. For an upright phone
video the second is 1.20 to 1.21 times the first, in each of the seven sessions looked at (clips at 1080x1920); for the same frames
turned on their side the two agree to about 2%. Pixels are square, so the difference is the model's, and it squashed the cloud by
17%. The one across is not to be relied on either: cropping a frame to a square, which leaves the lens as it was,
takes it from about 1620 to 1300 pixels.

**Why not the plate or the bar.** The scale used to be read at the bar's position. Since both plates place the bar, that is
the middle of it, where overhead the depth map shows the wall behind.

**Can the focal length be found from the footage?** Tried on clips from one phone:

| from | result | |
|---|---|---|
| Lines in the room, taken to be square to each other | 1650 or 1700 px in each of 90 clips | Repeatable, but needs such a room. Not run by default; see `experiments/scale_calibration` |
| The two plates' sizes and the bar's length | 1520 px over 89 clips, the middle 80% of them 1310 to 1670 | Too sensitive to a few pixels of the far plate |
| The depth model, across | 1590 to 1690 px in 15 clips | Depends on how the picture is cropped |
| The video file | nothing | The phone wrote its model and no lens data |
| The lifter's height or one plate | nothing | A wider lens nearer by gives the same size |

What it does, on two clips (lifter's height given; median over frames; the same depth maps):

| | should be | snatch, before | now | back squat, before | now |
|---|---|---|---|---|---|
| Focal length across, up and down (px) | alike | 1595, 1928 | 1651, 1651 | 1662, 2000 | 1651, 1651 |
| Lifter's height over their real height | 1 | 0.65 | 0.99 | 1.07 | 0.98 |
| Height of a plate over its width, two plates | 1 | 0.64, 0.68 | 0.81, 0.84 | 0.91, 0.82 | 0.98, 0.84 |
| Length of the bar, from the plates | 2.2 m | 1.59 m | 2.00 m | | |
| Change in the lifter's distance between logged frames (standard deviation) | small | 7.9% | 3.1% | 5.1% | 0.6% |

The lifter's height is what the scale is set by, so it had to come out; the plates and the bar are not used. What
keeps plates from being round is the depth across their face, which the model exaggerates.

The recording also contains the video frames and time series of bar height and vertical speed.
