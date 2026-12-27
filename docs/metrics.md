# Metrics and findings

This is the reference for everything `analysis.py` produces. Metrics are the numbers in the table under
each rep in `report.md` and in `analysis.json`. Findings are the feedback lines, each with a code.

Thresholds are quoted from the code. They have not been validated against coach ratings.

## Conventions

- Bar positions are in metres. x is forward (the way the lifter faces, away from the lifter), y is up.
- Per-rep bar metrics are measured from the bar position at the start of that rep (lift-off, or the
  start of the descent for squats).
- The bar position is the plate centre, so "height" is height of the bar above its start.
- Bar speed is vertical speed unless stated otherwise.
- Joint angles are 2D angles from the camera-side limbs. 180° is straight. Leans are from vertical,
  positive forward.
- Body measurements in metres use the body scale: the plate scale, or the lifter's height divided by
  their standing height in pixels when `--height-cm` is given.
- Severities in the tables are for the snatch unless a row says otherwise. See [Sources](#sources) for
  how a clean is treated.

## Severities

| severity | meaning |
|---|---|
| `fault` | Outside the threshold by a clear margin |
| `warn` | Outside the threshold |
| `info` | Descriptive. No judgement |
| `good` | Within the reference |

## Sources

Each finding carries one of these source strings.

| constant | string |
|---|---|
| `CUNANAN` | Cunanan et al. 2020 (elite snatch bar paths) |
| `NAGAO` | Nagao et al. 2019 (successful vs unsuccessful snatches) |
| `GRABE` | Grabe & Widule 1988 (jerk norms) |
| `TILLAAR` | van den Tillaar et al. 2024 (1RM squat sticking region) |
| `CONVENTION` | coaching convention, not a published threshold |
| `IPF` | IPF depth rule |
| `NO_CLEAN_NORM` | no verified clean-specific norm; snatch values are not applied |
| `NO_PRESS_NORM` | no verified push press norm; the jerk value is for comparison only |

`press_out` uses the literal string "IWF rule". For a clean, `trajectory_type` uses "classification
from Cunanan et al. 2020 (elite snatch bar paths); no clean norm".

The published bar values are snatch values. A clean (on its own or in a clean & jerk) gets the same
measurements, but as `info` findings with the threshold text `not judged for the clean` (`UNJUDGED`)
and the source `NO_CLEAN_NORM`. See the table below.

## When findings are removed

| condition | effect |
|---|---|
| Plate detected in fewer than 30% of the frames inside reps | Run marked `UNRELIABLE`. Only `info` findings are kept |
| Camera more than about 32° off side-on (view aspect below 0.85) | Findings marked "H" in the tables below are removed, whatever their severity |
| No pose (`--no-pose`) | Findings marked "pose" are not produced |

The view aspect is the cosine of the angle off side-on. It comes from the plate's short/long axis ratio
and, when both plates are tracked, from their apparent separation, whichever is smaller. See
[How it works](how-it-works.md#3-metric-scale-and-view-angle).

Metrics are never removed. At an oblique angle the horizontal ones are still listed but are approximate.

Two further conditions add a note to the report and remove nothing:

| condition | note |
|---|---|
| Plate detected in 30% or more, but fewer than 70%, of the frames inside reps | `A plate was visible in N% of the frames inside lifts ...` The rest of the path follows the hands, good to a few centimetres |
| Inside a rep, the bar comes within 0.75 plate radii of the top edge of the frame | `The bar reached the top edge of the frame during a lift ...` Peak height, catch height and the metrics built on them are not reliable |

"Plate detected" means a frame whose bar confidence is above 0.5. Frames bridged between detections or
following the wrists have confidence 0.35 and do not count.

## Snatch, clean, and the pull of a clean & jerk

Produced by `_pull` and `_pull_body`. Events used: `liftoff`, `peak_velocity`, `peak_height`, `catch`,
`recovery_end`. The catch is the bar's lowest point after the peak, before it rebounds by 8 cm; see
[How it works](how-it-works.md#lifts-from-the-floor-pull_reps).

### Metrics

| key | unit | what it measures |
|---|---|---|
| `peak_velocity_mps` | m/s | Vertical bar speed at the `peak_velocity` event |
| `peak_height_m` | m | Bar height at the top of the pull, above lift-off |
| `drop_to_catch_m` | m | Bar height at the top of the pull minus bar height at the catch |
| `catch_over_peak_pct` | % | Catch height as a percentage of peak height. Both are measured from the platform (0.225 m is added to each, since the bar centre starts one plate radius above the floor) |
| `rearward_sweep_m` | m | Furthest the bar moved toward the lifter between lift-off and peak speed. Positive is toward the lifter |
| `forward_excursion_m` | m | From that most rearward point, how far the bar then travelled forward before peak height |
| `loop_to_catch_m` | m | From that most forward point, how far the bar came back by the catch |
| `net_horizontal_m` | m | Bar position at the catch relative to lift-off. Positive is in front of the start |
| `pull_time_s` | s | Lift-off to peak speed |
| `turnover_time_s` | s | Peak speed to catch |
| `trajectory_type` | 1, 2 or 3 | Bar path type relative to the vertical line through the start (see below) |
| `arm_bend_before_peak_deg` | deg | Pose. Largest elbow angle in the first quarter of the pull minus the smallest elbow angle in the first 85% of the pull (lift-off to peak speed) |
| `torso_tip_first_pull_deg` | deg | Pose. Largest torso lean between lift-off and the bar passing the knee, minus torso lean at lift-off |
| `foot_displacement_m` | m | Pose. Heel position just after the catch minus heel position just before lift-off. Positive is forward |
| `elbow_extension_after_catch_deg` | deg | Pose, snatch only. Largest elbow angle between catch and end of recovery, minus elbow angle at the catch |

Trajectory type, from `trajectory_type()`:

| type | path |
|---|---|
| 1 | Toward the lifter, then away and across the start line, then toward |
| 2 | Toward, away, toward, without crossing the start line |
| 3 | Away from the lifter first (more than 1.5 cm forward while below 0.30 m, before any 1.5 cm rearward movement), then toward, away, toward |

"The bar passing the knee" is where the bar has risen more than `max(0.10, knee height − 0.225 + 0.08)`
metres, with knee height taken from the ankle and knee keypoints at lift-off.

### Findings

| code | severity | condition | threshold text | source | notes |
|---|---|---|---|---|---|
| `trajectory_type` | info | always | types 1-3 | CUNANAN (snatch); see Sources (clean) | H. Never a fault |
| `bar_away_off_floor` | fault | snatch, `rearward_sweep_m` < 0.02 | elite 0.06 ± 0.03 m toward the lifter | CUNANAN | H |
| `bar_away_off_floor` | info | clean, `rearward_sweep_m` < 0.02 | not judged for the clean | NO_CLEAN_NORM | H |
| `bar_sweep` | good | snatch, `rearward_sweep_m` ≥ 0.02 | elite 0.06 ± 0.03 m | CUNANAN | H |
| `bar_sweep` | info | clean, `rearward_sweep_m` ≥ 0.02 | not judged for the clean | NO_CLEAN_NORM | H |
| `bar_loop_forward` | warn | snatch, 0.09 < `forward_excursion_m` ≤ 0.12 | elite 0.06 ± 0.03 m; flagged above 0.09 m | CUNANAN | H |
| `bar_loop_forward` | fault | snatch, `forward_excursion_m` > 0.12 | same | CUNANAN | H |
| `caught_forward` | fault | snatch, `net_horizontal_m` > 0.02 | elite catch 0.10-0.12 m behind the start | NAGAO | H |
| `caught_forward` | info | clean, `net_horizontal_m` > 0.02 | not judged for the clean | NO_CLEAN_NORM | H |
| `small_loop` | warn | snatch, not caught forward, `loop_to_catch_m` < 0.05 and `net_horizontal_m` > −0.03 | elite 0.11 ± 0.05 m | NAGAO | H |
| `slow_pull` | warn | snatch, `peak_velocity_mps` < 1.6 | elite 1.8-1.9 ± 0.13 m/s; flagged below 1.6 | CUNANAN | |
| `pull_speed` | good | snatch, `peak_velocity_mps` ≥ 1.6 | elite 1.8-1.9 ± 0.13 m/s | CUNANAN | |
| `pull_speed` | info | clean | not judged for the clean | NO_CLEAN_NORM | Reported, not judged |
| `large_drop` | warn | snatch, `drop_to_catch_m` > 0.22 | elite 0.15-0.17 ± 0.04 m; flagged above 0.22 | NAGAO | |
| `drop` | good | snatch, `drop_to_catch_m` ≤ 0.22 | elite 0.15-0.17 ± 0.04 m | NAGAO | |
| `early_arm_bend` | warn | `arm_bend_before_peak_deg` > 30 | flagged above 30° | CONVENTION | pose |
| `hips_rise_early` | warn | `torso_tip_first_pull_deg` > 12 | flagged above 12° | CONVENTION | pose |
| `jump_forward` | warn | `foot_displacement_m` > 0.06 | flagged above 0.06 m forward | CONVENTION | pose, H |
| `jump_back` | info | `foot_displacement_m` < −0.12 | (none) | CONVENTION | pose, H |
| `press_out` | fault | snatch, elbow angle at the catch < 150° and `elbow_extension_after_catch_deg` > 20 | elbows must be locked when the bar is received | "IWF rule" | pose |

Notes on the clean:

- No clean-specific norms are in the code, so nothing about a clean's bar path or speed is judged.
  `bar_away_off_floor`, `bar_sweep`, `caught_forward` and `pull_speed` are reported as `info`.
- `bar_loop_forward`, `small_loop`, `slow_pull`, `large_drop`, `drop` and `press_out` are snatch only.
- The pose-based checks (`early_arm_bend`, `hips_rise_early`, `jump_forward`, `jump_back`) apply to
  both.

A pose metric is left out of the table for a rep when the keypoints it needs were not seen: the elbow
early in the pull for `arm_bend_before_peak_deg`, the heel at lift-off and at the catch for
`foot_displacement_m`, the elbow at the catch for `elbow_extension_after_catch_deg`.

## Jerk, and the jerk of a clean & jerk

Produced by `_jerk`. Events used: `jerk_dip_start`, `jerk_dip_bottom`, `jerk_peak_velocity`,
`jerk_peak_height`, `jerk_catch`. There are no pose-based jerk findings; the pose is only used to decide
whether a dip and drive is a jerk at all.

### Metrics

| key | unit | what it measures |
|---|---|---|
| `jerk_dip_depth_m` | m | Bar height at the start of the dip minus bar height at the bottom of the dip |
| `jerk_dip_time_s` | s | Start of the dip to bottom of the dip |
| `jerk_braking_time_s` | s | From the fastest downward bar speed in the dip to the bottom of the dip |
| `jerk_dip_forward_m` | m | Furthest forward the bar goes between the start of the dip and peak drive speed, relative to the start of the dip |
| `jerk_peak_velocity_mps` | m/s | Vertical bar speed at peak drive speed |
| `jerk_drive_height_m` | m | Bar height at the top of the drive, above the start of the dip |
| `jerk_drop_to_catch_m` | m | Bar height at the top of the drive minus bar height at the catch |
| `jerk_dip_depth_pct_stature` | % | Dip depth as a percentage of the lifter's height. Needs pose. Uses `--height-cm` if given, otherwise the height implied by the plate scale |

### Findings

| code | severity | condition | threshold text | source | notes |
|---|---|---|---|---|---|
| `jerk_dip_deep` | warn | `jerk_dip_depth_pct_stature` > 13 | elite about 10%; flagged above 13% | GRABE | pose |
| `jerk_dip_shallow` | info | `jerk_dip_depth_pct_stature` < 6 | elite about 10% | GRABE | pose |
| `jerk_dip_forward` | warn | `jerk_dip_forward_m` > 0.04 | elite about 0.017 m; flagged above 0.04 | GRABE | H |
| `jerk_slow_reversal` | warn | `jerk_braking_time_s` > 0.22 | optimal about 0.14 s; flagged above 0.22 | GRABE | |
| `jerk_weak_drive` | warn | `jerk_peak_velocity_mps` < 1.4 | at least 1.4 m/s | GRABE | |
| `jerk_drive` | good | `jerk_peak_velocity_mps` ≥ 1.4 | at least 1.4 m/s | GRABE | |

## Push press

Produced by `_push_press`, from the same events as the jerk (the rep finder is the same, so they are
called `jerk_...` here too). The metrics are the jerk's, under the same keys, without
`jerk_drop_to_catch_m`: a push press is pressed to the top, not dropped under, so there is no catch to
measure.

Nothing is judged. The published dip and drive values are for the jerk, and no verified ones for the push
press were found, so each number is an `info` finding with the jerk's value beside it for comparison. There
are no findings about a split, foot movement or a catch.

| code | severity | condition | threshold text | source | notes |
|---|---|---|---|---|---|
| `press_dip` | info | always | jerk: elite about 10% | NO_PRESS_NORM | pose |
| `press_dip_forward` | info | always | jerk: elite about 0.017 m | NO_PRESS_NORM | H |
| `press_reversal` | info | always | jerk: optimal about 0.14 s | NO_PRESS_NORM | |
| `press_drive` | info | always | jerk: at least 1.4 m/s | NO_PRESS_NORM | |

An attempt that is not locked out is still counted as a rep, and the report does not say it was missed.

## Failed attempts

Applies to the snatch, the jerk, the clean and jerk and the push press, in clips with three or more
such lifts. Produced by `_missed_lockouts`.

An attempt is marked `failed` when both of these hold at the frame the lift should end on:

- neither elbow reads 160° or more in the image (median over seven frames). One arm often reads bent
  when it points towards the camera, so one bent arm is not enough;
- the bar is at least 8 cm below the median height the clip's other reps were held at.

| key | unit | meaning |
|---|---|---|
| `lockout_elbow_deg` | deg | The straighter elbow's angle there. Only on failed attempts |

| code | severity | when | threshold | source |
|---|---|---|---|---|
| `missed_lockout` | fault | as above | an elbow at 160° or more | CONVENTION |

A failed attempt stays in the report and on the keyframe sheet, headed `Rep N (failed attempt)`, with
`"failed": true` in `analysis.json`. It is left out of `Reps found` and shown apart in the batch
index (`4 + 1 failed`). With fewer than three lifts there is nothing to compare the bar's height
with, and nothing is failed. Lifts missed in other ways (dropped in front, not stood up) are not
detected. The two thresholds come from one lifter's footage: one miss in 185 lifts.

## Back squat and front squat

Produced by `_squat`. Events used: `descent_start`, `bottom`, `ascent_end`.

### Metrics

| key | unit | what it measures |
|---|---|---|
| `depth_bar_travel_m` | m | Bar height at the start of the descent minus bar height at the bottom |
| `eccentric_time_s` | s | Start of descent to bottom |
| `concentric_time_s` | s | Bottom to end of ascent |
| `mean_concentric_velocity_mps` | m/s | Bar rise from bottom to end of ascent, divided by `concentric_time_s` |
| `peak_concentric_velocity_mps` | m/s | Highest vertical bar speed on the way up |
| `bar_horizontal_range_m` | m | Horizontal range of the bar over the whole rep |
| `bar_forward_at_bottom_m` | m | Bar position at the bottom relative to the start of the descent. Positive is forward |
| `sticking_velocity_mps` | m/s | Only if a sticking region is found. Lowest bar speed in it |
| `sticking_height_m` | m | Only if a sticking region is found. Bar height above the bottom at that lowest speed |
| `hip_below_knee_m` | m | Pose. Hip keypoint height below the knee keypoint at the bottom. Positive means the hip is lower |
| `knee_angle_bottom_deg` | deg | Pose. Knee angle at the bottom |
| `torso_lean_bottom_deg` | deg | Pose. Torso lean from vertical at the bottom |
| `shin_lean_bottom_deg` | deg | Pose. Shin lean from vertical at the bottom |
| `torso_tip_out_of_hole_deg` | deg | Pose. Largest torso lean in the first third of the ascent minus torso lean at the bottom |
| `torso_minus_shin_deg` | deg | Pose. Torso lean minus shin lean at the bottom |

Sticking region: the ascent has a first speed peak out of the bottom, then a dip, then the main speed
peak. A sticking region is recorded when the lowest speed between the two peaks is above zero and below
85% of the first peak. It is only looked for when the main peak is more than four frames after the
bottom.

### Findings

| code | severity | condition | threshold text | source | notes |
|---|---|---|---|---|---|
| `sticking_point` | info | sticking region found and `sticking_velocity_mps` ≥ 0.1 | 1RM lifts dip to about 0.09 m/s at 0.21 m | TILLAAR | |
| `sticking_point` | warn | sticking region found and `sticking_velocity_mps` < 0.1 | same | TILLAAR | |
| `bar_path_drift` | warn | `bar_horizontal_range_m` > 0.08 | flagged above 0.08 m | CONVENTION | H. The message adds "forward at the bottom" when `bar_forward_at_bottom_m` > 0 |
| `bar_path` | good | `bar_horizontal_range_m` ≤ 0.08 | flagged above 0.08 m | CONVENTION | H |
| `depth_high` | fault | `hip_below_knee_m` < −0.03 | hip crease below the top of the knee | IPF | pose |
| `depth_borderline` | info | −0.03 ≤ `hip_below_knee_m` < 0.02 | hip crease below the top of the knee | IPF | pose |
| `depth` | good | `hip_below_knee_m` ≥ 0.02 | hip crease below the top of the knee | IPF | pose |
| `hips_shoot_up` | warn | `torso_tip_out_of_hole_deg` > 10 | flagged above 10° | CONVENTION | pose |
| `torso_forward` | info | `torso_minus_shin_deg` > 25 (back squat) or > 15 (front squat) | flagged above 25° / 15° | CONVENTION | pose |

Depth is judged from the hip and knee joint keypoints, not from the hip crease and the top of the knee
that the IPF rule names. That is why a band around parallel is reported as "too close to call".

A pose metric is left out for a rep when a joint it needs is hidden at the bottom (often the hip, behind
the plates), and the findings built on it are not produced.

### Set-level note

With three or more squat reps, a note is added to the report (not a finding):

```
Velocity loss across the set: N% (fastest rep X m/s, last Y m/s).
```

It is `100 × (fastest − last) / fastest`, using `mean_concentric_velocity_mps`.
