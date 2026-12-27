# Filming

The analysis depends on how the clip was filmed. This page lists what to do and why, with the reason
taken from the code.

## Checklist

| do this | why |
|---|---|
| Film from directly side-on | Horizontal bar travel and joint angles are measured in the image plane. They are only correct when the image plane is the plane the lift happens in. Up to 50° off, bar travel can be worked out from the two plates, less exactly. |
| Have something upright in the background (a rack, a door frame, a wall edge) | It tells how far the camera is rolled. Without it, a phone leaning by 2° moves the bar 4 cm forward or back over the height of a lift, and nothing shows it. |
| Put the camera at about hip height, level | The tracker expects the plate's long axis to be near vertical, and one scale is used for the whole bar path. A level camera at mid-height keeps both assumptions close to true. Within 5° of level, and with the camera no lower than the knees, the scale from `--height-cm` can also be read where you lift and not only where you stand. |
| Use a tripod or prop the phone. Do not move it | The camera is assumed to be fixed. Bar positions are compared in pixels across the clip, and the background model is a median over the clip. |
| Keep the whole lift in frame, with headroom above the bar overhead | Jerks and snatches can take the bar and plates out of the top of the picture. The bar path is clipped there, and the plate cannot be seen. The snatch/clean decision and the jerk check look at whether the wrists end above the head. |
| Keep both feet in frame | Ankles, heels and toes are used for standing height, the floor level, which way the lifter faces, and foot displacement. |
| Keep the head in frame while standing | Standing height in pixels is measured from ankles to the top of the head. |
| Use full-size 450 mm plates and keep the camera-side plate visible | The plate is the ruler. Its apparent size sets metres per pixel. |
| Include the start and the end | For lifts from the floor, a moment with the bar at rest on the platform and the hands on it. For squats and jerks, standing still before and after. |
| Make the lifter the largest person in frame | With several people in shot, the lifter is taken to be the person who is biggest in frame for longest. |

## Why each point matters

### Side-on

`kinematics.bar_kinematics` turns the bar's pixel track into metres. Vertical travel is pixels times
scale. Horizontal travel is pixels times scale, divided by the view aspect (the cosine of the angle
off side-on, see [below](#what-degrades-at-oblique-angles)) to undo foreshortening, after the camera's own tilt
has been taken out. [How it works](how-it-works.md#5-forward-and-backward-travel) has the geometry and how well it
does.

`kinematics.joint_angles` computes knee, hip, elbow and ankle angles and torso and shin lean from the 2D
keypoints of the camera-side limbs. These are angles as projected on the image. Side-on they match the
sagittal-plane angles. From any other direction they do not.

### Static camera

Nothing compensates for camera motion. A pan or a shake moves the bar track by the same amount and shows
up as bar movement. The background model in `trackers/barbell.background_model` is the median of 40
frames spread through the clip. It is used to tell the moving bar from plates stored on racks, and it is
only meaningful if the camera did not move.

### Whole lift and feet in frame

- `trackers/barbell.stature_px` measures standing height from the ankles to the head keypoint. It sets
  the expected plate size before any plate has been found.
- `segment.floor_levels` finds the bar height on the floor each time the hands are down at shin level
  (less than a fifth of standing height above the ankles). The bar only counts
  as on the floor while the hands are down there too.
- Squat reps are checked against the knees: a dip of the bar only counts if a knee is clearly bent at
  the bottom.
- Jerk reps are checked against the hands: at the shoulders when the dip starts, above the nose at the
  end.
- `kinematics.facing_direction` decides which way the lifter faces from toe-versus-heel position and
  nose-versus-hip position.
- The foot displacement metric uses the camera-side heel at lift-off and at the catch.
- The snatch/clean decision checks whether the camera-side wrist is above the nose at the end of the
  recovery.

### Full-size plates, visible

`kinematics.metres_per_pixel` takes the median plate radius over confident frames and assumes the
diameter is 450 mm. Every distance and speed in the report depends on that number.

- With smaller plates (technique plates, change plates only) every distance and speed is overstated.
- The tracker looks for a plate of roughly the size a 450 mm plate should have given the lifter's pixel
  height. A much smaller plate may not be found at all.
- If the plate is hidden (behind a rack, a person, or the lifter) for a moment, under about 0.3 s, the
  bar position is interpolated between the plate positions before and after. In a longer gap it follows
  the midpoint of the wrists, which is less precise (a few centimetres). The report adds a note when a
  plate was found in fewer than 70% of the frames inside the lifts, and marks the run `UNRELIABLE`
  below 30%.

The report has a sanity check: if the plate scale implies a lifter shorter than 1.45 m or taller than
2.05 m, a `Scale check` note is added.

### Headroom above the bar

In a jerk or a snatch the bar finishes at arm's length overhead, and the plates reach higher still. If
they leave the top of the picture, no plate can be detected there and the top of the lift is tracked
from the wrists alone.

`analysis.analyse` checks for this. If, inside a rep, the bar comes within three quarters of a plate
radius of the top edge of the frame, the report gets the note `The bar reached the top edge of the frame
during a lift ...`. Lockout and catch height are then not measured reliably. Move the camera back or
lower it until the plates stay in the picture with the bar overhead. Check with the tallest position of
the lift, not the start.

### Start and end of the clip

Rep detection looks for the bar at rest:

- Snatch, clean, clean & jerk: lift-off is the last frame the bar was near the floor and still. Start
  recording before the lifter pulls, and keep recording until they stand still with the bar.
- Squat: a rep runs from where the descent begins to where the ascent ends, so the lifter should stand
  still briefly before and after.
- Jerk or push press from the rack: the bar must start at the shoulders and end overhead and still. The whole clip is
  scanned, so walking the bar out of the rack first is fine.

## What degrades at oblique angles

The code estimates the camera angle in two ways and takes whichever says the view is more oblique:

- From the shape of the plate. A plate seen from the side is a circle. Seen from an angle it is an
  ellipse whose long axis is still the full diameter. The ratio of short to long axis is the cosine of
  the angle away from side-on.
- From the two plates, when both are tracked. Side-on, the far plate is hidden behind the near one. Off
  side-on they appear side by side, and the distance between them is the distance between the plates
  on the bar (taken as 1.36 m, `PLATE_SEPARATION_M`) times the sine of the angle. This is sturdier than
  the shape of a single plate.

When the resulting cosine (the view aspect) is below 0.85, about 32° or more off side-on, the report
says so in a note and the following changes apply.

### Horizontal bar checks are approximate, then withheld

| camera off side-on | forward and backward bar travel, and foot movement |
|---|---|
| up to 32° | judged as from the side |
| 32° to 50°, both plates followed | reported with a margin, 2 to 4 cm at 42°. Judged only where the value is past its threshold by more than that; otherwise the report says it is too close to call |
| 32° to 50°, one plate, or the plates hidden for more than 30% of the lift | left out |
| more than 50° | left out |

The findings concerned are marked "H" in [Metrics and findings](metrics.md#when-findings-are-removed-or-softened), which
also has the details. The type of bar path (`trajectory_type`) is only given up to 32°. Where findings are left
out, the metrics behind them (for example `rearward_sweep_m`, `net_horizontal_m`) are still listed in the metric
table. Do not rely on them.

For the oblique case, keep both plates in view through the whole lift: do not let a rack upright or another person
cover the edge of one.

Vertical bar metrics (heights, drops, speeds, timings) are still judged. The plate's long axis keeps its
true length at any angle, so the vertical scale holds.

### Body measurements need `--height-cm`

At an angle, the camera-side plate is closer to the lens than the lifter is. The plate scale is then too
small for the lifter's body, and body measurements in metres come out wrong. This affects:

- `foot_displacement_m`
- `hip_below_knee_m` (squat depth)
- the knee height used to decide when the bar has passed the knee
- the lifter height, and so `jerk_dip_depth_pct_stature`

Pass the lifter's real height:

```
uv run oly-coach analyze lift.mp4 --height-cm 175
```

Body measurements then use `height / standing height in pixels` as their scale. So do the bar's distances and speeds
when both plates were tracked (see [The scale](usage.md#the-scale)).

When both plates are visible and tracked (which happens off side-on), the scale is taken midway between
them, which is the scale at the lifter. The flag is still the more direct fix.

### Joint angles are approximate

Joint angles are computed in the image. At an angle they are distorted, and the code does not correct
them. Checks built on them (`early_arm_bend`, `hips_rise_early`, `press_out`, `hips_shoot_up`,
`torso_forward`) still run, so read them with caution on an oblique clip. Even side-on, markerless joint
angles differ from marker-based ones by roughly 10-15° in the snatch (Thiele et al. 2024), which is why
these checks use wide margins.
