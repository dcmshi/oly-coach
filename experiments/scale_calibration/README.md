# Does calibrating the camera per clip fix the metric scale?

**No, but one small part of it is now in the pipeline.** "Level, one scale" became `src/oly_coach/scale.py`, for
the reason in the last section. Nothing else here is used. The idea was that the phone looks up from a low
position, so one scale for the whole clip reads short overhead. On the footage tried, the phone is about
a metre up and within 4° of level. Correcting for the tilt it does have changes the result by 1% or less.

Two things did come out of it:

- Most of the scatter of the height scale between days has a simpler cause. The lifter's height in pixels
  is read where they stand and wait, which can be 5% nearer to or farther from the camera than where they lift.
- The 3 to 5% that is still missing overhead may be the check and not the scale. A tape measure would
  settle it (last section).

## The footage

90 clips on 7 days (A to G), one lifter of known height, phone upright at 1080x1920, 30 fps, about 40°
off side-on. 42 clips hold 84 lifts from the floor to overhead: 70 snatches on days A, B, E and F, and 14
clean and jerks on days A and E. The camera is in front of the lifter in the snatch clips looked at from
days A and B, and behind in those from E and F.

## Method

`room.py` finds the camera's tilt without the lifter or the plates. It takes the median image of the clip,
finds straight lines, and looks for the pitch and roll that make the near-vertical ones meet at one
vanishing point. A gym is mostly laid out square, so the focal length that lets the most line length
follow three square axes is the right one.

`geometry.py` turns a pixel into a ray with an upward slope `s` per metre of level distance. A point at
level distance `d` is then at height `c + s·d`, with `c` the camera's height. The ankles and the top of the
head of someone standing are two known heights at one distance, which gives `c`. From then on the ankles
alone give `d` in every frame, also when the lifter has moved. This replaces the fit of pitch, distance and
height all at once, which is badly conditioned (see below).

`evaluate.py` compares the variants:

| Variant | What it uses |
|---|---|
| plate | the pipeline's default: one scale from the plate's size |
| height | the pipeline with `--height-cm`: one scale from the standing height in pixels |
| height, at the lift | the same, read inside each rep (85th percentile) |
| height, at lockout | the same, read in the frames where the bar is held overhead |
| room, at the ankles | tilt from the room, `c` from the lifter's height, distance from the ankles |
| room, mid-foot | the same with the distance of the middle of the foot |
| taken as level | as "room, at the ankles" with pitch and roll set to zero |
| level, one scale | one scale per clip: the height scale moved from where the lifter stands to where they lift |
| fitted tilt | pitch, `c` and `d` fitted to ankles, head, bar on the floor and plate size, no room lines |
| fitted tilt, both radii | the same, also using the plate's size overhead |
| bar as a ruler | the distance between the two plate stacks on a level bar; no lifter height, no plate size |

## Is the camera tilted?

| Day | Clips | Pitch (+ = up) | Roll | Camera height | Lifter's distance |
|---|---|---|---|---|---|
| A | 12 | -2.6° | 3.0° | 0.96 m | 2.96 m |
| B | 14 | -2.6° | 1.7° | 1.04 m | 3.05 m |
| C | 20 | +0.2° | 0.7° | 1.07 m | 3.44 m |
| D | 8 | -0.1° | 0.9° | 1.07 m | 3.03 m |
| E | 17 | -2.2° | 0.7° | 1.13 m | 2.88 m |
| F | 7 | +1.3° | 0.5° | 0.95 m | 2.77 m |
| G | 12 | -3.1° | 0.9° | 1.17 m | 2.80 m |

Medians. Within a day the quartiles of the camera height span 2 cm or less. The focal length came out at
1650 or 1700 px in the clips, each fitted on its own.

A second sign that needs no fit: with the tilt first supposed (about 15° up), a plate would look 15%
smaller overhead than on the floor. In the clips where both can be measured the far plate changes by less than
5% in all but one, more often growing than shrinking, and the near one is between 10% smaller and 12% larger.

**Fitting the tilt from the lifter and the plates alone gives a confident wrong answer.** It says 12 to 16°
up from a camera 0.1 to 0.35 m off the floor, and it scores well on reach (0.98). The room's lines, and a
look at the picture, rule that out. The fit uses the tilt to absorb a few percent of error in the plate's
size. Adding the plate's size overhead swings it to -19° on one day and +16° on another.

## Reach

Travel from the floor to overhead as measured, over what the lifter's height allows (`testbed/check_scale.py`).

| Variant | Snatch, median (quartiles) | sd of clips | Days A, B, E, F | Clean and jerk | sd of clips |
|---|---|---|---|---|---|
| plate | 0.87 (0.86-0.88) | 0.017 | 0.86, 0.88, 0.87, 0.88 | 0.88 (0.87-0.90) | 0.014 |
| height | 0.95 (0.94-1.01) | 0.042 | 1.01, 1.03, 0.93, 0.95 | 0.94 (0.94-0.95) | 0.016 |
| height, at the lift | 0.99 (0.98-1.00) | 0.012 | 1.00, 0.99, 0.98, 0.99 | 0.96 (0.95-0.97) | 0.087 |
| height, at lockout | 0.98 (0.97-0.99) | 0.017 | 0.95, 0.98, 0.97, 1.00 | 0.99 (0.98-1.00) | 0.014 |
| room, at the ankles | 0.96 (0.95-0.98) | 0.021 | 0.96, 0.99, 0.95, 0.98 | 0.96 (0.95-0.98) | 0.020 |
| room, mid-foot | 0.96 (0.95-0.97) | 0.023 | 0.94, 0.97, 0.96, 1.00 | 0.95 (0.95-0.96) | 0.010 |
| taken as level | 0.96 (0.95-0.98) | 0.015 | 0.96, 0.99, 0.95, 0.97 | 0.97 (0.96-0.99) | 0.021 |
| level, one scale | 0.97 (0.95-0.98) | 0.016 | 0.95, 0.98, 0.96, 0.98 | 0.95 (0.94-0.96) | 0.021 |
| fitted tilt | 0.98 (0.96-1.01) | 0.027 | 1.00, 1.01, 0.95, 1.00 | 0.97 (0.91-0.98) | 0.038 |
| fitted tilt, both radii | 0.96 (0.95-0.98) | 0.021 | 0.96, 0.97, 0.95, 0.99 | 0.93 (0.92-0.95) | 0.019 |
| bar as a ruler | 0.90 (0.88-0.92), n=11 | 0.033 | 0.89, 0.87, 0.92 (A, E, F) | 0.89 (0.87-0.91), n=9 | 0.023 |

How to read it:

- **The best scores are not to be believed.** "At the lift" reads 0.99, but on day A its 85th percentile falls
  on frames 4% short of standing height. Read where the lifter is upright at lockout, day A gives 0.95. In
  the clean and jerk it is the lockout reading that is off: the knees read 165 to 171° there, so the lifter
  is not at full height yet. A height read too short pushes reach towards 1.00.
- **No variant's median on the snatch is reliably different from the present height scale.** Resampling clips,
  the 95% interval of the change includes zero for all of them except the plate scale.
- **The scatter is a real difference.** For "level, one scale" the spread between snatch clips falls by 0.026
  (95% interval 0.019 to 0.032). In the clean and jerk it does not change measurably.
- Choosing among this many variants by one score favours luck, so the reasons above count for more than the
  second decimal.

### Why the height scale scatters

Snatching, the lifter was 5% nearer the camera than where they stood upright on days A and B, and 3%
farther on days E and F. With the camera in front, stepping back from the bar takes them away from it;
with the camera behind, towards it. That is the pattern in the reach column (1.01 and 1.03 against 0.93
and 0.95). In squats, jerks from the rack and push presses the difference is under 1%.

## Checks that do not use arm length

- **Head height** comes out right by construction, so it says nothing.
- **Bar at rest on the floor** (should be 0.225 m): 0.235 (0.182-0.248) at the ankles, 0.220 (0.202-0.230)
  at mid-foot. The bar is over the mid-foot, not the ankles, which is most of the spread in the first.
- **Bar on the shoulders**, over the lifter's height: 0.88 back squat, 0.85 front squat, 0.86 jerk. Plausible.
- **Camera height without the lifter.** From the plates' size on the floor it is 5 to 9 cm lower than from
  the lifter's height, and from the bar as a ruler between 7 cm lower and 3 cm higher. So lengths taken from
  the bar and plates are on the whole a few percent shorter than those from the lifter, and that is not
  explained. In the crops looked at, the detector's boxes were mostly 1 to 4% taller than the plate (one was
  3.5% short), and the head keypoint sat 1.5 to 3.5 cm under the top of the hair. Both have the right sign.
- **Dropped bars** decide nothing: 8 to 13 falls a variant, scattered from under 0.2 to 1.5 g whatever the scale.

## Focal length

A 26 mm equivalent lens is about 1390 to 1440 px here (by width or by diagonal). The room says 1650, about 31
mm, which fits a main camera cropped by video stabilisation. The depth model's horizontal focal length agrees
(1540 to 1690 px); its vertical one is 20% longer, which cannot be right for square pixels.

With the focal length 15% shorter or longer, every variant that uses the lifter's height stays within 0.01
on reach: the distance scales with the focal length and cancels it. Only "bar as a ruler" depends on it
(0.97 and 0.84 on the snatch), as do the distances in metres.

Roll does not matter: it is under 4°, and "taken as level" ignores it.

## A manual calibration instead

- One measurement per day, taken where the lifter lifts and with the phone left alone, does as well as a fit
  per clip. Using the scale of the day's first clip for all of them gives 0.97, sd 0.014 (snatch) and 0.95, sd
  0.016 (clean and jerk).
- The length has to be **at the lifter's distance**. At 2.9 m each 10 cm nearer or farther is 3.4% of scale, so
  an upright of a rack standing a metre behind the lifter would be a third out.

## What it does to the numbers

| Median peak bar speed, m/s | plate | height | level, one scale | room, at the ankles |
|---|---|---|---|---|
| Snatch | 2.42 | 2.65 | 2.66 | 2.66 |
| Clean and jerk (first drive of each rep) | 1.92 | 2.04 | 2.06 | 2.06 |
| Clean | 2.04 | 2.13 | 2.12 | 2.10 |
| Jerk | 1.70 | 1.69 | 1.74 | 1.72 |
| Push press | 1.75 | 1.75 | 1.79 | 1.78 |
| Back squat | 1.04 | 0.97 | 0.98 | 0.99 |
| Front squat | 1.03 | 1.00 | 1.02 | 1.02 |

The medians hide the days. In the snatch, "level, one scale" moves days A, B, E and F from 3.16, 3.15, 2.28
and 2.64 to 2.98, 3.01, 2.34 and 2.74 m/s. That matters to anyone comparing one session with another.

## What to do next

1. **Measure the bar overhead with a tape**, from the floor to its centre, in a snatch and a jerk lockout.
   The reach factors (1.13 and 1.23 of standing height) are good to about 3%, and the error left is 3 to 5%.
   The best estimates here put the bar at about 1.10 and 1.18 of standing height, which a slightly shorter arm
   or a wider grip would explain. Until this is known, tuning the scale towards 1.00 is tuning to a guess.
2. **"Level, one scale" has been adopted** as a small change to the height scale. It needs no focal length, no room
   lines and no new input: multiply the standing height in pixels by how far the ankles are below the middle
   of the picture during the lifts, over the same while standing. Its gain is in scatter only, on snatches from
   four camera positions, and the median did not move. The pipeline's version takes the 90th percentile of the upright
   frames and not their median, as the height scale itself does. So where nobody moves nothing changes, and the results
   differ from the column here by 1.4% at most.

## Rerunning it

```
uv run python experiments/scale_calibration/calibrate_rooms.py <videos> <runs>
uv run python experiments/scale_calibration/evaluate.py <runs> --height-cm 175
uv run python experiments/scale_calibration/evaluate.py <runs> --height-cm 175 --focal 0.85
```

`<runs>` is the output folder of a batch and `<videos>` the folder it was made from. The scripts only read
them, and write to `out/`, which is git-ignored. `evaluate.py` takes the focal length found here, 1650 px, as
its starting point.
