# Test bed: scoring oly-coach on real footage

The unit tests in `tests/` run on synthetic bar paths and drawn plates. They show the maths is
right; they cannot show that the tracker copes with your gym, your camera angle and your lighting.
This folder is for that: a list of real clips with what a human saw in each (which lift, how many
reps), a script that runs the whole pipeline over them, and a scorecard to compare from one change
to the next.

It is **not** part of `pytest` and **not** run in CI: it needs footage that is not in the
repository, the pose model, and realistically a GPU.

## Keep your footage out of git

A real manifest holds paths on your disk and the outputs hold frames of you. Neither belongs in a
public repository. Only these files are meant to be committed:

    testbed/README.md
    testbed/manifest.example.json
    testbed/run.py
    testbed/make_manifest.py

`.gitignore` must contain:

    testbed/manifest.json
    testbed/manifest.*.json
    !testbed/manifest.example.json
    testbed/out/

Check with `git status --short testbed` before committing: `manifest.json` and `out/` must not
appear.

## 1. Make a manifest

    uv run python testbed/make_manifest.py "path/to/videos"

This scans the folder (recursively) and writes `testbed/manifest.json`, one entry per video:

```json
{ "video": "path/to/videos/snatch set 3 @ 135lbs.mp4", "lift": "snatch", "reps": null, "notes": "" }
```

- `lift` is guessed from the file name (`oly_coach.meta.parse_name`). **Check it.** It is `null`
  when the name says nothing (camera file names) or names an exercise with no analysis yet (pulls,
  extensions, presses); the entry's `notes` says which. Valid values: `snatch`, `clean`,
  `clean_and_jerk`, `jerk`, `push_press`, `back_squat`, `front_squat`, or `null` to leave the clip out of the
  lift-type score.
- `reps` is left `null`. **Watch the clip and fill it in.** Count completed reps of the lift, the way
  you would in a training log; a missed attempt that left the floor is your call, but say so in
  `notes` and be consistent. `null` leaves the clip out of the rep score.
- `notes` is free text, copied into the scorecard. Camera angle, misses and anything odd about the
  clip are worth writing down: they are what explains a wrong answer later.
- `height_cm` (optional) is the lifter's height, used as `--height-cm` for that clip.

Relative `video` paths are relative to the manifest file. Running `make_manifest.py` again keeps
every entry already in the file and only adds clips that are new, so it is safe after filming more.
Options: `--out`, `--match TEXT`, `--relative`.

`manifest.example.json` shows the format.

## 2. Run it

    uv run python testbed/run.py

| option | |
|---|---|
| `--manifest PATH` | default `testbed/manifest.json` |
| `--out DIR` | default `testbed/out` |
| `--limit N` | only the first N clips |
| `--match TEXT` | only clips whose path contains TEXT |
| `--retrack` | ignore cached tracks and track every clip again |
| `--device`, `--pose-model`, `--height-cm`, `--classical` | passed to `oly-coach analyze` |
| `--video` | also render `overlay.mp4` for each clip tracked (slower; useful for the ones that fail) |
| `--no-pose` | bar only, no pose model. For smoke-testing the script; scores are much worse without pose |

For each clip:

1. **Track.** `oly-coach analyze --no-video` is called on it (the same code path as the CLI), which
   leaves `tracks.npz`, `analysis.json`, `report.md` and `bar_path.png` under
   `out/clips/<name>-<hash>/`. If `tracks.npz` is already there the clip is not tracked again, so
   after the first run a full pass takes seconds. Use `--retrack` after changing a tracker.
2. **Classify.** The lift is detected from the tracks alone. The file name is deliberately not
   used here, although the CLI would use it, because the point is to test the classifier.
3. **Count reps**, analysing the clip as the lift the manifest gives. A clip whose lift was
   detected wrongly is therefore not also charged with a wrong rep count; the `blind` column shows
   the count under the detected lift.
4. **Record** the fraction of frames where a plate was actually detected (over the clip, and
   inside the reps), whether the report was flagged `UNRELIABLE`, whether the camera was oblique,
   and how long tracking and analysis took.

A clip that crashes or whose file is missing is recorded (with the traceback in
`out/clips/.../error.log`) and the run carries on.

## 3. Read the scorecard

`out/scorecard.md` (for people) and `out/scorecard.json` (for diffing and scripts):

- **Lift type accuracy**: correct / clips with an expected lift.
- **Rep count exact match**: clips with exactly the expected count / clips with an expected count.
- **Mean absolute rep error**: over clips that ran and have an expected count.
- Per-lift breakdown, the lift-type confusions, and one row per clip.

A clip that failed or is missing counts as a miss in the first two, so a crash can never make the
numbers look better.

To compare two versions of the code, keep the old `scorecard.json`, run again (`--retrack` if a
tracker changed, otherwise the cache is fine) and diff the two. Per-clip rows are keyed by `video`.

When a clip is wrong, look in its folder: `report.md` and `bar_path.png` show what the pipeline
thought happened, `run.log` is what the CLI printed, and `--video --retrack --match <name>` adds
the overlay.

## What the numbers do not tell you

- Lift type and rep count are the only things scored. Nothing here checks that the bar path is in
  the right place to the centimetre, or that a finding ("caught forward") is true. That needs
  ground truth this folder does not have.
- The expected values are yours. An inconsistent convention for missed lifts shows up as rep
  errors.
- Pulls, extensions and presses have no analysis yet; give them `"lift": null` and they are only
  checked for not crashing.

## Joint angles against motion capture

`validate_body3d.py` checks the joint angles, both the image-plane ones and the `--body3d` pass,
against marker motion capture. It uses the squats in REHAB24-6 (Zenodo record 13305826, CC BY-NC
4.0, about 3.2 GB for the two archives needed), which were filmed by two cameras while a mocap
system tracked the same people:

```
uv run python testbed/validate_body3d.py data/validation/rehab24-6 --out runs/validate_body3d --reps 3
```

The folder must hold `videos.zip`, `3d_joints.zip` and `Segmentation.csv` from the record. It
needs the 3D environment (`tools/body3d/README.md`). Pose tracks and 3D joints are cached under
`--out`, so a rerun after changing the angle code only recomputes the table (`validation.md`,
`validation.json`). `--reps` limits the squats taken per recording and view; all of them is about
30,000 frames through the 3D model per camera.

The squats are unloaded and the cameras are in the corners of a room, so this says nothing about
a bar hiding the body or about Olympic lifts.

## Rep counts against what a person saw

`check_truth.py` scores a folder of runs against a truth file written by someone who went through
the keyframe sheets (the same file `compare_reviewers.py` uses):

```
uv run python testbed/check_truth.py runs/session --truth testbed/review_truth.json
```

It prints how many clips have the right lift and the right number of reps, the lifts not found
and the extra reps by lift type, and one line per clip that is off. The number of lifts in a clip
is taken as the reps marked real plus the ones marked missed, so the file keeps its value after
the analysis changes. Rerun it after any change to tracking or segmentation.

## Two runs of the same clips

`compare_runs.py` compares two folders of runs of the same clips, such as one made with each of two
plate detectors, or before and after a change to the tracker:

```
uv run python testbed/compare_runs.py runs/before runs/after
```

It prints the clips whose lift type, rep count or scale source differ, how far events and peak
speeds moved in the reps both runs found, the findings only one side has, and the reps that changed
most. It does not say which side is right: look those reps up on the keyframe sheets. `--json`
writes every rep's changes to a file.

## Choosing the review model

`--review` asks a vision model to check a keyframe sheet. To choose the model you need sheets whose
true answer is known, some of them wrong. `review_bench.py` makes them from finished runs that are
right (check that with `check_truth.py` first): for each clip it picks, the correct sheet and one or
two with a planted error.

```
uv run python testbed/review_bench.py runs/session --videos path/to/session --out runs/review_bench
uv run python testbed/compare_reviewers.py runs/review_bench --truth runs/review_bench/truth.json \
    --models anthropic/claude-sonnet-5.6 google/gemini-4-neon --limit 10 --budget 8 --parallel 4
```

| variant | what is wrong on the sheet |
|---|---|
| `correct` | nothing; an objection is a false alarm |
| `missed` | one real rep taken out |
| `invented` | a rep added where nothing is lifted: walking, setting up, an empty platform |
| `wrong_lift` | another lift type declared (a front squat called a back squat, a push press a jerk) |
| `shifted` | one rep with its events squeezed into its first part, so the catch shows the bar at the hips |

- **Look at the sheets before you use them.** Leave out with `--drop` what a careful person could not
  judge, and "correct" clips whose events are off. The same arguments always give the same sheets.
- Clip ids are neutral. `sources.json` in the output says which run each one is, and is not sent.
- Keep the output out of git: it holds frames of you.
- `compare_reviewers.py` **sends the sheets to OpenRouter** and costs money. Start with `--limit 10`
  to see what a model costs per sheet. `--budget` stops asking when the saved answers have cost that
  many dollars. Answers are saved, so a rerun only asks for what is missing.
- `--label NAME` keeps a second set of answers, for comparing two versions of the prompt.
- `--fresh-from OLD/sources.json` (on `review_bench.py`) builds a benchmark from clips the old one did not
  use. After changing the prompt to fix mistakes seen on one set, check it on another.

The first table is about whole sheets; the second says how often each kind of planted error was named
(the right rep, or the right question), and what the false alarms were about. "Any but events" leaves
out complaints about event frames alone, which is the question people disagree on most.

## What the bar's shaft adds

For runs tracked with a plate model that has a shaft map
(see [Training the plate detector](../docs/training-plate-detector.md#the-bars-shaft)):

```
uv run python testbed/check_shaft.py runs/session
```

It hides the plates for one second in every three, as if the detector had missed them, and places
the bar there from the wrists alone and from the wrists plus the shaft line. Both are compared with
where the plates put the bar. It prints the height error of each in plate radii, and how often a
shaft line was found, over all frames and over those with no plate detected.

## The metric scale against gravity and the lifter's height

Distances and speeds come from the plate's size in the image, or from the lifter's height
([The scale](../docs/usage.md#the-scale)). `check_scale.py` tests the scale of a run against things it was not made from:

```
uv run python testbed/check_scale.py runs/session --height-cm 175
```

- **Gravity.** A bar let go from overhead falls at 9.81 m/s². The fall is fitted in pixels and
  converted with the run's scale, so 1.10 g means the bar track reads 10% too large. A bar that is
  lowered under control reads less than 1 g, so only the largest values count, and they can show
  a scale that is too large but not prove one that is too small. At 30 frames a second few drops
  are long enough to fit.
- **Height.** The lifter's standing height in pixels times the run's scale, over their height in
  shoes. A ratio below 1 means the plate that set the scale is nearer the camera than the lifter is.

- **Reach.** In a snatch or a clean and jerk the bar travels from the floor to arm's length overhead,
  and how high that is follows from the lifter's height. The travel the run measured is divided by
  what the height allows. This needs no keypoint to be right, only the bar track and the scale, so it
  is the check to trust most. The reach factors are rough, good to about 3%.

`--clips` adds one line per clip. Rerun it after any change to how the bar's scale is set.

### Against a tape measure

The reach factors are a guess about the lifter's arms. A tape measure is not. Measure once how high **you** hold the
bar, and pass it:

```
uv run python testbed/check_scale.py runs/session --height-cm 175 --snatch-lockout-cm 196.5 --jerk-lockout-cm 211
```

**What to measure:** the height of the bar's centre above the floor while you stand still at lockout, in centimetres.
It takes someone to hold the tape, and a minute:

1. Your usual lifting shoes, on the platform where you lift. An empty bar or light plates will do.
2. **Snatch:** your snatch grip, bar overhead, standing all the way up: knees and elbows locked, feet together as after
   a recovery. Stand still for a few seconds.
3. The other person stands the tape upright beside **one end of the bar** and reads the height of **the centre of the
   round end face of the sleeve**. Not the top of the bar and not the grip: the end is on the line the plates turn about,
   which is what the video follows. (Measured to the underside of the shaft instead, add half its thickness, 1.4 cm.)
4. Read **the other end** too and take the mean. The bar is rarely quite level, and the video follows its middle.
5. **From the surface the plates lie on.** If you stand on wood and the plates on rubber of another height, measure from
   the rubber: in the video the bar's height counts from where the plates rested.
6. **Jerk:** the same with your jerk grip and the feet brought back together, not in the split.
7. Do each twice. They should agree within 1 cm, which is 0.6% of scale.

On your own: lock out an empty bar with one end right beside a rack upright or a wall with a strip of tape on it, mark
the height of the end's centre, put the bar down and measure the mark.

**What is compared:** in the video, the bar's centre held still at lockout minus its centre lying on the floor before
the lift, in pixels, times the scale, plus 22.5 cm. The last part is how high the centre of a bar is that lies on
450 mm plates, so this only holds for lifts that start on full-size plates (snatch, clean and jerk). It is worked out
with each scale the run knows: `plate`, `height` (read where you stand) and `height_at_lift` (moved to where you lift).

- **ratio** is the height in the video over the tape's, **error** the difference in cm. The 22.5 cm are known and not measured, so
  the ratio flatters the scale. **scale off by** is the error over the travel alone: how far off speeds and distances are.
- Lockout is read as the highest 0.3 s in which the bar stays within 2 cm, from the end of the rep to 2 s after it. The rep's
  own last event is where the bar first stops, which is often before the lifter is at full height: on the clips tried
  the bar was a median of 2 cm higher shortly after (2 cm in snatches, 1 cm in jerks).
- That is only taken while the feet are within 3% of the distance the lifts are done at. A step towards the
  camera with the bar overhead lifts it in the picture, by several centimetres. A rep that has no such hold is left out, and the
  count says how many were used.
- Failed attempts do not count. The reach check still reads the rep's last event, so part of what it says is missing is
  the lifter not being all the way up yet.

If `height_at_lift` is off by the same percentage in both lifts, the scale is off. If the two disagree, look at
the clips (one line for each) before believing either.
