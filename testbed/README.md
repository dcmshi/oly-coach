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
  `clean_and_jerk`, `jerk`, `back_squat`, `front_squat`, or `null` to leave the clip out of the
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
