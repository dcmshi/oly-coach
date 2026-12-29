# TODO

Status on 29 December 2026. Longer-term plans are in the [README roadmap](README.md#roadmap).

Clips are described here, not named: footage and everything made from it stays out of the repo. The names
are in `runs/open_clips.md`, which is local only.

## Where things stand

- Tests, lint, type checks and CI pass on `main`.
- The default plate and bar detector is the second trained version (v2). Trained models are kept local.
- On 90 clips of one lifter, lift type and rep count are right in all 90.
- On 83 online clips with a known rep count, v2 gets 78 right. The first version got 63.

## Just done: picking the right person

The tracker could follow a spotter or a spectator who was nearer the camera than the lifter. It now also
looks at whose hands travel up and down and who has a plate within reach.

- [x] Code, five new tests and the section in `docs/how-it-works.md`
- [x] 36 online clips: same choice in 33. Hands at the bar's plate went from 0% to 93% of the checked frames
      in one clip and from 0% to 62% in another; over all 36 clips from 80.5% to 84.8%
- [x] 90 clips of one lifter, every fifth frame: same choice in 89. In the other one the lifter first walks
      past close to the camera. The saved scores say the old rule went wrong there because of the skipped
      frames, and the new rule kept the lifter. With every frame, both rules keep the lifter
- [x] Commit and push
- [ ] Run that one clip through the whole program (not done: the point above is worked out from saved data)
- [ ] Run two of the four online check clips again: the graphics driver timed out and they gave no result.
      The other two got the right rep count

## Next

- [ ] **Ignore plates stored on a rack.** This is what blocks the newest detector (v5). It finds more plates,
      but in 6 of the 90 clips the tracker then follows plates on a rack behind the lifter instead of the
      plate on the bar, and in 5 of those the scale goes wrong too. Plates that never move while the bar
      does should not be candidates
- [ ] Run v5 again after that, first on those 6 clips and then on all 90, and decide on the default

| detector | right rep count (of 83) | plates found | bar line found, angled view | false bar line, bar pointing at the camera |
|---|---|---|---|---|
| v2 (default) | 78 | 90% | 86% | 13% |
| v4 | 77 | 93% | 93% | 18% |
| v5 | 77 | 93% | 89% | 13% |

v4 and v5 differ only in the bar line. Both lose the same borderline rep.

- [ ] Cut and label 16 new sections of competition footage, as a test set rather than for training

## Known faults

- [ ] Back squat filmed so that the plate hides the lifter at the bottom: 0 of 5 reps found. The new choice
      of person does not help, because only the spotter can be seen
- [ ] One online clip where 1 of 2 reps is found
- [ ] One jerk set where somebody walks in front of the lifter

## Smaller things

- [ ] Make the 90 overlay videos again: they still show the old bar tracks
- [ ] Rebuild the saved viewer recordings with `--cloud` and `--height-cm`, and check the scale label and the
      point cloud in the browser
- [ ] Web UI: check it on a real phone and in the light theme
- [ ] Trunk lean from a 2D view is foreshortened when the camera is not side-on
- [ ] README: the known limits and roadmap item 1 still say there are no figures for the learned detector

## Needs the project owner

- [ ] Tape measure: height of the bar at lockout in the snatch and in the jerk, to check the scale
- [ ] Where a jerk ends. Suggestion: keep "bar at the top"
- [ ] Ask the SU-EMD authors for access to their squat and deadlift data (roadmap item 6)

## Decided

- Keep v2 as the default until stored plates are ignored
- Do not publish the trained models
- A missed lockout counts as a failed attempt; a second jerk counts as its own rep
- Feedback follows weightlifting, not powerlifting depth rules
