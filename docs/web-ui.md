# Web UI

A page for analysing clips and looking through the results: every clip of a session on one sheet, and
for each clip the video, the bar's path from the side, its height and speed, a 3D figure if there is one, and
the coaching, all following one timeline.

```
uv run oly-coach serve --open                                  # the runs/ folder; drop videos on the page to analyse them
uv run oly-coach serve runs/<folder> --videos path/to/session  # a session: its results, and the clips still to do
```

| flag | default | meaning |
|---|---|---|
| `folder` (positional) | `runs` | A folder of runs, as `batch` writes it, or a single run folder. |
| `--videos` | none | A folder of clips, laid out like the runs. Those without a run can be analysed from the page, and runs that do not record their video are matched to it (see [Finding the video](#finding-the-video)). |
| `--port` | first free from 8421 | Port on 127.0.0.1. |
| `--open` | off | Open the page in the default browser. |

It serves until you press Ctrl+C, which also ends an analysis that is running. Everything stays on this
machine: the server answers only to 127.0.0.1 and to its own page, needs nothing beyond what `oly-coach`
already installs, and the page is forbidden from loading anything from elsewhere.

## Analysing a clip

Drop one or more videos anywhere on the page, or press `Analyse a video` to choose files or pick clips from
the `--videos` folder that have no results yet. Those are also listed at the end of their day, with a
button to analyse them.

Under `What it shows` you can say what the video is: exercise, load, set, date, session, tags, notes. All
of it is optional and can be changed later (see [What a clip shows](#what-a-clip-shows)). What the file
name says is filled in already. If you name an exercise there and leave `Lift` as it is, the name decides
the lift, as a file name would.

| option | default | meaning | time it adds |
|---|---|---|---|
| Lift | from its name, or worked out | As `--lift` | none |
| Height | what you gave last, in this browser | As `--height-cm`. Worth giving: see [The scale](usage.md#the-scale) | none |
| 3D body model | off | As `--body3d`. Greyed out until its [environment](usage.md#3d-body-pass) is installed | a few minutes per clip |
| Fill plate gaps | off | As `--fill-gaps`. Greyed out until its [environment](usage.md#plate-gap-filling) is installed | a few minutes per clip |

Expect a few minutes per clip. Following the lifter and the bar took about 3 minutes for a 51-second phone
clip on an AMD RX 7900 XT; on a CPU it takes much longer. Copying the file and writing the report are
quick.

- Clips are analysed one at a time, in the order they were added. The sessions page shows which step each
  one is at and how far along; from a clip's page the same is in the bar at the top.
- The list is kept by the server, so reloading or closing the page changes nothing. Stopping the server
  empties it.
- When the last one finishes, and it was started from this page, its results open. If you are looking at
  another clip by then, a link appears instead.
- `Cancel` ends an analysis at once. A failed one says why and shows the last lines of its output.
  `Try again` starts it with the same options, and reuses the tracking if that part had finished.
- A crash inside a native library ends that analysis, not the server. It is tried once more by itself.
- If an optional pass could not run, the analysis finishes without it and the list says so.

Dropped files are copied to `uploads/` in the folder of runs, and their results go to a run folder named
after the file. A name that is taken gets `(2)`. Clips from the `--videos` folder are read where they are,
and their results go where `batch` would put them. It takes `.mp4`, `.mov`, `.webm`, `.mkv` and `.avi` files of
up to 4 GB.

**Again.** `Analyse again` on a clip's page runs it once more with another lift, your height or an extra
pass. The tracking from last time is used, so it takes seconds, unless the pass was not run before or the
plate model has changed since. It needs the video to be found. What you have typed about the clip stays.
Files made by the earlier analysis only, such as the annotated video, are marked as such.

## Sessions

Laid out like a result sheet: a section per session, a row per exercise, a tile per set.

| on a tile | meaning |
|---|---|
| Large text | Load. Without one, the set, and without that, the time of day it was filmed |
| Bars | Peak bar speed of each rep. Bars in a row share a scale |
| Light under a bar | Empty: nothing flagged. Half amber: a warning. Full red: a fault. Red cross: a failed attempt, which is not counted as a rep. Dash: not judged, because the bar was hardly seen |
| Number, bottom left | The fastest rep's peak bar speed in m/s |
| Text, bottom right | The most serious flag, and how many others. Red if it is a fault |
| Rounded labels | Tags |
| Pen | Edit what is said about the clip. In plain sight on a clip nothing is known about, otherwise when you point at it |

Folders and file names help but are not needed. A clip goes under

1. the session it was given on the page, else
2. the folder it is in, such as `block 1/week 4 day 1`, else
3. the date it was recorded.

`Group by` changes that to date, lift or tag. `Order` puts the newest or the oldest first, `Show` narrows
everything to a folder, and pressing a tag shows only the clips that have it. While a tag is pressed,
`Rename` beside the tags gives it another name on every clip that has it, including clips that are still to
be analysed. If the new name is in use already the two become one tag, and the dialog says so beforehand. Sets are in the order they
were filmed when their videos say so, otherwise by set number and load.

Choose a lift to see only that one, with a chart of any of its metrics set by set (peak bar speed to
begin with). The metrics of the bar's path are among them, with the margin they are good to; sets filmed from
where the path cannot be told are left empty. Under `The whole set` is how much the reps of a set differ from
each other, which has one dot per set. Clips without results are listed at the end of their section with the reason.

**Several at once.** Press `Choose clips`, then the clips, or all of a section. A bar at the bottom adds a tag
to them, removes one they share, puts them in a session, or gives them a load, a date, or both: whichever of
the two is filled in. It does not clear a load or a date; that is done on each clip.

## What a clip shows

Most videos are called whatever the phone called them. Everything a folder or file name could have said
can be typed instead, on the clip's page (press any part of the two lines at the top), with the pen on its
tile, or before it is analysed. It is saved at once, and `Undo` or Ctrl+Z takes the last change back.

**Undo.** The last 20 changes can be taken back, the newest first: press `Undo` on the line that reports a
change, then `Undo the one before`, or keep pressing Ctrl+Z, which also works after the line has gone and
after the page was reloaded. A change to several clips, or a renamed tag, is one step. The server remembers
the steps, not the page, so stopping it forgets them.

| field | without it |
|---|---|
| Exercise | From the file name, else the lift the analysis recognised |
| Load, set | From the file name |
| Date | When the video was recorded, as the file itself or the phone's name for it says. If neither does, the file's own date, marked as such, which copying may have changed |
| Session | The folder. Naming a folder's day puts a clip from elsewhere in with it |
| Tags, notes | None |

It is kept as `meta.json` in the run folder, holding only what was typed:

```json
{"exercise": "pause snatch", "load": {"value": 60, "unit": "kg"}, "set": 2, "date": "2025-10-17",
 "session": "Friday", "notes": "Third one felt slow.", "tags": ["belt"]}
```

`null` for the load, set or session means none, whatever the names say. The analysis does not read this file, and
`analyze` and `batch` leave it alone.

**Correcting the lift.** If the analysis took a snatch for a clean, name the exercise or choose the lift. The
reps and numbers stay those of a clean, and the page says so until you press `Analyse again as a snatch`.

## A clip

At the top is what the clip shows, all of which can be changed there.

**Video.** The skeleton, the bar's position, the barbell and the current rep's bar path are drawn on
it, and each can be switched off. The bar path is thicker where the bar was faster; the thin part is
what is still to come. Click the video to play or pause.

**Bar position.** Three colours, in the video, the figure and the height chart:

| colour | shape | meaning |
|---|---|---|
| green | disc, solid line | A plate was seen in this frame |
| blue | ring, solid line | Put on the bar's shaft |
| magenta | broken ring, dotted line | Carried by the hands |

On `keyframes.jpg`, `overlay.mp4` and in the Rerun viewer the third one is amber. Here amber means a warning.

**Beside the video** is one of these, chosen with the buttons at its top left. The page opens on the body model if
there is one, else on the bar path if there is one, and after that on whatever you chose last. The button at the top right (or B)
makes it larger, in the place of the charts.

| view | when | what it is |
|---|---|---|
| Bar path | The clip has reps | The bar from the side, to scale: [see below](#the-bar-path) |
| Body model | The run has `body3d.npz` (`--body3d`) | A 3D figure estimated from the one camera, during lifts only. `Side` turns it square to the bar, whatever angle the clip was filmed from. The bar is drawn through the wrists, not measured |
| Flat sketch | The run has no body model | The 2D tracking stood upright, with the bar as the camera saw it. It has no depth |
| Point cloud | The run has `scene.rrd` (`--cloud`) | The room and the lifter, thinned from the viewer recording. For looking, not measuring: see [the viewer](usage.md#scenerrd-the-viewer), also for recordings that look squashed |

The last three can be turned: drag, scroll to zoom, double-click to reset.

**Timeline.** The strip is the whole clip with its reps. The charts below show the current rep, or the
whole clip. Click or drag anywhere on them to go there; click an event's name to go to that frame. The
speeds and heights are the ones the report was computed from.

**Coaching.** Notes that limit what to believe come first: on red if the numbers cannot be trusted, on
amber if some of them may be off, and on grey for the camera angle, which concerns nearly every clip. Then the reps, and with
three or more of a kind how alike their bar paths are; the findings for the rep under the cursor (most serious
first, each with its reference and source); and every metric for all reps side by side. A finding that starts
with `Too close to call` is not a warning: the value is nearer to its limit than can be measured from that
camera angle. A vision model's check is shown if there is one. Whether distances and speeds
were scaled from the plate or from the lifter's height, where that height was read, and by how much they differ, is with the
scale warning if there is one, and otherwise under `About this clip`.

### The bar path

How far forward or back the bar went (across) against its height (up), on the same scale both ways, in
centimetres. The vertical line goes through where the bar started. Forward is the way the lifter faces in the
video.

| drawn as | meaning |
|---|---|
| Thick line | The bar is being driven up |
| Thin line in the same colour | It is still rising after its peak speed |
| Dotted line | It is coming down |
| Thin grey line | The lifter is standing up with it |
| Shaded band | How far off the path can be, as the analysis states it: two standard errors, wider overhead |
| Faint grey lines | The other reps, moved to start at the same point |
| Horizontal lines | The furthest forward and the furthest back it went before the catch, or in the whole of a squat |
| Filled dot | Where it was caught, turned (squat) or finished (push press) |

- The ring is the bar now. Pointing at the charts shows that moment on the path, and the other way round. Press
  the path to go there, or drag along it.
- A clean and jerk is two paths, each from its own start. They are drawn side by side when the panel is large
  enough, and otherwise the one under the cursor is.
- If the clip was filmed from where forward and backward cannot be told, there is no path, and the panel says
  why. The metrics that depend on it are left out of the table too; `report.md` still lists them.
- Runs made before paths were kept have none until they are analysed again.

What the margin and the reasons rest on is in [Metrics](metrics.md) and [How it works](how-it-works.md#what-is-reported).

### Keys

| key | does |
|---|---|
| Space | Play or pause |
| ← → | One frame back or forward; ten with Shift |
| P, N | Previous or next rep |
| 1 to 9 | Go to that rep |
| L | Repeat the current rep |
| − + | Slower or faster (0.1, 0.25, 0.5, 1×) |
| Z | Charts: this rep or the whole clip |
| B | Bar path or figure larger, without the charts |
| [ ] | Previous or next clip of the day |
| Ctrl+Z | Take back the last change to clips' details, then the one before, up to 20 |
| Esc | Back to all clips |
| ? | This list |

### Colours

| colour | meaning |
|---|---|
| the accent | Bar speed, and whatever can be pressed or is chosen |
| amber | A warning |
| red | A fault, or a failed attempt |
| green, blue, magenta | How the bar was located (above) |

The page follows the system's light or dark setting until you choose with the button at the top right. The six
colours were chosen by calculation, in light and dark, so that any two of them stay apart in normal vision and
in simulated red, green and blue colour blindness, and each has a shape of its own as well. `tests/test_web.py`
checks this, and the contrast of text.

## Finding the video

`analyze` writes where the video is to `source.json` in the run folder. For runs made before it did, or
if the videos have moved, pass `--videos`. A clip is looked for there

1. at the run's relative path (`runs/block/day/clip` matches `videos/block/day/clip.mp4`, and also
   `videos/day/clip.mp4`), then
2. by the file name in the report's heading, if only one video under the folder has it.

Without a video the page shows the key frames instead, and the charts and the figure still play. If the
video found has a different number of frames from the analysis, the page says so.

## Phone video in the browser

Phones often record HEVC, which some browsers cannot play, or play without the picture. The page then asks the server for an
H.264 copy, which takes a few seconds for a one-minute clip and is kept as `web_preview.mp4` in the run
folder. A phone also spaces its frames unevenly, so the page looks up the time of each frame rather than
working it out from the frame rate; otherwise the drawing would be up to a frame off.

Files the server may add besides an analysis: `web_preview.mp4` and `cloud.bin` (the thinned point cloud) in a
run folder, and `web_times.json` (when each video was recorded) in the folder of runs. They can be deleted
at any time and are made again when needed. `meta.json` is yours: deleting it forgets what you typed.

## What a request can do

The server can write files and start processes, so it is strict about who asks and for what.

- It listens on 127.0.0.1 only and refuses requests made under any other host name. Requests that change
  something must also come from its own page, so another site open in the same browser cannot send them.
- Requests name runs and videos by their place under the two folders it was given, never by a path on the
  machine. Nothing outside those folders can be read, apart from the video a run's own `source.json` points
  to, and that only if it is a video file.
- What is typed about a clip is checked field by field and limited in length. It is written to a new file that
  then takes the place of the old one, so a failure leaves the old one whole. A change to several clips is made
  to all of them or, if one of them is not right, to none. Taking a change back writes the same fields again,
as they were, and nothing else.
- An upload keeps only the last part of its name, without characters a file system minds, and is written to
  disk as it arrives. An analysis is started with a list of arguments, not a shell command, and the only options
  that can be set are the ones in the table above. None of them sends anything off the machine.

## Code

`src/oly_coach/web/`: `library.py` finds runs and videos, `tracks.py` packs the per-frame data into one
binary message, `media.py` handles video, `cloud.py` the point cloud, `intake.py` uploads, `jobs.py` the
queue of analyses, `details.py` what is typed about a clip and when it was recorded, `server.py` the requests, and `static/` is the page, in plain HTML, CSS and JavaScript
with no build step.

| address | returns |
|---|---|
| `/api/overview` | Every clip, and the clips without results |
| `/api/clip?id=` | A run's analysis, notes, review and files. `id` is the run folder relative to the root. `forward` is `horizontal` of `analysis.json`; for an older run it is worked out from the notes and marked `old` |
| `/api/frames?id=` | Tracking, bar height and speed, and 3D joints, per frame (format in `tracks.py`) |
| `/api/video?id=` | Codec, size and the time of every frame |
| `/api/preview?id=` | `POST` starts the H.264 copy, `GET` says how far it is |
| `/api/upload?name=` | `POST` a video as the body; returns how to name it below |
| `/api/jobs` | The queue. `POST` `{"clip": {"where": "uploads", "videos" or "run", "path": ...}, "options": {...}, "about": {...}}` adds to it; `run` analyses a run again |
| `/api/about` | `POST` `{"clips": [{"id": ..., "change": {...}}]}` changes what is said about clips. A change has `set`, `forget`, `add_tags`, `remove_tags`, `rename_tag` or `replace`; `note` says what was done, for when it is undone. The answer has each clip's fields from `before`, and `undo`: how many steps can be taken back |
| `/api/tags/rename` | `POST` `{"from": ..., "to": ..., "note": ...}` renames a tag wherever it is. The answer has the clips as above and `changed`, which also counts clips without results |
| `/api/undo` | `POST` takes back the last change not yet taken back: its clips, its `note`, and how many steps are left. 400 when there is none |
| `/api/named?name=` | What a file name says |
| `/api/jobs/cancel?job=`, `/api/jobs/dismiss?job=` | `POST` ends an analysis, or takes one that is over off the list |
| `/media/video`, `/media/preview`, `/media/cloud`, `/media/file` | The files themselves; videos in ranges |
