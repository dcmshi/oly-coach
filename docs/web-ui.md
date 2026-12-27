# Web UI

A page for looking through finished runs: every clip of a session on one sheet, and for each clip the
video, a 3D figure, the bar's height and speed, and the coaching, all following one timeline.

```
uv run oly-coach serve runs/<folder> --open
uv run oly-coach serve runs/<folder> --videos path/to/session
```

| flag | default | meaning |
|---|---|---|
| `folder` (positional) | | A folder of runs, as `batch` writes it, or a single run folder. |
| `--videos` | none | Where the clips are, for runs that do not record it (see [Finding the video](#finding-the-video)). |
| `--port` | first free from 8421 | Port on 127.0.0.1. |
| `--open` | off | Open the page in the default browser. |

It serves until you press Ctrl+C. Everything stays on this machine: the server answers only to
127.0.0.1, needs nothing beyond what `oly-coach` already installs, and the page is forbidden from
loading anything from elsewhere. It shows results. It does not analyse videos or change any numbers.

## Sessions

Laid out like a result sheet: a section per folder (training day), a row per exercise, a tile per set.

| on a tile | meaning |
|---|---|
| Large number | Load, from the file name. Without one the tile says which set or clip it is |
| Small number, right | Fastest rep's peak bar speed in m/s |
| Bars | Peak bar speed of each rep. Bars in a row share a scale |
| Light under a bar | Empty: nothing flagged. Half red: a warning. Red: a fault. Red cross: a failed attempt, which is not counted as a rep. Dash: not judged, because the bar was hardly seen |
| Red text | The most serious flag, and how many others |

Choose a lift to see only that one, with a chart of any of its metrics set by set (peak bar speed to
begin with). `Show` narrows everything to a block or a day. Clips without results are listed at the end of
their day with the reason.

## A clip

**Video.** The skeleton, the bar's position, the barbell and the current rep's bar path are drawn on
it, and each can be switched off. The bar path is thicker where the bar was faster; the thin part is
what is still to come. Click the video to play or pause.

**Bar position.** Three colours, in the video, the figure and the height chart, as on `keyframes.jpg`:

| colour | shape | meaning |
|---|---|---|
| green | disc, solid line | A plate was seen in this frame |
| blue | ring, solid line | Put on the bar's shaft |
| amber | broken ring, dotted line | Carried by the hands |

**3D.** Drag to turn it, scroll to zoom, double-click to reset. What it shows depends on the run, and
the caption says which it is:

| view | when | what it is |
|---|---|---|
| Body model | The run has `body3d.npz` (`--body3d`) | A 3D figure estimated from the one camera, during lifts only. `Side` turns it square to the bar, whatever angle the clip was filmed from. The bar is drawn through the wrists, not measured |
| Flat sketch | Always | The 2D tracking stood upright, with the other reps' bar paths behind it. It has no depth |
| Point cloud | The run has `scene.rrd` (`--cloud`) | The room and the lifter, thinned from the viewer recording. For looking, not measuring |

**Timeline.** The strip is the whole clip with its reps. The charts below show the current rep, or the
whole clip. Click or drag anywhere on them to go there; click an event's name to go to that frame. The
speeds and heights are the ones the report was computed from.

**Coaching.** Notes that limit what to believe come first, in red. Then the reps, the findings for the
rep under the cursor (most serious first, each with its reference and source), and every metric for
all reps side by side. A vision model's check is shown if there is one.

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
| [ ] | Previous or next clip of the day |
| Esc | Back to the sessions |
| ? | This list |

## Finding the video

`analyze` writes where the video is to `source.json` in the run folder. For runs made before it did, or
if the videos have moved, pass `--videos`. A clip is looked for there

1. at the run's relative path (`runs/block/day/clip` matches `videos/block/day/clip.mp4`, and also
   `videos/day/clip.mp4`), then
2. by the file name in the report's heading, if only one video under the folder has it.

Without a video the page shows the key frames instead, and the charts and the figure still play. If the
video found has a different number of frames from the analysis, the page says so.

## Phone video in the browser

Phones often record HEVC, which some browsers cannot play. The page then asks the server for an
H.264 copy, which takes a few seconds for a one-minute clip and is kept as `web_preview.mp4` in the run
folder. A phone also spaces its frames unevenly, so the page looks up the time of each frame rather than
working it out from the frame rate; otherwise the drawing would be up to a frame off.

Files the server may add to a run folder: `web_preview.mp4` and `cloud.bin` (the thinned point cloud).
Both can be deleted at any time.

## Code

`src/oly_coach/web/`: `library.py` finds runs and videos, `tracks.py` packs the per-frame data into one
binary message, `media.py` handles video, `cloud.py` the point cloud, `server.py` the requests, and
`static/` is the page, in plain HTML, CSS and JavaScript with no build step.

| address | returns |
|---|---|
| `/api/overview` | Every clip, and the clips without results |
| `/api/clip?id=` | A run's analysis, notes, review and files. `id` is the run folder relative to the root |
| `/api/tracks?id=` | Tracking, bar height and speed, and 3D joints, per frame (format in `tracks.py`) |
| `/api/video?id=` | Codec, size and the time of every frame |
| `/api/preview?id=` | `POST` starts the H.264 copy, `GET` says how far it is |
| `/media/video`, `/media/preview`, `/media/cloud`, `/media/file` | The files themselves; videos in ranges |
