# gapfill — optional plate gap-filling pass

The plate detector misses the plate on many frames (motion blur, the catch, overhead). This
optional pass follows each plate through those frames with SAM 2.1 video mask propagation: it
is given the detector's box on one frame and returns the plate's position on the frames around
it, so the bar track does not have to fall back to the wrists there.

It is a separate worker with its own Python environment (PyTorch, about 5 GB) so the main install
stays small. Nothing here is needed unless you turn the pass on. It does not replace the detector:
it needs a detection for the prompt, and it reports the centre of the plate's visible silhouette,
not the hub (see "Reading the output").

| File | What it is |
| --- | --- |
| `install.py` | Creates the environment and downloads the model code and weights. |
| `worker.py` | Reads a video and one box prompt per plate, writes per-frame plate centres. Called as a subprocess. |

## Model and licence

[SAM 2](https://github.com/facebookresearch/sam2) (Meta), pinned to commit `2b90b9f`, with the
SAM 2.1 "hiera tiny" checkpoint. Code and checkpoints are Apache-2.0. **Nothing is bundled with
this repository**; `install.py` downloads both from their publisher, anonymously.

## Install

Needs Python 3.12, plus [`uv`](https://docs.astral.sh/uv/) and `git` on PATH. `install.py` uses only
the standard library, so any Python 3.12 can run it:

```bash
python tools/gapfill/install.py            # add --dry-run to see what it would do
```

It is safe to re-run: steps that are already complete are skipped.

| Option | Default | Meaning |
| --- | --- | --- |
| `--venv DIR` | `tools/gapfill/.venv` | where the environment goes; may be an existing one |
| `--home DIR` | `$OLY_COACH_GAPFILL_HOME`, else `tools/gapfill/home` | where the SAM 2 checkout and checkpoint go |
| `--torch-index URL`, `--torch-packages ...` | AMD ROCm build for RX 7000-series on Windows; plain `torch torchvision` from PyPI elsewhere | which PyTorch to install |
| `--model NAME` | `tiny` | checkpoint to download (`tiny`, `small`, `base_plus`) |
| `--dry-run` | off | report only |

To share one PyTorch environment with the 3D body pass, point `--venv` at that environment
(`python tools/gapfill/install.py --venv tools/body3d/.venv`). PyTorch is then found and skipped, and
only the missing small packages (`hydra-core`, `iopath`, `tqdm`, `pillow`, `opencv-python`, `numpy`,
`psutil`) are added.

Sizes: 156 MB checkpoint, about 120 MB of source, about 5 GB for a new environment with the ROCm
PyTorch build. SAM 2 is used from the checkout, not installed, so its optional CUDA extension is
never built (SAM 2 only uses it for hole filling and skips it).

## Running the worker

```bash
<venv python> tools/gapfill/worker.py --video VIDEO --request request.npz --out gapfill.npz \
    [--device auto|gpu|cpu] [--model tiny] [--debug-dir DIR]
```

Input `request.npz`, one entry per plate to follow (normally 1 or 2: near and far plate; at most 8):

- `frames` int (K,) — the prompt frame of each object, 0-based source-video frame index
- `boxes` float (K, 4) — the plate's box `x0, y0, x1, y1` on that frame, full-resolution pixels
- `spans` int (K, 2) — first and last frame (inclusive) to track that object over; the prompt
  frame must lie inside it

Each object is tracked on its own from its one box, forwards and then backwards from the prompt
frame, and only inside its span. Frames outside the union of the spans are not converted to images
or processed (the video is still read sequentially from frame 0 so that frame numbers match a
plain frame-by-frame read). Objects whose spans overlap share the image-encoder pass on the common
frames; their results are the same as if each had been run alone.

Output `gapfill.npz` (written to a temporary file, then renamed), one row per (object, frame) on
which the cleaned mask is not empty, sorted by object, then frame:

- `frame` int (M,) — source-video frame index
- `object` int (M,) — index into the request
- `centre` float32 (M, 2) — `x, y` of the plate-disc centroid, full-resolution pixels
- `area` float32 (M,) — area of the cleaned mask, full-resolution px²
- `solidity` float32 (M,) — cleaned-mask area / area of its convex hull
- `score` float32 (M,) — SAM 2's object score logit on that frame
- `model` str (`"SAM 2.1 hiera tiny"`), `n_objects` int (K)

A frame with no row means SAM 2 found nothing there (plate hidden), or the span was cut short
because the video ended. If the video ends before the end of a span, the worker says so on stderr
and returns what it has.

Stdout carries only progress lines `gapfill: <done>/<total>` (object-frames) and a final
`gapfill: done <seconds>s on <device>`. Stderr carries the worker's own messages, prefixed
`gapfill:` (including one summary line with speed and peak memory), and whatever the libraries print.

Exit codes: `0` ok; `2` bad input or a run-time failure (unreadable request, prompt frame outside
its span or past the end of the video, no mask on any frame); `3` PyTorch, the SAM 2 source or the
checkpoint is missing — run `install.py`. No output file is written unless the exit code is 0.

The code and weights are looked for under `$OLY_COACH_GAPFILL_HOME`, else `tools/gapfill/home`,
else `experiments/sam2_plate` (the original experiment, which has the same layout:
`third_party/sam2/` and `checkpoints/`).

`--debug-dir DIR` writes a half-size picture of every 10th tracked frame per object: raw mask
outline in green, plate disc and its centre in yellow, the prompt box in red on the prompt frame.
Those pictures are frames of the video; keep them out of the repository.

## How it works

- Frames in the spans are shrunk so the longer side is at most 960 px (SAM 2 resizes to 1024x1024
  anyway) and held in memory as JPEG, about 0.1 MB each, then decoded one at a time. SAM 2's own
  loader would hold 12 MB per frame.
- SAM 2 reads at most the previous 16 frames from its memory, so the worker drops per-frame
  state older than 32 frames (except next to the prompt, where the backward pass starts). Memory
  use therefore does not grow with the span length, and the results are unchanged.
- SAM 2 segments the plate together with the bar sleeve sticking out of it. Before measuring, the
  worker fills holes in the mask, applies a morphological opening with a disc 0.3x the shorter side
  of the prompt-frame mask's bounding box (this removes the sleeve), and keeps the largest
  component. `centre`, `area` and `solidity` describe that component.

## Reading the output

- Coordinates are pixel-index coordinates of the full-resolution frame as OpenCV decodes it
  (x right, y down, the centre of the top-left pixel is 0, 0) — the same as the request boxes.
- `centre` is the middle of the plate's visible silhouette (face plus thickness), not the hub.
  Seen obliquely the two differ by a roughly constant offset (about 50 px sideways, 0.3 plate radii,
  in the test clips) that changes slowly as the plate goes from the floor to overhead. Treat it as
  an offset to be removed against nearby detections, not as an error.
- `solidity` is about 1.00 for a clean disc (0.99–1.005; it can pass 1 slightly because pixel
  area is divided by polygon area). Lower values mean a notch or a lump: part of the plate hidden,
  or the sleeve left in or cut out. A far plate half hidden behind a block read 0.84–0.98.
- `score` is 7–9.5 on ordinary frames. It was never below 0 on a returned frame. When a passer-by
  hid the plate, there were no rows for those frames, then scores of 1.6–4.2 for the 15 frames after
  the plate reappeared; the first two of those had a partial mask (area 0.43 and 0.74 of the usual)
  and the rest were correct. The fastest frames of a pull also dip to about 4.5 with a correct mask.
  So a low score is a warning, and `area` against the track's own median is the better test for a
  partial mask.
- Which frame the prompt is on changes the mask. A box on a sharp frame with the bar at rest gives
  plate plus sleeve, which the opening then removes (solidity about 1.0). A box on a motion-blurred
  mid-lift frame gave the plate without the sleeve, leaving a notch where the sleeve is: area about
  10% smaller, solidity about 0.92, centre about 7 px away, for the whole track. Prefer a prompt
  frame where the bar is still, and compare `area`/`solidity` with the track's own median rather
  than with fixed numbers.

## Measured

AMD Radeon RX 7900 XT, PyTorch 2.15.0+rocm10.2.0 on Windows, tiny checkpoint, bfloat16 autocast,
1080x1920 video at 30 fps. The GPU was shared with another job during every run, so speeds are
pessimistic and vary run to run.

| Run | Object-frames | Tracking | Whole run | Peak VRAM | Peak RAM |
| --- | --- | --- | --- | --- | --- |
| 1 plate, 301 frames (10 s) | 301 | 43 s (7.0/s) | 66 s | 0.58 GB | 2.0 GB |
| 1 plate, 1392 frames (whole clip) | 1392 | 148 s (9.4/s) | 164 s | 0.58 GB | 2.2 GB |
| 2 plates, same 301 frames | 602 | 54 s (11.1/s) | 61 s | 0.58 GB | 2.1 GB |
| 2 plates, 401 frames each, 101 shared | 802 | 73 s (10.9/s) | 94 s | 0.58 GB | 2.2 GB |

"Whole run" adds start-up, model load (1–4 s once warm) and reading the video up to the end of the
last span. The original experiment measured 14–17 frames/s for one plate on a less busy GPU. The
very first run on a new install takes about a minute longer while the GPU library compiles its
kernels; that is cached afterwards. Peak RAM is almost all PyTorch itself.

Checked against the original experiment (`experiments/sam2_plate`), which ran SAM 2's own
propagation loop over whole clips: with the same prompt, centres, areas, solidity and scores were
identical on every frame compared: one whole clip (near plate, 1392 frames, including a stretch
where a passer-by hides the plate) and 10–13 s spans of two other clips (near and far plate,
tracked alone and as a pair).

`--device cpu` (and `auto` on a machine where PyTorch sees no GPU) is not usable in practice: in the
one attempt, with this PyTorch build, the prompt frame took 40 s and the first tracked frame had
not finished after two more minutes. No CPU run was completed.

## Known limits

- **Partial occlusion shifts the centre.** When the plate is partly hidden (a passer-by's edge, the
  lifter's arm, a jerk block, the frame edge) the mask shrinks to the visible part and the centroid
  moves by up to about 0.4 plate radii; one far plate jumped about 70 px when it came clear of a
  block. `area` and `centre` are not trustworthy on such frames. Gate on area.
- **Fully hidden plate:** no rows for those frames; the track resumes afterwards, first as a
  partial mask. Those frames still need the existing fallback.
- **The mask includes the bar sleeve**, sometimes a length of bar or a bit of rack behind it. The
  opening removes it in the cases seen; when it does not, `solidity` drops and `area` rises.
- **The prompt frame matters** (see above). If the plate is partly hidden on the prompt frame,
  every later fully-visible frame measures larger (1.4–1.6x in one clip).
- **No identity switch** to a rack plate or the other plate was seen, including with a rack of
  identical plates directly behind the bar, but the sample is small: four clips, one lifter, two
  camera set-ups, red bumper plates.
- **Not tested:** a plate leaving the frame completely, plates added or removed between reps, a
  camera moved mid-clip, steel or other-coloured plates, other gyms, the `small`/`base_plus`
  checkpoints through this worker, GPUs other than the one above.
- The opening disc is fixed from the prompt frame, so a plate that changes apparent size a lot
  within a span (walking towards the camera) is cleaned with the wrong disc size.
- The pass costs seconds per second of video; restrict spans to the windows that need filling.
