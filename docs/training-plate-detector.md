# Training the plate detector

The barbell tracker uses a learned plate detector whenever it finds a model file, and falls back to
classical ellipse fitting when it does not. The classical tracker needs no model, but it is fragile.

No trained model is shipped with the repo or published anywhere, so you have to train one on your own
footage. Three scripts in `training/` take you from a folder of videos to `models/plates.onnx`:

| step | script | output |
|---|---|---|
| 1. Sample frames | `training/sample_frames.py` | `data/frames/*.jpg` |
| 2. Auto-label | `training/autolabel.py` | `data/labels.json` (and `data/preview.jpg`) |
| 3. Train and export | `training/train_plates.py` | `models/plates.onnx` (and `models/plates.pt`) |

Run every command from the repo root. The default paths are relative to it.

## Privacy

`data/`, `models/` and `training/.venv/` are git-ignored. Frames from your videos, the labels and the
trained model stay on your machine and are not published with the repo. Sampled frames are named by a
hash of the clip path, not by the clip's file name.

## Environment

Training needs PyTorch, which the main project does not depend on. Use a separate virtual environment:

```
uv venv training/.venv --python 3.12
```

Activate it (`training\.venv\Scripts\activate` on Windows, `source training/.venv/bin/activate`
elsewhere), then install PyTorch for your hardware.

**NVIDIA or CPU:** install the standard `torch` and `torchvision` builds, following the selector on
[pytorch.org](https://pytorch.org/get-started/locally/).

**AMD on Windows:** AMD's ROCm PyTorch wheels worked on an RX 7900 XT with:

```
uv pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1100]==2.15.0+rocm10.2.0" "torchvision[device-gfx1100]==0.29.2+rocm10.2.0"
```

`gfx1100` is the target for that card. Other AMD cards need a different target. The scripts select the
GPU with `torch.cuda.is_available()`, which is also what ROCm builds report through. If it returns
false, everything runs on the CPU.

Then the remaining packages:

```
uv pip install transformers pillow opencv-python-headless numpy onnx onnxscript
```

`transformers` and `pillow` are for auto-labelling. `onnx` is for the export at the end of training.

## 1. Sample frames

```
python training/sample_frames.py path/to/videos --per-clip 8
```

| flag | default | meaning |
|---|---|---|
| `folder` (positional) | | Folder of videos. Subfolders are included. `.mp4`, `.mov`, `.webm`, `.mkv` |
| `--out` | `data/frames` | Where the JPEGs go |
| `--per-clip` | `8` | Random frames taken from each clip |

Frames are downscaled to 960 pixels on the long side and saved as `<clip hash>_<frame number>.jpg`. The
sampling is seeded, so a re-run picks the same frames.

Use clips from as many sessions, angles and lighting conditions as you have. The validation split holds
out whole clips, so you need several clips, not several frames of one.

## 2. Auto-label

Labels come from Grounding DINO (`IDEA-Research/grounding-dino-base`), a zero-shot detector, prompted
with `bumper plate. weight plate. barbell disc.`. The model is downloaded from Hugging Face on first use.

Look at a preview first:

```
python training/autolabel.py --preview 12
```

This labels 12 frames spread through the set and writes `data/preview.jpg`, a contact sheet with the
boxes and scores drawn on. It does not write labels. The tiles are resized to a portrait shape, so
landscape frames look squashed.

If the boxes look reasonable, label everything:

```
python training/autolabel.py
```

| flag | default | meaning |
|---|---|---|
| `--frames` | `data/frames` | Folder of frames |
| `--out` | `data/labels.json` | Label file |
| `--threshold` | `0.16` | Grounding DINO box score threshold. Raise it if the preview shows many false boxes, lower it if plates are missed |
| `--preview` | `0` | Label only this many frames and write `data/preview.jpg` instead of labels |

Boxes are filtered before they are kept:

- Height between 3% and 30% of the frame height, width above 8 pixels.
- Width-to-height ratio between 0.2 and 1.25. A vertical disc never projects wider than it is tall.
- Non-maximum suppression at IoU 0.5.
- A box that swallows two or more other boxes is dropped: it was drawn round a whole stack.

`data/labels.json` maps each frame name to a list of `[x0, y0, x1, y1, score]`.

**These are pseudo-labels, and they are noisy.** Nobody has checked them. Expect missed plates, boxes
on things that are not plates, and loose boxes. The trained detector inherits those errors. The preview
is the only check the scripts offer; if you want better labels, correct `data/labels.json` by hand
before training.

## 3. Train

```
python training/train_plates.py --epochs 40
```

| flag | default | meaning |
|---|---|---|
| `--frames` | `data/frames` | Folder of frames |
| `--labels` | `data/labels.json` | Label file |
| `--out` | `models/plates.onnx` | Exported model. The checkpoint is saved beside it as `.pt` |
| `--epochs` | `40` | |
| `--batch` | `8` | Batch size |
| `--lr` | `5e-4` | Peak learning rate (AdamW, one-cycle schedule) |

What it trains: a CenterNet-style detector with an ImageNet-pretrained ResNet-18 trunk and three
upsampling stages. For each cell at quarter resolution it predicts whether a plate centre is there, the
box size, and a sub-cell offset. It is all plain convolutions and needs no NMS operator, which keeps it
simple to run on DirectML.

Details:

- About one clip in ten is held out for validation, as whole clips.
- Augmentation: random scale, crop, horizontal flip, hue, saturation and brightness changes, and
  vertical motion blur. Hue is shifted freely so the detector learns the shape of a plate and not the
  colour of yours.
- The training canvas is 960 × 544 (height × width), sized for portrait phone video. Landscape frames
  are scaled down to fit it.
- Every fifth epoch, and the last, it prints validation precision, recall and F1 at IoU 0.5. The
  checkpoint with the best F1 is kept and exported.

The validation numbers are measured **against the auto-labels**, not against ground truth. They tell
you how well the network reproduces Grounding DINO's boxes, not how well it finds plates. Judge the
result by running the pipeline on a clip and watching `overlay.mp4`.

## Where the model goes

`find_model` in `src/oly_coach/trackers/plates.py` looks in this order and uses the first file that
exists:

1. The path in the `OLY_COACH_PLATE_MODEL` environment variable
2. `models/plates_shaft.onnx`, relative to the directory you run `oly-coach` from (the detector with a
   shaft map, see [The bar's shaft](#the-bars-shaft))
3. `models/plates.onnx`, relative to the same directory
4. `~/.cache/oly-coach/plates.onnx`

`train_plates.py` writes to the third location by default, so running `oly-coach` from the repo root
picks the model up with no further steps. Copy it to the last location to use it from anywhere.

Check that it is in use:

```
uv run oly-coach analyze path/to/lift.mp4 --retrack
```

The output should include `bar: learned plate detector (models/plates.onnx)`. A cache written by the
classical tracker is normally noticed and replaced without `--retrack`, but pass it anyway: a cache
from an older version does not record which tracker made it, and a retrained model with the same file
name looks the same as the old one.

To compare with the classical tracker on the same clip:

```
uv run oly-coach analyze path/to/lift.mp4 --retrack --classical --out runs/lift-classical
```

`batch` has no `--classical` flag and always uses the model when one is found. `testbed/run.py` has the
flag, for scoring both trackers on the same labelled clips.

## How the detector is used

The detector only replaces the per-frame candidate step. Its boxes become plate candidates (centre,
radius from the longer side, aspect from the side ratio, confidence `0.5 + 0.5 × score`). The detector is
also run once on the background image, and a box that matches a plate found there is flagged as static.
Linking across frames, the two-plate logic and
the fusion with the hands are the same as for the classical tracker. See
[How it works](how-it-works.md#2-bar-tracking).

The model expects a BGR image normalised with ImageNet mean and standard deviation, with sides padded to
a multiple of 32. The input is named `image`, and the outputs are `heat`, `wh` and `off`, plus `shaft`
in a model from `train_shaft.py`.

## The bar's shaft

Optional. The plate detector can be taught to mark the bar's shaft as well, so that the bar can be
placed in frames where no plate is detected without relying on the wrists alone.

It needs no labelling. Where both plates of a bar are tracked, the shaft is the line between their
centres, so clips you have already analysed supply the examples:

```
uv run oly-coach batch path/to/videos --no-video              # if they are not analysed yet
python training/shaft_frames.py runs/videos path/to/videos    # frames and labels into data/shaft
python training/train_shaft.py --epochs 12                    # writes models/plates_shaft.onnx
```

Run the last two in the training environment. `shaft_frames.py` takes the folder of runs and the
folder of videos they came from (the same relative paths), and writes up to `--per-clip` frames
(default 48) per clip, spread over the heights the bar reached.

`train_shaft.py` does not change the plate detector. It loads `models/plates.pt`, freezes it, and
trains a second decoder on the same trunk that outputs one more map: per cell, whether the lifter's
bar passes through it. The exported file gives the same plate outputs as `models/plates.onnx` and
is picked up in preference to it. It prints, for clips held out of training, how often a line was
found and how far the bar's true middle was from it, in plate radii.

| flag | default | meaning |
|---|---|---|
| `--data` | `data/shaft` | Folder written by `shaft_frames.py` |
| `--plates` | `models/plates.pt` | Weights of the trained plate detector |
| `--out` | `models/plates_shaft.onnx` | Exported model |
| `--epochs`, `--batch`, `--lr` | 30, 8, 1e-3 | Training settings |
| `--hold-out` | none | Clip tags (the first eight characters of a frame's file name) to keep out of training, in addition to a random tenth of the clips |

A clip analysed with another model file is tracked again when you next run it, pose included. To
bring a whole session up to date and keep the pose, use `oly-coach batch ... --update-tracks`, which
can be stopped and started again.
`testbed/check_shaft.py` then measures what the shaft adds (see the test bed README).

Limits: the labels are only as good as the plate tracks, and they all come from frames in which both
plates were detected, which are not the frames the shaft is needed for. Vertical blur is added in
training to narrow that gap. Bars other than the lifter's are not marked in the labels, so the model
learns to leave them alone, as far as the footage shows any.
