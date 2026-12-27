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

Two more, `training/track_labels.py` and `training/build_labels.py`, add footage from gyms the automatic
labels cannot cope with. See [Footage from other gyms](#footage-from-other-gyms).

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

Labels come from Grounding DINO (`IDEA-Research/grounding-dino-base`), a zero-shot detector. The model is
downloaded from Hugging Face on first use. It is asked three things, one at a time: `weight plate.`,
`round plate.` and `wheel.`, and the answers are pooled. Asked all at once, as an earlier version did, it
tends to answer with one box round the whole barbell, which the filters below then throw away: frames with
two plain plates against a white wall came out with no label, and in about one home frame in ten the
nearest plate, the one being lifted, was missing.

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
| `--threshold` | `0.2` | Grounding DINO box score threshold. Raise it if the preview shows many false boxes, lower it if plates are missed |
| `--preview` | `0` | Label only this many frames and write `data/preview.jpg` instead of labels |

Boxes are filtered before they are kept:

- Height between 3% and 45% of the frame's long side, width above 6 pixels. From side-on and close by a
  plate is that large.
- Width-to-height ratio between 0.1 (edge-on, from the front) and 1.25. A vertical disc never projects wider
  than it is tall. A box over 30% of the long side has to be at least 0.6 as wide as tall, or it is a person.
- A box that is a plate plus the end of the bar is dropped when the plate alone was found too.
- Non-maximum suppression at IoU 0.5.
- A box that swallows two or more other boxes is dropped: it was drawn round a whole stack.

`data/labels.json` maps each frame name to a list of `[x0, y0, x1, y1, score]`. A score of exactly 0 marks a
box nobody is sure of. Training leaves that part of the picture out: it counts neither as a plate nor as
background. Use it for plates that are half hidden, or when correcting labels by hand.

**These are pseudo-labels, and they are noisy.** Nobody has checked them. Expect missed plates, boxes
on things that are not plates, and loose boxes. The trained detector inherits those errors. The preview
is the only check the scripts offer; if you want better labels, correct `data/labels.json` by hand
before training.

## Footage from other gyms

A detector trained in one gym finds the plates of that gym. Footage of other lifters, plates and camera angles
is what fixes that, and it is also where zero-shot labels are worst: dark plates, plates seen exactly from the
side or edge-on, blurred faces, racks full of round things. Two scripts keep the work of checking small.

**Follow the bar's plates.** Draw one box round each plate of the bar in one frame of a clip, and
[SAM 2](https://github.com/facebookresearch/sam2) follows it through the rest:

```
python training/track_labels.py prompts.json --videos path/to/clips --sam path/to/sam2 \
    --checkpoint path/to/sam2.1_hiera_base_plus.pt --out data/mixed/tracks
```

`prompts.json` holds the boxes; the format is in the script's docstring. It needs a clone of the SAM 2
repository, its checkpoint, and `hydra-core` and `iopath` in the environment. The box saved per frame is that
of the plate without the sleeve, and frames in which the plate is partly hidden are marked.

**Decide about everything else.** `build_labels.py` merges those tracks with zero-shot boxes and with your
decisions about them, clip by clip rather than frame by frame:

```
python training/build_labels.py frames spec.json --videos path/to/clips   # saves frames to data/mixed/frames
python training/autolabel.py --frames data/mixed/frames --out data/mixed/auto.json
python training/build_labels.py labels spec.json                          # data/mixed/labels.json, shaft_labels.json
```

`spec.json` says, per clip, which recurring boxes are parked plates and which are not plates at all, and, per
photo, which numbered boxes are plates. Whatever you say nothing about is written with score 0. The full format
is in the docstring. Frames are picked spread over the heights the bar reached.

Look at the result: a contact sheet of labelled frames per source shows at a glance what went wrong. And keep
some clips out of all of this, by lifter and by gym, or there is nothing to judge the new model on.

Check the licence of anything you did not film, and note where it came from.

## 3. Train

```
python training/train_plates.py --epochs 40
```

| flag | default | meaning |
|---|---|---|
| `--frames` | `data/frames` | Folder of frames, or several |
| `--labels` | `data/labels.json` | Label file, one for each folder |
| `--hold-out` | none | Clip tags (the first eight characters of a frame's file name) to leave out altogether |
| `--val` | a random tenth of each folder | Clip tags to validate on |
| `--paste` | `0.5` | Share of frames that get one to three plates cut from other frames pasted in |
| `--keep-last` | off | Export the last epoch instead of the one with the best validation F1. Use it when only a few clips are left for validation: which epoch does best on three clips is mostly luck |
| `--out` | `models/plates.onnx` | Exported model. The checkpoint is saved beside it as `.pt` |
| `--epochs` | `40` | |
| `--batch` | `8` | Batch size |
| `--lr` | `5e-4` | Peak learning rate (AdamW, one-cycle schedule) |

What it trains: a CenterNet-style detector with an ImageNet-pretrained ResNet-18 trunk and three
upsampling stages. For each cell at quarter resolution it predicts whether a plate centre is there, the
box size, and a sub-cell offset. It is all plain convolutions and needs no NMS operator, which keeps it
simple to run on DirectML.

Details:

- About one clip in ten of each folder is held out for validation, as whole clips.
- Augmentation: random scale, crop, horizontal flip, hue, saturation and brightness changes, vertical
  motion blur, and loss of resolution. Hue is shifted freely so the detector learns the shape of a plate and
  not the colour of yours. In three frames out of ten the plates themselves are turned black, grey or steel.
- In half of the frames, plates cut from other frames are pasted in, at any size and squeezed as if turned away,
  some of them partly covered. There are always far fewer gyms than frames in the set, and this puts the plates of
  each gym in front of the background of all the others.
- Frames of one clip are near-copies, so frames are drawn at random with a weight that makes a clip count as the
  square root of its number of frames.
- Scale is relative to the one used for tracking, where the long side of any frame becomes 960 pixels, and
  each batch is cropped to one of three shapes: 960 × 544, 736 × 736 or 544 × 960 (height × width). An
  earlier version shrank square and landscape frames to fit a portrait canvas, so the detector never saw a
  plate as large as a square clip shows it.
- Every fifth epoch, and the last, it prints precision, recall and F1 at IoU 0.5 for each folder, on
  frames prepared exactly as for tracking. The checkpoint with the best mean F1 is kept and exported.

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

### Trying a new model before switching to it

Write it somewhere else, for example `--out models/candidates/plates_v2.onnx`, and point the environment variable at
it. Runs that are already tracked keep their pose with `--retrack-bar`:

```
OLY_COACH_PLATE_MODEL=models/candidates/plates_v2.onnx uv run oly-coach analyze path/to/lift.mp4 --out runs/try --retrack-bar
```

Compare on clips neither model was trained on, and look at more than the number of reps: a count can be right with
the rep in the wrong place, so check on the keyframe sheet that the bottom of the squat is the bottom. More plates
found also does not have to mean a better bar path. The tracker drops plates whose size does not fit the lifter's
height, and with only one plate in view it leans on the wrists.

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

Your own clips need no labelling for this. Where both plates of a bar are tracked, the shaft is the line
between their centres, so clips you have already analysed supply the examples:

```
uv run oly-coach batch path/to/videos --no-video              # if they are not analysed yet
python training/shaft_frames.py runs/videos path/to/videos    # frames and labels into data/shaft
python training/train_shaft.py --epochs 12                    # writes models/plates_shaft.onnx
```

Run the last two in the training environment. `shaft_frames.py` takes the folder of runs and the
folder of videos they came from (the same relative paths), and writes up to `--per-clip` frames
(default 48) per clip, spread over the heights the bar reached.

Clips filmed from the side never have two plates in view, so they supply no examples that way, and a model
trained without any marks a line on them all the same: it has only been asked where the line is, never whether
there is one. From the side the bar points at the camera and there is no line to find, so such frames are
labelled `{"none": true}` and the map has to stay empty, whatever racks and safety bars are in view. The
tracker then falls back to the wrists, which is right: a wrong line is worse than none. From the front the bar
runs across the whole picture and is labelled as usual. `build_labels.py` writes both kinds to
`shaft_labels.json`:

```
python training/train_shaft.py --data data/shaft data/mixed --label-name labels.json shaft_labels.json
```

`train_shaft.py` does not change the plate detector. It loads `models/plates.pt`, freezes it, and
trains a second decoder on the same trunk that outputs one more map: per cell, whether the lifter's
bar passes through it. The exported file gives the same plate outputs as `models/plates.onnx` and
is picked up in preference to it. It prints, for clips held out of training, how often a line was
found, how far the bar's true middle was from it in plate radii, its error in degrees, and how often a line
was found where there is none.

| flag | default | meaning |
|---|---|---|
| `--data` | `data/shaft` | Folder written by `shaft_frames.py`, or several. Each is drawn from equally often, whatever its size |
| `--label-name` | `labels.json` | Name of the label file in each folder |
| `--plates` | `models/plates.pt` | Weights of the trained plate detector |
| `--out` | `models/plates_shaft.onnx` | Exported model |
| `--epochs`, `--batch`, `--lr` | 30, 8, 1e-3 | Training settings |
| `--hold-out` | none | Clip tags to leave out altogether, on top of the random tenth of the clips used for validation |

A clip analysed with another model file is tracked again when you next run it, pose included. To
bring a whole session up to date and keep the pose, use `oly-coach batch ... --update-tracks`, which
can be stopped and started again.
`testbed/check_shaft.py` then measures what the shaft adds (see the test bed README).

Limits: the labels are only as good as the plate tracks, and those of your own clips all come from frames in which both
plates were detected, which are not the frames the shaft is needed for. Vertical blur is added in
training to narrow that gap. Bars other than the lifter's are not marked in the labels, so the model
learns to leave them alone, as far as the footage shows any.
