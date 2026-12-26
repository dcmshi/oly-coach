# SAM 2.1 plate tracking — feasibility spike

Question: can SAM 2.1 video mask propagation follow a barbell plate through the frames
where the plate detector (`models/plates.onnx`) misses it, so the bar track does not have to
fall back to the wrists? Nothing here is wired into `src/`.

**Answer: yes.** Prompted once with the detector's box on a single confident frame, SAM 2.1
(even the tiny checkpoint) followed the near-side plate through every lift in four clips,
including motion blur, the catch and overhead positions, with no switch to a rack plate.
It runs on the Radeon RX 7900 XT through the ROCm PyTorch build at 14–17 fps.

## Reproduce

```sh
# from experiments/ ; --no-config stops uv applying the project's onnxruntime override
uv venv --python 3.12 .venv-sam2
uv pip install --python .venv-sam2/Scripts/python.exe --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    "torch[device-gfx1100]==2.15.0+rocm10.2.0" "torchvision[device-gfx1100]==0.29.2+rocm10.2.0"
uv pip install --no-config --python .venv-sam2/Scripts/python.exe hydra-core iopath tqdm pillow \
    opencv-python onnxruntime scipy matplotlib psutil

cd sam2_plate
git clone --depth 1 https://github.com/facebookresearch/sam2.git third_party/sam2   # used from source, not installed
mkdir checkpoints && cd checkpoints
for m in tiny small base_plus; do curl -sSLO https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_$m.pt; done
cd ..

PY=../.venv-sam2/Scripts/python.exe
$PY prep.py                      # detector + linking per clip (CPU), half-res JPEG frames -> out/<clip>/
$PY run_sam.py snatch2 tiny      # one prompt, propagate forward + backward over the whole clip
$PY evaluate.py snatch2 tiny     # metrics json, contact sheet, height plot
sh run_all.sh                    # every clip/model combination below
$PY make_far.py snatch2 && $PY run_sam.py snatch2 tiny --det det_far.npz --tag far && $PY evaluate.py snatch2 tiny_far --det det_far.npz
$PY summarize.py                 # table + cross-model check
```

SAM 2 is imported from the clone (`sys.path`), so its optional CUDA extension is never built;
it is only used for hole filling and SAM 2 skips it with a warning.

## What was run

- Device: AMD Radeon RX 7900 XT, PyTorch 2.15.0+rocm10.2.0 on Windows, bfloat16 autocast. CPU was not needed.
- The GPU was shared with the overnight analysis batch (ONNX Runtime DirectML) the whole
  time, so fps figures are pessimistic.
- Clips (`common.py`), chosen for the lowest fraction of plate-detected frames inside reps, plus a jerk:
  `snatch2`, `snatch3_135`, `tempo_cj1` (clean + jerk from the floor), `jerk_011804` (jerk from the rack, rear view).
- Frames are downscaled to 540x960 before SAM 2 (it resizes to 1024x1024 anyway). The whole
  clip is processed in one go; frames are decoded lazily (`LazyFrames` in `run_sam.py`)
  because SAM 2's own loader would hold ~20 GB of float frames for a 1700-frame clip.
- `prep.py` repeats `barbell.track_bar`'s candidate → link → side-split logic to get the
  per-frame plate centres (`tracks.npz` only has the fused bar centre). The near-side plate
  is the track with the larger radius. Prompt = highest-scoring near-plate detection in the
  3 s before the first rep; its box is the SAM 2 box prompt.

## Results

"det seen" is the near-side plate only, so it is lower than `bar_conf > 0.5` in `tracks.npz`
(which counts either plate). "wrist-only in reps" = frames inside reps where the pipeline had
no plate at all. Plate radius is ~170 px (jerk clip: 151 px), i.e. roughly 1.3 mm per px.

| clip | model | frames | det seen (all / in reps) | agreement where detected, median / p90 | missed frames: plausible / odd / none | missed in reps: plausible / odd / none | fps | load s | peak VRAM GB | peak RSS GB |
|---|---|---|---|---|---|---|---|---|---|---|
| snatch2 | tiny | 1670 | 0.34 / 0.46 | 3.9 / 45 px (0.02 / 0.27 r) | 1110: 100% / 0 / 0 | 127: 100% / 0 / 0 | 14.0 | 2.0 | 0.58 | 3.9 |
| snatch2 | small | 1670 | | 3.9 / 46 px | 100% / 0 / 0 | 100% / 0 / 0 | 15.9 | 3.7 | 0.61 | 3.8 |
| snatch2 | base+ | 1670 | | 3.9 / 46 px | 100% / 0 / 0 | 100% / 0 / 0 | 12.6 | 4.3 | 0.76 | 3.8 |
| snatch3_135 | tiny | 1392 | 0.25 / 0.42 | 3.0 / 13 px (0.02 / 0.07 r) | 1046: 98.9% / 0.1% / 1.1% | 40: 100% / 0 / 0 | 16.2 | 3.6 | 0.58 | 3.7 |
| snatch3_135 | base+ | 1392 | | 3.0 / 14 px | 98.9% / 0.1% / 1.1% | 100% / 0 / 0 | 12.9 | 1.1 | 0.76 | 3.5 |
| tempo_cj1 | tiny | 1485 | 0.49 / 0.73 | 8.4 / 58 px (0.05 / 0.33 r) | 758: 99.9% / 0.1% / 0 | 87: 98.9% / 1.1% / 0 | 15.9 | 0.8 | 0.58 | 3.7 |
| tempo_cj1 | base+ | 1485 | | 8.5 / 57 px | 99.9% / 0.1% / 0 | 98.9% / 1.1% / 0 | 13.1 | 1.0 | 0.76 | 3.6 |
| jerk_011804 | tiny | 1239 | 0.68 / 0.91 | 5.8 / 48 px (0.04 / 0.32 r) | 399: 0.8% / 73% / 26% | 9: 1 / 1 / 7 frames | 16.6 | 0.8 | 0.58 | 3.5 |
| jerk_011804 | base+ | 1239 | | 5.6 / 46 px | 0.3% / 74% / 26% | 1 / 1 / 7 frames | 12.1 | 1.1 | 0.76 | 3.3 |

How to read it:

- **Agreement** is the distance between the detector's plate centre and the centroid of the
  SAM mask after (a) a morphological opening that removes the bar sleeve, which SAM always
  segments together with the plate, and (b) subtracting the clip's median offset. The
  offset is real and constant-ish (about 50 px sideways in the floor clips): the detector's
  centre is the hub, the mask centroid is the middle of the visible silhouette of a thick
  plate seen obliquely. `fuse_with_hands` already removes slow plate-to-grip offsets, so
  the scatter is what matters. The p90 tail (~0.3 r) is that offset changing as the plate
  goes from the floor to overhead, not jitter. No frame in any clip disagreed by more than 0.5 r
  apart from 0.2–0.5% of frames in snatch2 and the jerk clip.
- **Plausible** = opened-mask area within ±40% of the area around the prompt frame, convex
  and ellipse-shaped. **none** = no mask. **odd** = anything else.
- The jerk clip's "odd" 73% is the area rule misfiring, not drift: the prompt frame had the
  plate partly behind a rack upright, so the fully visible plate later measures 1.4–1.6x.
  Every sampled frame shows the correct plate (`out/jerk_011804/sheet_tiny.jpg`). Its 26%
  "none" are frames where a passer-by filled the picture, plus two stretches near the start
  and end of the clip that were not inspected.
- **Cross-model check** (`out/summary.md`): tiny and base+ plate-disc centroids differ by a
  median 0.2–0.5 px and p99 2–7.5 px over whole clips, max 31 px, never more than 50 px —
  including all the frames the detector missed. Two model sizes drifting identically is
  unlikely, so this supports the visual check. Base+ buys nothing here.
- **Versus the current fallback**: inside reps, on frames where the pipeline had no plate,
  SAM's plate position and the wrist-based one differ by a median 27–49 px and p90
  111–269 px (0.16–0.28 r and 0.64–1.6 r). The height plots show where: the fallback cuts
  off the bottom of the snatch/clean catch, spikes during the jerk drive in `tempo_cj1`,
  and follows the lifter's hands when they walk away from the bar between reps.
- Model load is 1–4 s once warm. The very first forward pass on a fresh install took 53 s
  (MIOpen compiling kernels); it is cached afterwards.

## What the pictures show

Contact sheets: 16 detector-missed frames per clip, green outline = SAM mask, green dot =
plate-disc centroid, magenta cross = fused bar centre from `tracks.npz` (wrist fallback on
these frames), magenta ring = where that implies the plate centre is.

- `out/snatch2/sheet_tiny.jpg`, `out/snatch3_135/sheet_tiny.jpg`, `out/tempo_cj1/sheet_tiny.jpg`:
  correct plate in every tile, through heavy motion blur in the pull, the overhead squat,
  the clean catch and the split jerk. The fallback ring is visibly off the plate in the
  catch frames (by up to about a radius).
- `out/snatch3_135/sheet_tiny_odd.jpg`: a passer-by walks through the frame and covers the
  plate for ~12 frames. SAM returns no mask (one frame has a small stray fragment that the
  area test rejects), then picks the same plate up again, first as a partial mask.
- `out/jerk_011804/sheet_tiny.jpg`: same thing with a person filling the frame during the
  jerk; the plate is re-acquired afterwards with a rack full of identical red plates
  directly behind it. This is the hardest identity test in the set and it passed.
- `out/snatch2/sheet_tiny_far.jpg`, `out/tempo_cj1/sheet_tiny_far.jpg` (far-side plate,
  tiny): identity is kept through every rep, but the far plate starts half hidden behind
  the jerk block, so the mask is only the visible part and its centroid jumps ~70 px when
  the plate comes clear. Area and centroid are not trustworthy under partial occlusion.
- `out/<clip>/height_<model>.png`: detector points, SAM centroid and the current fused
  track over time. In `snatch3_135` SAM follows a second full lift (32–39 s) that the
  analysis did not count as a rep, where the fused track is mostly wrist-based.
- `out/<clip>/prompt_sam_<model>.jpg`: the prompt box and the mask it produced.

## Failure modes seen

- No identity switch to a rack plate or to the other bar plate in any of the 11 runs.
- Fully hidden plate: SAM reports nothing and recovers. Good behaviour; the gap still needs the existing fallback.
- Partially hidden plate (passer-by edge, lifter's arm, jerk block, frame edge at the top
  of the jerk in `tempo_cj1`): mask shrinks to the visible part, centroid shifts by up to
  ~0.4 r. Needs gating on area, or an ellipse fit to the outer rim instead of a centroid.
- The mask always includes the bar sleeve, sometimes a length of bar or a bit of rack behind
  it ("small" took in a longer piece of bar than tiny/base+ on ~340 frames of snatch2, and on
  one frame its plate centre jumped 580 px). The opening step removes this; a raw-mask centroid is ~0.25 r off.
- Not tested: plate leaving the frame completely, bar changes between reps (plates added),
  camera moved mid-clip, non-red or steel plates, other gyms. Four clips, one lifter, two camera set-ups.

## Verdict

Worth integrating, as an optional offline pass that fills detector gaps — not as a
replacement for the detector (it needs the detector for the prompt and for the hub centre)
and not on the default path.

Main risk: packaging, not accuracy. It needs PyTorch (the ROCm wheel set is ~4.8 GB in this
venv and AMD-on-Windows only works through this specific build), while the rest of the
project is ONNX Runtime + DirectML. An ONNX export of the SAM 2 video predictor for
DirectML was not attempted and is not an official path. The accuracy risk is the small
sample: 4 clips, and partial occlusion handling is unsolved.

### What integration would look like

- Where: `barbell.track_bar`, after `plates` are chosen and before `fuse_with_hands`. For
  each plate track, prompt SAM 2 at its best detection (prefer a frame where the box is not
  overlapped by another detection or the lifter), propagate both ways, convert masks to
  centres (fill, open, centroid), and write them into `BarTrack.xy_px` only where
  `conf <= 0.5`, with a confidence between `carried_conf` (0.35) and a detection (say 0.6
  so they count as "plate seen"), leaving `radius_px`/`aspect` to the detector.
  `fuse_with_hands` then needs no change: its slow-offset step absorbs the hub-vs-centroid offset.
- Gate each SAM frame: area within ±40% of a running median, shape convex/elliptical,
  object score > 0, and position within ~0.6 r of the local plate-minus-grip offset (the
  same test as `drop_inconsistent`). Rejected frames keep today's wrist fallback.
- Cost per clip (tiny, ~1500 frames, GPU shared): ~95–120 s per plate for propagation at
  14–17 fps, ~0.6 GB VRAM, ~3.7 GB RAM, plus 1–4 s model load. Both plates in one pass
  (two objects) was not measured. It also needs random access to frames for the backward
  pass: a half-res JPEG cache (~150 MB per clip) or ~2.3 GB of uint8 frames in RAM.
  Restricting propagation to windows around reps would cut the cost by roughly half.
- Not tried: EdgeTAM, the large checkpoint, full-resolution frames, CPU timing.
