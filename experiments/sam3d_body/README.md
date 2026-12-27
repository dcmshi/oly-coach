# sam3d_body — does Meta's SAM 3D Body read the trunk better than GEM-X?

The optional 3D body pass (`tools/body3d`) uses NVIDIA GEM-X. Against motion capture its knee, hip
and ankle angles are good, but at the bottom of a squat it reads the trunk 8 to 16° more upright than
it is. This tests whether [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) (ViT-H
backbone, code at commit `b5c765a`) does better.

**Answer: not on the trunk.** It has the same error there (10.9° against 11.4° at the bottom, a
difference within noise). It is better on knee, hip and ankle, by 1 to 2°. It is not integrated:
trunk lean was the reason to add a second model, and its weights are gated.

| File | What it is |
| --- | --- |
| `worker.py` | Runs the model. Same command line, input and output file as `tools/body3d/worker.py`. |
| `compare.py` | Both models against motion capture, side by side. |
| `lifts.py` | Both models on lifts with a bar, where there is no ground truth. |

`out/`, `checkpoints/`, `third_party/` and the environment are git-ignored.

## Against motion capture

108 unloaded squats, nine recordings, two cameras (REHAB24-6), 10,450 frames inside the lifts; same
squats, boxes, assumed focal length and scoring for both models. Degrees; GEM-X → SAM 3D Body.

| | Side | Half-profile | Front | All |
| --- | --- | --- | --- | --- |
| Knee, mean abs. error | 5.7 → **2.8** | 4.8 → **3.4** | 6.7 → 6.0 | 5.5 → **3.9** |
| Hip, mean abs. error | 5.3 → **3.4** | 5.1 → 4.0 | 8.2 → **5.5** | 5.9 → **4.2** |
| Ankle, mean abs. error | 3.6 → 2.5 | 4.9 → 3.4 | 5.5 → 4.9 | 4.7 → 3.6 |
| Trunk lean at the bottom, bias | −7.7 → −7.4 | −11.1 → −10.6 | −15.9 → −15.1 | −11.4 → −10.9 |
| Trunk lean at the bottom, bias, raw | −5.0 → −5.7 | −10.2 → −9.2 | −15.3 → −12.1 | −10.2 → −9.0 |
| Shin lean at the bottom, bias | −2.7 → −4.6 | −9.4 → −8.2 | −10.9 → −5.3 | −8.1 → −6.5 |
| Shin lean at the bottom, bias, raw | −7.6 → −7.3 | −15.6 → −12.9 | −15.7 → −11.9 | −13.6 → −11.2 |

Bias is estimate minus motion capture; minus means too upright. `raw` is from the model's vertical,
the other rows are from each person's standing posture, which is what the analysis uses.

Difference in absolute error, SAM 3D Body minus GEM-X, with a 95% interval from resampling the nine
recordings: knee −1.6° [−2.4, −0.7], hip −1.6° [−2.3, −1.1], ankle −1.2° [−2.2, −0.3]; trunk at the
bottom −0.6° [−2.5, +1.3], and raw −1.1° [−2.1, −0.2].

| | GEM-X | SAM 3D Body |
| --- | --- | --- |
| Left-right difference (motion capture itself: 3.6°) | 4.9° | 3.3° |
| Knee jitter (std of raw minus smoothed) | 0.38° | 0.28° |
| Largest one-frame knee step | 14.1° | 14.3° |
| Frames without a result, of 15,156 | 0 | 0 |

**Where SAM 3D Body is worse:** shin lean from the side (mean error 5.2° against 4.4°, at the bottom
7.0° against 4.7°), raw trunk lean from the side (4.3° against 3.7°), the hip at the bottom from the
side (5.3° against 4.9°) and the ankle at the bottom from the front (7.7° against 7.2°).

### Why the trunk does not improve

Checked, and not the cause:

- **Which joints define the trunk.** On the first 13 recording-and-camera pairs, seven other lines
  through SAM 3D Body's skeleton (neck, acromion, collarbones, spine) gave the same error or up to 3°
  more.
- **The assumed focal length.** Both workers assume the longer image side (1920 px). Fitting the
  cameras to the motion capture gives roughly 2200 to 3700 px, and level to within 4°. With 2700 px
  the trunk error at the bottom shrinks by about 1° from the half-profile and the front and not at
  all from the side (144 frames, all recordings). GEM-X gained 1 to 2° on the one recording tried.
- **Running the body decoder only.** The publisher's full pipeline, with the hand decoders, moves the
  trunk at the bottom by 0.2° or less (same 144 frames).

What is left is common to both models: the more the lean points along the line of sight, the more of
it they miss. The motion capture is not perfect either: its own standing trunk angle runs from about
−10° to +13° between people, which neither model follows, and which is part of the 6 to 8° left from
the side.

**A lead that does better than either model.** With a level camera, the height of the trunk in the
image (hip to shoulder, from the 2D keypoints) shrinks with the cosine of its lean whichever way the
person faces. Taking standing as zero, for the same 108 squats at the bottom:

| | GEM-X | SAM 3D Body | Foreshortening |
| --- | --- | --- | --- |
| Side | −4.7 (5.2) | −6.2 (6.3) | +2.0 (5.1) |
| Half-profile | −10.2 (10.2) | −9.6 (9.6) | +3.0 (5.3) |
| Front | −14.2 (14.2) | −16.3 (16.3) | +5.2 (5.9) |

Bias, with the mean absolute error in brackets; all three zeroed on the same standing frames, so the
model columns differ a little from the table above. It is unsigned, blind to small leans, and fails
when the lifter moves towards the lens or lifts the shoulders: in the clean it read 0 to 6° in the
catch, where both models read 21 to 23°. It would need work before the analysis could use it.

## Lifts with a bar

Three phone clips filmed 36 to 47° off side-on, 11 reps, 1,361 frames. No ground truth, so this only
says whether the models are steady and agree.

- Neither model lost a frame, and neither was ever more than 7° from its own smoothed knee or hip
  curve. The bar and plates in front of the body broke neither. (A gap in one squat rep is in both:
  the 2D pose lost the lifter there, so there was no box to give either model.)
- Curves through a rep have the same shape (knee r ≥ 0.994, trunk r ≥ 0.96). Mean difference: knee 3
  to 4.5°, hip 4 to 7°, trunk 1.6 to 2.8°, shin 2 to 3°. SAM 3D Body reads the hip 2 to 7° more bent.
- Trunk at the bottom of the back squats: GEM-X 23 to 25°, SAM 3D Body 25 to 27°, foreshortening 28
  to 31°. Front squats: 26 to 27°, 21 to 22° and 24 to 25°. So it leans the trunk more in one lift
  and less in the other.
- Projected into the image, SAM 3D Body's joints land closer to the 2D keypoints (shoulder 0.7 to
  1.1% of the lifter's height against 1.4 to 1.9%, ankle 0.6 to 0.7% against 1.3 to 1.7%; hips about
  the same, 2.0 to 2.3%), and its left and right legs differ less (3.0 to 5.4° against 3.5 to 7.0°).
- The image-plane knee angle at the bottom of the squats is within 5° of both models, so it does not
  separate them. On the motion capture set it was 24° off from the half-profile, so it is a weak
  referee at these camera angles anyway.

## Running it

Works on Windows 11 with an RX 7900 XT and the same ROCm PyTorch build as `tools/body3d`. Nothing had
to be patched: no CUDA-only operators, no detectron2, no detector, segmenter or field-of-view model
(the boxes come from the project's own pose, the focal length is assumed), no DINOv3 with the ViT-H
weights. `pytorch-lightning`, `yacs`, `timm`, `roma`, `einops` and `braceexpand` are needed only
because the model code imports them. MIOpen prints warnings about missing tuning files; harmless.

Two of about 30 runs died with `hipErrorLaunchFailure`, each at the moment Windows logged a GPU timeout
(LiveKernelEvent 141). The GPU was shared with training jobs, and the same event was logged on this
machine long before this model was installed. Running again worked.

| | GEM-X | SAM 3D Body |
| --- | --- | --- |
| Per frame, batch 8 | about 0.1 to 0.3 s | 0.07 to 0.33 s, 0.12 s typical |
| Whole run, two clips of 694 frames, one model after the other | 211 s, 287 s | 81 s, 151 s |
| Whole run, one clip of 240 frames, alternating, twice | 148 s, 196 s | 134 s, 161 s |
| Peak GPU memory | 5.1 GiB (its README) | 3.4 GiB |
| Disk: environment + weights + source | 5.2 + 3.4 + 0.1 GB | 4.6 + 2.3 + 0.05 GB |

The GPU was shared throughout, so take the times as "not slower", not as a ratio. Loading takes 7 to
10 s, and over a minute at worst when the machine is busy or the files are not in the disk cache.

```bash
uv venv --no-config experiments/.venv-sam3d --python 3.12
PY=experiments/.venv-sam3d/Scripts/python.exe
uv pip install --no-config --python $PY --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  "torch[device-gfx1100]==2.15.0+rocm10.2.0" "torchvision[device-gfx1100]==0.29.2+rocm10.2.0"
uv pip install --no-config --python $PY opencv-python-headless numpy roma timm yacs omegaconf einops \
  pytorch-lightning braceexpand
git clone https://github.com/facebookresearch/sam-3d-body experiments/sam3d_body/third_party/sam-3d-body
git -C experiments/sam3d_body/third_party/sam-3d-body checkout b5c765a0d89d789985e186d396315e7590887b94
# Weights: request access at huggingface.co/facebook/sam-3d-body-vith, wait for approval, log in with
# `hf auth login`, then:
hf download facebook/sam-3d-body-vith --local-dir experiments/sam3d_body/checkpoints/sam-3d-body-vith

uv run --no-sync python testbed/validate_body3d.py data/validation/rehab24-6 --out runs/validate_body3d \
  --reps 3 --worker experiments/sam3d_body/worker.py --worker-python $PY --tag sam3d
uv run --no-sync python experiments/sam3d_body/compare.py data/validation/rehab24-6 --out runs/validate_body3d
uv run --no-sync python experiments/sam3d_body/lifts.py --clip NAME VIDEO RUN_DIR
```

`compare.py` needs the GEM-X results from the same command without the last three options.

## Licence

Code and weights are both under Meta's SAM License (November 19, 2025 version read). This is a
reading of it, not legal advice.

- Use, copying, modification and redistribution are allowed, free of charge; commercial use is not
  excluded.
- Anything redistributed, derivatives included, must stay under the same agreement with a copy of it.
  So neither the weights nor any of the model's code may go into this repository under its own
  licence. `worker.py` only imports the code.
- Published research using it must acknowledge it.
- Not allowed: military, weapons, nuclear and espionage uses, anything against trade controls, and
  reverse engineering.
- The user indemnifies Meta against third-party claims from their use, loses the licence by suing over
  it, and must delete everything if it ends. Meta can change the terms, and continued use accepts them.
- The weights are gated. Each user asks Meta for access with their name, date of birth, country and
  affiliation, and waits for approval.

An optional pass that never bundles anything would be allowed, but not on GEM-X's terms: GEM-X's code
is Apache-2.0 and its weights download without an account.

## Not tested

The DINOv3 weights (Meta's own table puts them within 1.5 mm of ViT-H), prompting the model with
the 2D keypoints or a mask, CPU, NVIDIA, Linux.
