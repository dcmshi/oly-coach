# body3d — monocular 3D body mesh for view-independent joint angles (feasibility spike)

Question: can a 3D human-mesh model run on this machine (Windows 11, Radeon RX 7900 XT, ROCm
PyTorch) and give hip / knee / trunk angles that do not depend on the camera angle?

**Answer: yes, with NVIDIA GEM-X, as an optional offline pass.** SAM 3D Body is blocked (gated weights).
Nothing here is integrated into `src/`.

## What was tried

| Candidate | Outcome |
| --- | --- |
| SAM 3D Body (Meta) | **Blocked.** `facebook/sam-3d-body-dinov3` and `-vith` are gated on Hugging Face (`gated: manual`): needs an HF login and an access request approved by Meta. Not attempted further. |
| GEM-X (NVIDIA), commit `4aef145` | **Works on the GPU.** All weights and SOMA body-model assets download anonymously. No SMPL/SMPL-X files, detectron2, xformers, pytorch3d, custom CUDA ops or TensorRT needed. |

Two GEM-X modes were run on rep 1 of `runs/w1d2/PXL_20251017_005210921.TS` (source frames 233–320):

- **Body Pose** (`pose-video`): one frame at a time, camera-frame mesh. Person box supplied from the
  project's existing keypoints, so no detector is needed.
- **Body Motion** (`motion-video --camera-mode static`): temporal model, gravity-aligned world frame,
  fixed bone lengths, contact/IK post-processing.

## Install problems and how they were handled

1. **NVIDIA Warp has no ROCm back end.** SOMA-X (the body model) defaults to Warp kernels;
   `wp.device_from_torch(cuda:0)` raises `IndexError` on AMD. SOMA ships a dense-PyTorch
   implementation of the same steps, so `rocm_shim.py` selects it at run time (no upstream source
   edited). Cost: the geometry step is ~0.3 s/frame instead of being negligible.
2. **`gem[video]` did not install onnxruntime.** The project `pyproject.toml` has a uv override that
   drops plain `onnxruntime` on Windows, and uv applies it to any command run inside the repo. Fixed
   with `uv pip install --no-config onnxruntime` into this spike's own venv.
3. **No ffmpeg on PATH** (needed by `motion-video`). Used the binary bundled with `imageio-ffmpeg`,
   copied to `experiments/body3d/bin/ffmpeg.exe` and prepended to PATH for the run only.
4. **Supplied boxes need intrinsics.** Used GEM's own default (`fx = fy = 1920`, principal point at
   the image centre). The phone's real focal length was not calibrated.
5. Open3D mesh rendering is Linux-only upstream; `render_overlay.py` draws the overlay with OpenCV.

## Reproduce

```bash
cd experiments
uv venv .venv-body3d --python 3.12
uv pip install --python .venv-body3d/Scripts/python.exe --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  "torch[device-gfx1100]==2.15.0+rocm10.2.0" "torchvision[device-gfx1100]==0.29.2+rocm10.2.0"
git clone --depth 1 https://github.com/NVlabs/GEM-X body3d/vendor/GEM-X
uv pip install --no-config --python .venv-body3d/Scripts/python.exe -e body3d/vendor/GEM-X \
  "onnxruntime>=1.20,<2" matplotlib imageio-ffmpeg psutil

# weights (anonymous): into body3d/checkpoints/gemx and body3d/checkpoints/soma
#   nvidia/GEM-X: body_s240000.ckpt body_config.json vitpose.pth motion_native77_e774_s292175.ckpt
#                 motion_stats_raw.npz body_video_native77.yaml
#   nvidia/SOMA-X @ v0.3.3: SOMA_neutral.npz SOMA_template_rig.usda SOMA_procedural_transforms.json correctives_model.pt
#   YOLOX person detector (Body Motion only): end2end.onnx from the OpenMMLab zip named in
#   vendor/GEM-X/docs/PRETRAINED_MODELS.md -> checkpoints/gemx/yolox_humanart.onnx
#   ffmpeg (Body Motion only): copy imageio_ffmpeg.get_ffmpeg_exe() to body3d/bin/ffmpeg.exe

cd ..
.venv/Scripts/python.exe experiments/body3d/prep_2d.py          # project venv: boxes, 2D angles, meta
echo '{"intrinsics": [[1920,0,540],[0,1920,960],[0,0,1]]}' > experiments/body3d/out/intrinsics.json
PY=experiments/.venv-body3d/Scripts/python.exe; B=experiments/body3d
$PY $B/run_gem.py pose-video --task body --input "<video>" --boxes $B/out/boxes.json \
  --intrinsics $B/out/intrinsics.json --release body --checkpoint $B/checkpoints/gemx/body_s240000.ckpt \
  --soma-assets $B/checkpoints/soma --device cuda --output $B/out/pose_gpu.pt
PATH="$PWD/$B/bin:$PATH" $PY $B/run_gem.py motion-video --task body --input "<video>" \
  --config $B/checkpoints/gemx/body_video_native77.yaml --start 7.78 --duration 3.0 --camera-mode static \
  --device cuda --postprocess --soma-assets $B/checkpoints/soma --output $B/out/motion_gpu.pt
cd $B                                                            # the scripts below import rocm_shim
../.venv-body3d/Scripts/python.exe motion_fk.py
../.venv-body3d/Scripts/python.exe angles3d.py                                  # Body Pose
../.venv-body3d/Scripts/python.exe angles3d.py --motion out/motion_joints.npz --tag motion
../.venv-body3d/Scripts/python.exe render_overlay.py
../.venv-body3d/Scripts/python.exe render_overlay.py --motion out/motion_joints.npz --tag motion --frames 263 278 296
../.venv-body3d/Scripts/python.exe bench_pose.py --device cuda
```

`<video>` is the `path` in `data/pose/index.json` for the clip stem (also written to `out/meta.json`).

## Speed and memory (GPU shared with another job — treat as pessimistic)

| | GPU (ROCm) | CPU |
| --- | --- | --- |
| Body Pose load | 8 s, plus ~20 s one-off warm-up on the first frame | 2 s, first frame 36 s |
| Body Pose per frame | 0.4–0.8 s (network ~0.09 s, SOMA geometry in PyTorch fallback ~0.3 s) | ~26 s (4 frames measured) |
| Body Pose, 88 frames end to end | 99 s | not practical |
| Body Motion, 3 s clip (90 frames) end to end | 83 s | not run |
| Peak VRAM | 5.1 GiB (Pose), 3.4 GiB (Motion) | – |
| Peak RAM | 4.0 GiB (Pose), 5.3 GiB (Motion) | 6.2 GiB |

Disk: 7.5 GB of weights/assets, 5.4 GB venv.

## Angles: 2D (current) vs 3D, rep 1

Conventions match `oly_coach.kinematics.JointAngles`: knee = hip–knee–ankle, hip = shoulder–hip–knee
(180 = straight), trunk = hip→shoulder lean from vertical, + forward. Left / right. 3D values are
6 Hz low-passed. The model puts the camera ~50° off side-on.

| Event (frame) | Knee 2D | Knee 3D Pose | Knee 3D Motion | Hip 2D | Hip 3D Pose | Hip 3D Motion | Trunk 2D | Trunk 3D Pose | Trunk 3D Motion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| liftoff (263) | 86 / 95 | 77 / 84 | 82 / 85 | 61 / 70 | 56 / 60 | 59 / 60 | 47 / 37 | 49 / 47 | 52 / 51 |
| peak velocity (284) | 165 / 167 | 153 / 151 | 156 / 157 | 169 / 177 | 168 / 166 | 169 / 163 | 2 / −10 | −6 / −8 | −2 / −3 |
| catch (296) | 113 / 123 | 103 / 109 | 105 / 110 | 132 / 145 | 134 / 138 | 138 / 136 | 10 / 0 | 2 / −2 | 2 / 0 |
| recovery end (313) | 177 / 171 | 174 / 166 | 178 / 167 | 172 / 175 | 168 / 166 | 164 / 168 | 9 / −4 | −2 / −9 | −2 / −7 |

- **Left/right agreement** (mean |L−R| over the rep): 2D knee 9.3°, hip 11.3°, trunk 10.0°;
  Motion 3.4°, 2.3°, 1.9°; Pose 5.5°, 3.1°, 2.3°. In 2D the "trunk" differs by 10–13° depending on
  which shoulder/hip is used, which cannot be true of one rigid trunk; in 3D both sides agree.
- **Plausibility**: standing knee 174–178° (left), deep-ish flexion at the catch (103–110°, a power
  clean), trunk ~50° forward at liftoff and within a few degrees of vertical when standing. The right
  knee reads 166–167° at "recovery end" because the lifter is still stepping the right foot in at
  that frame (visible in `overlay_pose_313.jpg`); it reaches 177° a few frames later.
- **Not verified**: there is no ground truth. The 3D knee at peak velocity (151–157°) is ~10° more
  flexed than the 2D value; which is right is unknown.
- **Vertical**: Body Pose is camera-frame, so trunk lean assumes the phone is level (up = −Y).
  Body Motion predicts a gravity-aligned world frame and puts the camera 1.6° from level here, so
  the assumption held for this clip. Fitting a ground plane to the predicted foot joints did *not*
  work (24° off; dashed line in the Pose plot).
- **Jitter** (std of raw minus 6 Hz low-pass over the rep): Pose knee 0.9–1.3°, hip 0.6–0.8°, trunk
  0.4°; Motion knee 0.4–0.5°, hip 0.2°, trunk 0.2°. The clip has no truly still segment in the
  window (the lifter is setting up before liftoff and stepping after recovery), so the "standing"
  numbers printed by `angles3d.py` include real movement.
- **Bone lengths**: Pose re-estimates the body each frame (thigh 0.406 ± 0.008 m); Motion holds them
  fixed (0.384 m).

## Failure modes looked at (overlays in `out/overlay_*.jpg`)

- Plates in front of the shins/thigh at liftoff, bar across the torso: mesh stays on the body.
- Far arm hidden behind the torso (rear-quarter view): arm is hallucinated plausibly; not used for
  hip/knee/trunk.
- Motion blur in the pull (frames 272–284): no visible degradation of legs/trunk.
- A second person walks behind the lifter: with supplied boxes the lifter is always the one fitted.
  Body Motion's own detector picked the lifter here (largest box), but that is not guaranteed.
- One clip, one rep, one view. No failure seen is not the same as no failures.

## Outputs

- `out/angles_2d_vs_3d_pose.png`, `out/angles_2d_vs_3d_motion.png` — angle curves
- `out/overlay_pose_{263,272,278,284,290,296,313}.jpg`, `out/overlay_motion_{263,278,296}.jpg`
- `out/summary_pose.json`, `out/summary_motion.json`, `out/angles3d_*.npz`, `out/angles2d.npz`
- `out/pose_gpu.pt`, `out/motion_gpu.pt`, `out/motion_joints.npz` — raw model output

## Licences (for an MIT repo that never bundles weights)

- GEM-X code: Apache-2.0, with some files under OpenMDW-1.1 and an attribution to SAM 3D Body under
  the SAM License (`vendor/GEM-X/ATTRIBUTIONS.md`). Use it as an optional dependency the user
  installs; do not vendor it.
- GEM-X weights: NVIDIA Open Model License; the model card says commercial use is allowed. The user
  downloads them.
- SOMA-X assets and `py-soma-x`: Apache-2.0. `warp-lang`: Apache-2.0.
- YOLOX HumanArt detector (Body Motion only): OpenMMLab download; its training-data terms were not
  checked. Body Pose with the project's own boxes avoids it.
- The joint-angle code here was written from the geometry; nothing was taken from `movalytics`.
