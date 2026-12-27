# body3d — optional 3D body-pose pass

Joint angles measured in the image plane are wrong when the camera is not side-on. This optional
pass runs a monocular 3D human-mesh model on the lifter and returns 3D joint positions, so hip,
knee and trunk angles can be computed in 3D instead.

It is a separate worker with its own Python environment (PyTorch plus the model code, about 5 GB)
so the main install stays small. Nothing here is needed unless you turn the 3D pass on.

| File | What it is |
| --- | --- |
| `install.py` | Creates the environment and downloads the model code and weights. |
| `worker.py` | Reads a video and per-frame person boxes, writes 3D joints. Called as a subprocess. |

## Model and licences

The model is [NVIDIA GEM-X](https://github.com/NVlabs/GEM-X) Body Pose (single image, pinned to
commit `4aef145`) with the [SOMA-X](https://huggingface.co/nvidia/SOMA-X) body model.

| Piece | Licence |
| --- | --- |
| GEM-X code | Apache-2.0; a few files carry other notices (see `ATTRIBUTIONS.md` in its repository) |
| GEM-X weights | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |
| SOMA-X code and assets | Apache-2.0 |

**Nothing is bundled with this repository.** `install.py` downloads the code and weights from their
publishers to your machine, anonymously; no account or token is needed or used. Read the licences
above before using the output commercially.

## Install

Needs Python 3.12, plus [`uv`](https://docs.astral.sh/uv/) and `git` on PATH. `install.py` uses only
the standard library, so any Python 3.12 can run it:

```bash
python tools/body3d/install.py            # add --dry-run to see what it would do
```

It is safe to re-run: steps that are already complete are skipped, and it prints the total download
size before downloading anything.

| Option | Default | Meaning |
| --- | --- | --- |
| `--venv DIR` | `tools/body3d/.venv` | where the environment goes |
| `--home DIR` | `$OLY_COACH_BODY3D_HOME`, else `tools/body3d/home` | where the GEM-X checkout and weights go |
| `--torch-index URL`, `--torch-packages ...` | AMD ROCm build for RX 7000-series on Windows; plain `torch torchvision` from PyPI elsewhere | which PyTorch to install |
| `--dry-run` | off | report only |

On Windows with a different GPU, pass your own `--torch-index` / `--torch-packages` (for example a
CUDA build for NVIDIA). On any machine without a supported GPU the worker runs on the CPU, slowly.

Sizes: 3.7 GB of weights and assets, about 140 MB of source, about 5.4 GB for the environment with
the ROCm PyTorch build.

## Running the worker

```bash
<venv python> tools/body3d/worker.py --video VIDEO --boxes boxes.npz --out body3d.npz \
    [--device auto|gpu|cpu] [--batch 8] [--focal-px F]
```

Input `boxes.npz`:

- `frames` int (M,) — source-video frame indices to process, strictly increasing
- `boxes` float (M, 4) — the person's box `x0, y0, x1, y1` in pixels for each of those frames

Output `body3d.npz` (written to a temporary file, then renamed):

- `frames` int (M',) — the frames that succeeded
- `joints` float32 (M', 15, 3) — positions in metres in the camera frame, OpenCV convention
  (x right, y down, z forward)
- `names` — joint order: `l_shoulder r_shoulder l_elbow r_elbow l_wrist r_wrist l_hip r_hip l_knee
  r_knee l_ankle r_ankle l_toe r_toe head`
- `up` float (3,) — the vertical in that frame, `[0, -1, 0]` (camera assumed level)
- `model` str, `focal_px` float

Joints are joint centres of the model's skeleton: shoulder = start of the upper arm, hip = hip joint,
knee, ankle, toe = ball of the foot, elbow, wrist, head = top of the head.

Stdout carries only progress lines `body3d: <done>/<total>` and a final
`body3d: done <seconds>s on <device>`. The worker's own messages on stderr start with `body3d:`;
the model libraries also print start-up notices there. Exit codes: 0 success, 2 bad input or a
run-time failure, 3 environment or weights missing (run `install.py`).

The worker looks for the GEM-X checkout and weights in `$OLY_COACH_BODY3D_HOME`, else
`tools/body3d/home`, else `experiments/body3d`.

A frame with an unusable box, or one the model fails on, is left out of the output and named on
stderr; the run still succeeds if at least one frame works.

## Speed

Measured on an AMD Radeon RX 7900 XT (20 GB) on Windows 11 with the ROCm PyTorch build, 1080x1920
video, 88 frames, while the GPU was shared with another job (so these are on the slow side):

| | Whole run, 88 frames | Per frame after start-up |
| --- | --- | --- |
| `--batch 1` | 53 s | ~0.43 s |
| `--batch 8` (default) | 22–25 s | ~0.10 s |
| `--batch 16` | 20–22 s | ~0.07 s |

Start-up (loading the model and the first GPU call) is about 15 s of each run. Peak GPU memory is
5.1 GiB at batch 8 and 5.4 GiB at batch 16; peak RAM about 4 GB. Batching changes the output by
less than 0.002 mm. On the CPU the model took about 26 s per frame.

Batching helps this much because on a non-NVIDIA GPU the body model runs through its PyTorch
implementation, which has a large fixed cost per call (see below).

## Known limits

- **Checked against motion capture on unloaded squats only** (`testbed/validate_body3d.py`, 108 squats
  from REHAB24-6). Mean absolute error over all views: knee 5.5°, hip 5.9°, ankle 4.7°. Trunk lean is
  under-read, by 11° on average at the bottom of the squat. Nothing with a bar and plates in front
  of the body has been checked.
- **The camera is assumed level**: `up` is always `[0, -1, 0]`. A tilted phone tilts the trunk angle
  by the same amount. Knee and hip angles do not depend on it.
- **Camera intrinsics are assumed**: focal length = the longer image side in pixels, principal point
  at the image centre, unless `--focal-px` is given. `oly-coach` gives the one it uses for the rest of the clip, 0.86 of
  that side by default. It sets how far away the joints are; the angles moved by 1.1° at most between the two on 52
  frames of a snatch and a back squat. Lens distortion is ignored.
- **Each frame is estimated independently.** There is no temporal smoothing here, and limb lengths
  vary by a few millimetres from frame to frame. Smooth the angles downstream.
- **Sensitive to the crop on hard frames.** Changing the box padding slightly moved the far-side knee
  by up to 5° on one motion-blurred frame; most frames moved by under 1°.
- **Occluded limbs are guessed.** A hidden far arm gets a plausible pose, not a measured one.
- **Tested on Windows 11 with an AMD GPU only.** Linux, NVIDIA and CPU-only installs are untested.
- **AMD GPUs use a slower code path.** The body model's default kernels (NVIDIA Warp) run only on
  NVIDIA CUDA or the CPU, so the worker selects the model's PyTorch implementation at run time when
  no NVIDIA GPU is present.
