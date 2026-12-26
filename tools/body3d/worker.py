"""3D body pose worker: per-frame 3D joints for one tracked person in a video.

Run with the python of the 3D environment created by install.py:

    python tools/body3d/worker.py --video VIDEO --boxes boxes.npz --out body3d.npz
                                  [--device auto|gpu|cpu] [--batch N] [--focal-px F]

Input  boxes.npz : frames int (M,)   sorted source-video frame indices to process
                   boxes  float (M,4) person box x0,y0,x1,y1 in pixels for those frames
Output body3d.npz: frames int (M',)  frames that succeeded, sorted
                   joints float32 (M',15,3) camera-frame positions in metres, OpenCV
                          convention (x right, y down, z forward), order = `names`
                   names  str (15,)
                   up     float (3,)  vertical in that frame; [0,-1,0] = camera assumed level
                   model  str, focal_px float

The model is NVIDIA GEM-X Body Pose (single image, supplied boxes, no person detector).
Nothing is downloaded here; install.py fetches the code and weights.

Stdout carries only `body3d: <done>/<total>` progress lines and a final
`body3d: done <seconds>s on <device>`. Stderr carries this script's messages (prefixed
`body3d:`) and whatever the model libraries print.

Exit codes: 0 ok, 2 bad input or run-time failure, 3 environment/weights missing (run install.py).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import tempfile
import time
from pathlib import Path

MODEL_NAME = "GEM-X body pose 4aef145"

# Output joint -> joint of the model's 77-joint SOMA skeleton. "Arm" is the shoulder joint
# (start of the upper arm), "Leg" the hip joint, "Shin" the knee, "Foot" the ankle,
# "ToeBase" the ball of the foot, "ForeArm" the elbow, "Hand" the wrist, "HeadEnd" the top
# of the head.
JOINT_MAP = (
    ("l_shoulder", "LeftArm"), ("r_shoulder", "RightArm"),
    ("l_elbow", "LeftForeArm"), ("r_elbow", "RightForeArm"),
    ("l_wrist", "LeftHand"), ("r_wrist", "RightHand"),
    ("l_hip", "LeftLeg"), ("r_hip", "RightLeg"),
    ("l_knee", "LeftShin"), ("r_knee", "RightShin"),
    ("l_ankle", "LeftFoot"), ("r_ankle", "RightFoot"),
    ("l_toe", "LeftToeBase"), ("r_toe", "RightToeBase"),
    ("head", "HeadEnd"),
)  # fmt: skip

# The model was trained on square crops about 1.2x a person-detector box.
CROP_ENLARGE = 1.2

BODY_CHECKPOINT = "checkpoints/gemx/body_s240000.ckpt"
SOMA_DIR = "checkpoints/soma"
SOMA_FILES = ("SOMA_neutral.npz", "SOMA_template_rig.usda", "SOMA_procedural_transforms.json", "correctives_model.pt")
VENDOR_DIR = "vendor/GEM-X"

EXIT_FAIL, EXIT_ENV = 2, 3


class EnvironmentMissing(Exception):
    """The 3D environment or its weights are absent or incomplete."""


def find_home() -> Path:
    """$OLY_COACH_BODY3D_HOME, else tools/body3d/home, else the original experiment folder."""
    env = os.environ.get("OLY_COACH_BODY3D_HOME")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve().parent
    if (here / "home").is_dir():
        return here / "home"
    return here.parents[1] / "experiments" / "body3d"


def check_home(home: Path) -> None:
    missing = [p for p in (BODY_CHECKPOINT, *(f"{SOMA_DIR}/{f}" for f in SOMA_FILES)) if not (home / p).is_file()]
    if missing:
        raise EnvironmentMissing(f"missing in {home}: {', '.join(missing)}")


def import_model_code(home: Path):
    """Import torch and GEM-X; fall back to the vendored checkout if GEM-X is not installed."""
    try:
        import torch
    except ImportError as exc:
        raise EnvironmentMissing(f"PyTorch is not importable in this python ({exc})") from exc
    try:
        import warp

        warp.config.quiet = True  # keep its start-up banner off stdout
    except ImportError as exc:
        raise EnvironmentMissing(f"NVIDIA Warp is not importable in this python ({exc})") from exc
    try:
        import gem  # noqa: F401
    except ImportError:
        vendor = home / VENDOR_DIR
        if not (vendor / "gem").is_dir():
            raise EnvironmentMissing(f"GEM-X is not installed and {vendor} does not exist") from None
        sys.path.insert(0, str(vendor))
    try:
        import soma  # noqa: F401
        from gem.inference.pose import load_predictor
        from gem.motion.frontend.joint_sets import SOMA77_JOINT_NAMES
    except ImportError as exc:
        raise EnvironmentMissing(f"GEM-X or one of its dependencies is not importable ({exc})") from exc
    return torch, load_predictor, SOMA77_JOINT_NAMES


def use_torch_body_model_without_nvidia_gpu() -> bool:
    """Select SOMA's PyTorch implementation when NVIDIA Warp has no CUDA device.

    The SOMA body model defaults to NVIDIA Warp kernels for skinning and for fitting the
    skeleton to a body shape. Warp only runs on NVIDIA CUDA or the CPU, so on an AMD (ROCm)
    GPU, where PyTorch still calls the device "cuda", those kernels cannot be given the GPU
    tensors. SOMA ships a dense PyTorch implementation of both steps; this selects it by
    changing two constructor defaults at run time. It is a no-op on NVIDIA hardware.
    """
    import functools

    import warp as wp

    wp.config.quiet = True
    wp.init()
    if wp.get_cuda_device_count() > 0:
        return False

    import soma
    from soma.geometry import skeleton_transfer

    layer_init = soma.SOMALayer.__init__

    @functools.wraps(layer_init)
    def layer_init_torch(self, *args, **kwargs):
        if kwargs.get("mode", "warp") == "warp":
            kwargs["mode"] = "torch"
        return layer_init(self, *args, **kwargs)

    soma.SOMALayer.__init__ = layer_init_torch

    transfer_init = skeleton_transfer.SkeletonTransfer.__init__

    @functools.wraps(transfer_init)
    def transfer_init_torch(self, *args, **kwargs):
        kwargs["use_warp_for_rotations"] = False
        return transfer_init(self, *args, **kwargs)

    skeleton_transfer.SkeletonTransfer.__init__ = transfer_init_torch
    return True


@contextlib.contextmanager
def stdout_to_stderr():
    """Send everything written to stdout, including by native libraries, to stderr for a while.

    Stdout is reserved for `body3d:` progress lines; the model libraries print start-up banners.
    """
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def load_boxes(path: str):
    import numpy as np

    with np.load(path) as z:
        if "frames" not in z.files or "boxes" not in z.files:
            raise ValueError("boxes file needs arrays `frames` (M,) and `boxes` (M,4)")
        frames, boxes = np.asarray(z["frames"]).astype(np.int64), np.asarray(z["boxes"], dtype=np.float64)
    if frames.ndim != 1 or boxes.shape != (len(frames), 4):
        raise ValueError(f"expected frames (M,) and boxes (M,4), got {frames.shape} and {boxes.shape}")
    if len(frames) and (np.any(np.diff(frames) <= 0) or frames[0] < 0):
        raise ValueError("`frames` must be non-negative, strictly increasing frame indices")
    return frames, boxes


def square_crops(boxes):
    """x0,y0,x1,y1 -> [centre x, centre y, side], the model's crop format. NaN side if degenerate."""
    import numpy as np

    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    side = np.maximum(w, h) * CROP_ENLARGE
    side[~(np.isfinite(boxes).all(axis=1) & (w > 1) & (h > 1))] = np.nan
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2, side], axis=1)


def save_atomic(out: Path, **arrays) -> None:
    import numpy as np

    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=out.stem + ".", suffix=".tmp.npz")
    os.close(fd)
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def run(args) -> int:
    import warnings

    import numpy as np

    warnings.filterwarnings("ignore")  # library deprecation/beta notices; real failures are reported below
    t_start = time.time()
    frames, boxes = load_boxes(args.boxes)
    if not Path(args.video).is_file():
        raise ValueError(f"video not found: {args.video}")
    if args.batch < 1:
        raise ValueError("--batch must be at least 1")

    home = find_home()
    check_home(home)
    with stdout_to_stderr():
        torch, load_predictor, soma_names = import_model_code(home)
    import cv2

    has_gpu = torch.cuda.is_available()
    if args.device == "gpu" and not has_gpu:
        raise ValueError("--device gpu was requested but PyTorch sees no GPU")
    device = "cuda" if (args.device != "cpu" and has_gpu) else "cpu"
    device_label = f"gpu ({torch.cuda.get_device_name(0)})" if device == "cuda" else "cpu"

    with stdout_to_stderr():
        use_torch_body_model_without_nvidia_gpu()
        predictor, _ = load_predictor(
            str(home / BODY_CHECKPOINT), task="body", release="body", soma_assets=str(home / SOMA_DIR), device=device
        )
    index = {name: i for i, name in enumerate(soma_names)}
    pick = [index[soma] for _, soma in JOINT_MAP]

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {args.video}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Uncalibrated camera: the model's own convention, focal = longer image side, centre principal point.
    focal = float(args.focal_px) if args.focal_px else float(max(width, height))
    intrinsics = torch.tensor([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=torch.float32)
    crops = square_crops(boxes)

    total, done = len(frames), 0
    ok_frames: list[int] = []
    ok_joints: list = []

    def predict(batch_frames, batch_images, batch_crops) -> None:
        """Run one batch; on failure retry its frames one at a time so one bad frame costs only itself."""
        try:
            pred = predictor.predict(batch_images, torch.tensor(np.array(batch_crops), dtype=torch.float32), intrinsics)
            joints = pred.joints_camera[:, pick].float().cpu().numpy()
        except Exception as exc:  # noqa: BLE001 - any model failure is handled per frame
            if device == "cuda":
                torch.cuda.empty_cache()
            if len(batch_frames) == 1:
                print(f"body3d: frame {batch_frames[0]} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                return
            for f, im, c in zip(batch_frames, batch_images, batch_crops):
                predict([f], [im], [c])
            return
        for f, j in zip(batch_frames, joints):
            if np.isfinite(j).all():
                ok_frames.append(int(f))
                ok_joints.append(j.astype(np.float32))
            else:
                print(f"body3d: frame {f} gave non-finite joints", file=sys.stderr)

    pending: tuple[list, list, list] = ([], [], [])
    wanted = {int(f): i for i, f in enumerate(frames)}
    last = int(frames[-1]) if total else -1
    print(f"body3d: 0/{total}", flush=True)
    try:
        # Decode sequentially from the start so indices match a plain frame-by-frame read;
        # frames that are not wanted are grabbed without being decoded to an image.
        for frame_id in range(last + 1):
            if not capture.grab():
                print(f"body3d: video ended at frame {frame_id}, before frame {last}", file=sys.stderr)
                break
            i = wanted.get(frame_id)
            if i is None:
                continue
            ok, bgr = capture.retrieve()
            if not ok or not np.isfinite(crops[i]).all():
                print(f"body3d: frame {frame_id} skipped (unreadable frame or degenerate box)", file=sys.stderr)
                done += 1
                continue
            pending[0].append(frame_id)
            pending[1].append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            pending[2].append(crops[i])
            if len(pending[0]) == args.batch:
                predict(*pending)
                done += len(pending[0])
                pending = ([], [], [])
                print(f"body3d: {done}/{total}", flush=True)
        if pending[0]:
            predict(*pending)
            done += len(pending[0])
            print(f"body3d: {done}/{total}", flush=True)
    finally:
        capture.release()

    if total and not ok_frames:
        raise RuntimeError("no frame could be processed")
    save_atomic(
        Path(args.out),
        frames=np.array(ok_frames, dtype=np.int64),
        joints=np.array(ok_joints, dtype=np.float32).reshape(-1, len(JOINT_MAP), 3),
        names=np.array([name for name, _ in JOINT_MAP]),
        up=np.array([0.0, -1.0, 0.0]),
        model=np.array(MODEL_NAME),
        focal_px=np.array(focal),
    )
    print(f"body3d: done {time.time() - t_start:.1f}s on {device_label}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--video", required=True, help="source video")
    ap.add_argument("--boxes", required=True, help="npz with `frames` (M,) and `boxes` (M,4) x0,y0,x1,y1")
    ap.add_argument("--out", required=True, help="output npz")
    ap.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto")
    ap.add_argument("--batch", type=int, default=8, help="frames per model call")
    ap.add_argument("--focal-px", type=float, help="camera focal length in pixels (default: longer image side)")
    args = ap.parse_args(argv)
    try:
        return run(args)
    except EnvironmentMissing as exc:
        print(f"body3d: 3D environment is missing or incomplete: {exc}. Run tools/body3d/install.py.", file=sys.stderr)
        return EXIT_ENV
    except Exception as exc:  # noqa: BLE001 - contract: one-line message, non-zero exit
        print(f"body3d: error: {type(exc).__name__}: {' '.join(str(exc).split())}", file=sys.stderr)
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
