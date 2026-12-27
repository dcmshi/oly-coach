"""SAM 3D Body worker: per-frame 3D joints for one tracked person in a video.

Same command line, input and output file as tools/body3d/worker.py (see there), so the two are
interchangeable. Run with the python of the environment described in README.md:

    python experiments/sam3d_body/worker.py --video VIDEO --boxes boxes.npz --out body3d.npz
                                            [--device auto|gpu|cpu] [--batch N] [--focal-px F]

The model is Meta's SAM 3D Body, body decoder only (its hand decoders refine the wrists and
fingers, which this project does not use). The person boxes are supplied, so no detector is
needed, and the camera's focal length is assumed, so no field-of-view estimator is either.
Nothing is downloaded here. The weights are gated: whoever runs this must have been given access
to them by Meta and have put them under checkpoints/ themselves.

Besides the arrays of the shared contract the output holds `skeleton` (M,127,3) and `keypoints`
(M,70,3), the model's own joints and named keypoints in the same frame, and `load_s`, `infer_s`
and `peak_gib` (model load time, summed model time, peak GPU memory).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMIT = "b5c765a"

# Output joint -> joint index in the model's 127-joint Momentum Human Rig skeleton. These are the
# rig's joint centres, the same kind of point as the SOMA joints the GEM-X worker returns: start
# of the upper arm, elbow, wrist, hip joint, knee, ankle, ball of the foot, top of the head.
JOINT_MAP = (
    ("l_shoulder", 75), ("r_shoulder", 39), ("l_elbow", 76), ("r_elbow", 40), ("l_wrist", 78), ("r_wrist", 42),
    ("l_hip", 2), ("r_hip", 18), ("l_knee", 3), ("r_knee", 19), ("l_ankle", 4), ("r_ankle", 20),
    ("l_toe", 8), ("r_toe", 24), ("head", 126),
)  # fmt: skip

EXIT_FAIL, EXIT_ENV = 2, 3


def shared():
    """The GEM-X worker as a module: its file handling is the contract, so it is used, not copied."""
    path = HERE.parents[1] / "tools" / "body3d" / "worker.py"
    spec = importlib.util.spec_from_file_location("body3d_gem_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_files(variant: str) -> tuple[Path, Path]:
    """(source checkout, weights folder); raises FileNotFoundError naming what is missing."""
    home = Path(os.environ.get("OLY_COACH_SAM3D_HOME") or HERE)
    code, weights = home / "third_party" / "sam-3d-body", home / "checkpoints" / f"sam-3d-body-{variant}"
    needed = [code / "sam_3d_body" / "__init__.py", *(weights / f for f in ("model.ckpt", "model_config.yaml", "assets/mhr_model.pt"))]
    missing = [str(p.relative_to(home)) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing in {home}: {', '.join(missing)}")
    return code, weights


def load_model(code: Path, weights: Path, device: str):
    """SAM 3D Body from local files. `weights_only` keeps torch from running code in the checkpoint."""
    import torch

    sys.path.insert(0, str(code))
    from sam_3d_body.models.meta_arch import SAM3DBody
    from sam_3d_body.utils.checkpoint import load_state_dict
    from sam_3d_body.utils.config import get_config

    if device == "cpu":  # the model code calls .cuda() on a few tensors whatever device it was given
        torch.Tensor.cuda = lambda self, *a, **k: self
    cfg = get_config(str(weights / "model_config.yaml"))
    cfg.defrost()
    cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = str(weights / "assets" / "mhr_model.pt")
    cfg.freeze()
    model = SAM3DBody(cfg)
    state = torch.load(weights / "model.ckpt", map_location="cpu", weights_only=True)
    load_state_dict(model, state.get("state_dict", state), strict=False)
    return model.to(device).eval(), cfg


class Predictor:
    """Body-decoder inference on a batch of frames, one box each."""

    def __init__(self, model, cfg, device: str):
        from sam_3d_body.data.transforms import Compose, GetBBoxCenterScale, TopdownAffine, VisionTransformWrapper
        from torchvision.transforms import ToTensor

        self.model, self.device = model, device
        self.crop = Compose([GetBBoxCenterScale(), TopdownAffine(input_size=cfg.MODEL.IMAGE_SIZE, use_udp=False),
                             VisionTransformWrapper(ToTensor())])  # fmt: skip

    def __call__(self, images, boxes, intrinsics):
        """(joints (B,127,3), keypoints (B,70,3)) in metres in the camera frame, as numpy."""
        import numpy as np
        import torch
        from torch.utils.data import default_collate

        h, w = images[0].shape[:2]
        items = []
        for image, box in zip(images, boxes):
            items.append(self.crop({"img": image, "bbox": np.asarray(box, dtype=np.float32), "bbox_format": "xyxy",
                                    "mask": np.zeros((h, w, 1), dtype=np.uint8), "mask_score": np.array(0.0, dtype=np.float32)}))
        got = default_collate(items)
        keys = ("img", "img_size", "ori_img_size", "bbox_center", "bbox_scale", "bbox", "affine_trans", "mask", "mask_score")
        batch = {k: got[k].unsqueeze(1).float().to(self.device) for k in keys if k in got}  # one person per frame
        batch["mask"] = batch["mask"].unsqueeze(2)
        batch["person_valid"] = torch.ones((len(images), 1), device=self.device)
        batch["cam_int"] = intrinsics.to(self.device).expand(len(images), 3, 3).clone()
        with torch.no_grad():
            self.model._initialize_batch(batch)
            out = self.model.forward_step(batch, decoder_type="body")["mhr"]
        at = out["pred_cam_t"][:, None]
        return ((out["pred_joint_coords"] + at).float().cpu().numpy(), (out["pred_keypoints_3d"] + at).float().cpu().numpy())


def run(args) -> int:
    import warnings

    import numpy as np

    warnings.filterwarnings("ignore")
    common = shared()
    began = time.time()
    frames, boxes = common.load_boxes(args.boxes)
    if not Path(args.video).is_file():
        raise ValueError(f"video not found: {args.video}")
    if args.batch < 1:
        raise ValueError("--batch must be at least 1")
    try:
        code, weights = find_files(args.variant)
        with common.stdout_to_stderr():
            import cv2
            import torch
    except (FileNotFoundError, ImportError) as exc:
        raise common.EnvironmentMissing(str(exc)) from exc

    has_gpu = torch.cuda.is_available()
    if args.device == "gpu" and not has_gpu:
        raise ValueError("--device gpu was requested but PyTorch sees no GPU")
    device = "cuda" if (args.device != "cpu" and has_gpu) else "cpu"
    label = f"gpu ({torch.cuda.get_device_name(0)})" if device == "cuda" else "cpu"
    with common.stdout_to_stderr():
        predictor = Predictor(*load_model(code, weights, device), device)
    load_s = time.time() - began

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {args.video}")
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    focal = float(args.focal_px) if args.focal_px else float(max(width, height))  # as the GEM-X worker assumes
    intrinsics = torch.tensor([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=torch.float32)
    usable = np.isfinite(boxes).all(axis=1) & (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)

    total, done, infer_s = len(frames), 0, 0.0
    ok: list[tuple[int, np.ndarray, np.ndarray]] = []

    def predict(ids, images, crops) -> None:
        """One batch; if it fails its frames are retried singly, so a bad frame costs only itself."""
        try:
            with common.stdout_to_stderr():
                skeleton, keypoints = predictor(images, crops, intrinsics)
        except Exception as exc:  # noqa: BLE001 - any model failure is handled per frame
            if device == "cuda":
                torch.cuda.empty_cache()
            if len(ids) == 1:
                print(f"body3d: frame {ids[0]} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                return
            for f, im, c in zip(ids, images, crops):
                predict([f], [im], [c])
            return
        for f, s, k in zip(ids, skeleton, keypoints):
            if np.isfinite(s).all() and np.isfinite(k).all():
                ok.append((int(f), s, k))
            else:
                print(f"body3d: frame {f} gave non-finite joints", file=sys.stderr)

    pending: tuple[list, list, list] = ([], [], [])
    wanted = {int(f): i for i, f in enumerate(frames)}
    last = int(frames[-1]) if total else -1
    print(f"body3d: 0/{total}", flush=True)

    def flush() -> None:
        nonlocal pending, done, infer_s
        if pending[0]:
            t = time.time()
            predict(*pending)
            infer_s += time.time() - t
            done += len(pending[0])
            pending = ([], [], [])
            print(f"body3d: {done}/{total}", flush=True)

    try:
        for frame_id in range(last + 1):  # decoded from the start so indices match a plain frame-by-frame read
            if not capture.grab():
                print(f"body3d: video ended at frame {frame_id}, before frame {last}", file=sys.stderr)
                break
            i = wanted.get(frame_id)
            if i is None:
                continue
            read, bgr = capture.retrieve()
            if not read or not usable[i]:
                print(f"body3d: frame {frame_id} skipped (unreadable frame or degenerate box)", file=sys.stderr)
                done += 1
                continue
            pending[0].append(frame_id)
            pending[1].append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            pending[2].append(boxes[i])
            if len(pending[0]) == args.batch:
                flush()
        flush()
    finally:
        capture.release()

    if total and not ok:
        raise RuntimeError("no frame could be processed")
    skeleton = np.array([s for _, s, _ in ok], dtype=np.float32).reshape(-1, 127, 3)
    common.save_atomic(
        Path(args.out),
        frames=np.array([f for f, *_ in ok], dtype=np.int64),
        joints=skeleton[:, [i for _, i in JOINT_MAP]],
        names=np.array([name for name, _ in JOINT_MAP]),
        up=np.array([0.0, -1.0, 0.0]),
        model=np.array(f"SAM 3D Body {args.variant} {COMMIT}"),
        focal_px=np.array(focal),
        skeleton=skeleton,
        keypoints=np.array([k for *_, k in ok], dtype=np.float32).reshape(-1, 70, 3),
        load_s=np.array(load_s),
        infer_s=np.array(infer_s),
        peak_gib=np.array(torch.cuda.max_memory_reserved() / 2**30 if device == "cuda" else 0.0),
    )
    print(f"body3d: done {time.time() - began:.1f}s on {label}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--video", required=True, help="source video")
    ap.add_argument("--boxes", required=True, help="npz with `frames` (M,) and `boxes` (M,4) x0,y0,x1,y1")
    ap.add_argument("--out", required=True, help="output npz")
    ap.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto")
    ap.add_argument("--batch", type=int, default=8, help="frames per model call")
    ap.add_argument("--focal-px", type=float, help="camera focal length in pixels (default: longer image side)")
    ap.add_argument("--variant", choices=("vith", "dinov3"), default="vith", help="which released backbone")
    args = ap.parse_args(argv)
    try:
        return run(args)
    except Exception as exc:  # noqa: BLE001 - contract: one-line message, non-zero exit
        if type(exc).__name__ == "EnvironmentMissing":
            print(f"body3d: SAM 3D Body is missing or incomplete: {exc}", file=sys.stderr)
            return EXIT_ENV
        print(f"body3d: error: {type(exc).__name__}: {' '.join(str(exc).split())}", file=sys.stderr)
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
