"""Plate gap-filling worker: follow barbell plates through a video with SAM 2.1.

Run with the python of the environment created by install.py:

    python tools/gapfill/worker.py --video VIDEO --request request.npz --out gapfill.npz
                                   [--device auto|gpu|cpu] [--model tiny] [--debug-dir DIR]

Input  request.npz: frames int (K,)    prompt frame per object (0-based source-video frame index)
                    boxes  float (K,4) the plate's box x0,y0,x1,y1 on that frame, full-resolution pixels
                    spans  int (K,2)   first and last frame (inclusive) to track that object over
Output gapfill.npz: one row per (object, frame) with a non-empty cleaned mask, sorted by (object, frame)
                    frame    int (M,)       source-video frame index
                    object   int (M,)       index into the request
                    centre   float32 (M,2)  x,y of the plate-disc centroid, full-resolution pixels
                    area     float32 (M,)   area of the cleaned mask, full-resolution px^2
                    solidity float32 (M,)   cleaned-mask area / area of its convex hull
                    score    float32 (M,)   SAM 2's object score logit for that frame (> 0 = object present)
                    model str, n_objects int

Each object is tracked on its own from its single box prompt, forwards and then backwards from
the prompt frame, and only inside its span. Frames outside the union of the spans are skipped
without being converted to images. Objects that share frames share the image encoder pass.

The mask is cleaned before it is measured: holes are filled, then a morphological opening
removes the bar sleeve that SAM 2 always segments together with the plate, and the largest
remaining component is taken as the plate disc.

--debug-dir writes a picture of every 10th tracked frame per object (raw mask outline in green,
plate disc in yellow, its centre, the prompt box in red on the prompt frame) for checking by eye.

Nothing is downloaded here; install.py fetches the code and weights. They are looked for under
$OLY_COACH_GAPFILL_HOME, else tools/gapfill/home, else experiments/sam2_plate.

Stdout carries only `gapfill: <done>/<total>` progress lines and a final
`gapfill: done <seconds>s on <device>`. Stderr carries this script's messages (prefixed
`gapfill:`) and whatever the model libraries print.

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

# name -> (label, config inside the sam2 package, checkpoint file)
MODELS = {
    "tiny": ("SAM 2.1 hiera tiny", "configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
    "small": ("SAM 2.1 hiera small", "configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
    "base_plus": ("SAM 2.1 hiera base+", "configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
}
SOURCE_DIR = "third_party/sam2"
CHECKPOINT_DIR = "checkpoints"

# Frames are shrunk so the longer side is at most this before SAM 2 sees them (it resizes to
# 1024x1024 anyway); masks are measured at that size and reported in full-resolution pixels.
WORK_LONG_SIDE = 960
JPEG_QUALITY = 92
# The opening disc is this fraction of the shorter side of the prompt-frame mask's bounding box.
OPENING_FRACTION = 0.3
# SAM 2 reads at most the 16 frames before the current one from its memory. Older per-frame
# state is dropped beyond this distance so memory use does not grow with the span length.
KEEP_FRAMES = 32
PROGRESS_EVERY = 25
MAX_OBJECTS = 8

EXIT_FAIL, EXIT_ENV = 2, 3


class EnvironmentMissing(Exception):
    """The gap-filling environment, the SAM 2 source or its weights are absent."""


def say(msg: str) -> None:
    print(f"gapfill: {msg}", file=sys.stderr, flush=True)


def find_home() -> Path:
    """$OLY_COACH_GAPFILL_HOME, else tools/gapfill/home, else the original experiment folder."""
    env = os.environ.get("OLY_COACH_GAPFILL_HOME")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve().parent
    if (here / "home").is_dir():
        return here / "home"
    return here.parents[1] / "experiments" / "sam2_plate"


def import_model_code(home: Path):
    """Import torch and SAM 2, preferring the pinned checkout under <home>."""
    try:
        import torch
    except ImportError as exc:
        raise EnvironmentMissing(f"PyTorch is not importable in this python ({exc})") from exc
    source = home / SOURCE_DIR
    if (source / "sam2").is_dir():
        sys.path.insert(0, str(source))
    try:
        import sam2.sam2_video_predictor as video_predictor
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as exc:
        if not (source / "sam2").is_dir():
            raise EnvironmentMissing(f"the SAM 2 source was not found at {source} ({exc})") from exc
        raise EnvironmentMissing(f"SAM 2 or one of its dependencies is not importable ({exc})") from exc
    return torch, video_predictor, build_sam2_video_predictor


@contextlib.contextmanager
def stdout_to_stderr():
    """Send everything written to stdout, including by native libraries, to stderr for a while."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def load_request(path: str):
    import numpy as np

    try:
        archive = np.load(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read the request file {path}: {exc}") from exc
    if not hasattr(archive, "files"):
        raise ValueError(f"the request file {path} is not an .npz archive")
    with archive as z:
        missing = [k for k in ("frames", "boxes", "spans") if k not in z.files]
        if missing:
            raise ValueError(f"request file lacks {', '.join(missing)}; it needs `frames` (K,), `boxes` (K,4), `spans` (K,2)")
        frames, boxes, spans = (np.asarray(z[k]) for k in ("frames", "boxes", "spans"))
    for name, a in (("frames", frames), ("spans", spans)):
        if a.dtype.kind not in "iu":
            raise ValueError(f"`{name}` must be an integer array, got {a.dtype}")
    if boxes.dtype.kind not in "fiu":
        raise ValueError(f"`boxes` must be a numeric array, got {boxes.dtype}")
    frames, spans, boxes = frames.astype(np.int64), spans.astype(np.int64), boxes.astype(np.float64)
    k = len(frames) if frames.ndim == 1 else -1
    if k < 1 or boxes.shape != (k, 4) or spans.shape != (k, 2):
        raise ValueError(f"expected frames (K,), boxes (K,4), spans (K,2) with K >= 1, got {frames.shape}, {boxes.shape}, {spans.shape}")
    if k > MAX_OBJECTS:
        raise ValueError(f"at most {MAX_OBJECTS} objects per request, got {k}")
    if not np.isfinite(boxes).all() or np.any(boxes[:, 2] - boxes[:, 0] <= 1) or np.any(boxes[:, 3] - boxes[:, 1] <= 1):
        raise ValueError("every box must be finite with x1 > x0 + 1 and y1 > y0 + 1")
    if np.any(spans[:, 0] < 0) or np.any(spans[:, 0] > spans[:, 1]):
        raise ValueError("every span must be (first, last) with 0 <= first <= last")
    if np.any(frames < spans[:, 0]) or np.any(frames > spans[:, 1]):
        raise ValueError("every prompt frame must lie inside its object's span")
    return frames, boxes, spans


class FrameStore:
    """The wanted frames, shrunk and held as JPEG bytes (about 0.1 MB each), decoded one at a time.

    Stands in for SAM 2's preloaded frame tensor, which would need 12 MB of float32 per frame.
    Indexed by position in `frame_ids`, not by source frame number.
    """

    def __init__(self, torch, frame_ids: list[int], jpegs: list, image_size: int):
        self.torch, self.frame_ids, self.jpegs, self.size = torch, frame_ids, jpegs, image_size
        self.mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]

    def __len__(self) -> int:
        return len(self.jpegs)

    def __getitem__(self, i: int):
        import cv2

        img = cv2.cvtColor(cv2.imdecode(self.jpegs[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        t = self.torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return (t - self.mean) / self.std


def read_frames(video: str, wanted: list[int]):
    """Shrunk JPEG bytes for the wanted frames (sorted) -> (frame ids read, jpegs, full size, work size).

    Decodes sequentially from the start so indices match a plain frame-by-frame read; frames
    that are not wanted are grabbed without being converted to an image.
    """
    import cv2

    capture = cv2.VideoCapture(video)
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {video}")
    want = set(wanted)
    ids: list[int] = []
    jpegs: list = []
    full = work = None
    try:
        for frame_id in range(wanted[-1] + 1):
            if not capture.grab():
                say(f"video ended at frame {frame_id}, before frame {wanted[-1]}")
                break
            if frame_id not in want:
                continue
            ok, bgr = capture.retrieve()
            if not ok:
                say(f"frame {frame_id} could not be decoded; tracking stops there")
                break
            if full is None:
                h, w = bgr.shape[:2]
                scale = min(1.0, WORK_LONG_SIDE / max(w, h))
                full, work = (w, h), (max(1, round(w * scale)), max(1, round(h * scale)))
            elif (bgr.shape[1], bgr.shape[0]) != full:
                raise ValueError(f"frame {frame_id} has a different size from the frames before it")
            small = cv2.resize(bgr, work, interpolation=cv2.INTER_AREA) if work != full else bgr
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise RuntimeError(f"frame {frame_id} could not be stored")
            ids.append(frame_id)
            jpegs.append(buf)
    finally:
        capture.release()
    return ids, jpegs, full, work


def opening_size(mask) -> int:
    """Odd side of the opening disc for an object, from its raw prompt-frame mask (0 if empty)."""
    import numpy as np

    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0
    return max(3, int(OPENING_FRACTION * min(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)) | 1)


def plate_disc(mask, kernel):
    """(area, cx, cy, solidity, disc mask) of the plate disc in a raw mask, in mask pixels; None if nothing is left.

    Holes (the hub, specular spots) are filled, the opening removes the bar sleeve, and the
    largest remaining component is measured. cx, cy are pixel-index coordinates.
    """
    import cv2
    import numpy as np

    raw = mask.astype(np.uint8)
    if not raw.any():
        return None
    filled = np.zeros(raw.shape, np.uint8)
    cv2.drawContours(filled, cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1)
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[big, cv2.CC_STAT_AREA])
    contours, _ = cv2.findContours((labels == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull_area = cv2.contourArea(cv2.convexHull(max(contours, key=len)))
    return area, float(centroids[big][0]), float(centroids[big][1]), area / max(hull_area, 1.0), labels == big


def write_debug_picture(path: Path, jpeg, raw, disc, box=None) -> None:
    import cv2
    import numpy as np

    img = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    cv2.drawContours(img, cv2.findContours(raw.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 255, 0), 2)
    if disc is not None:
        _, cx, cy, _, disc_mask = disc
        outline = cv2.findContours(disc_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(img, outline, -1, (0, 255, 255), 1)
        cv2.circle(img, (round(cx), round(cy)), 4, (0, 255, 255), -1)
    if box is not None:
        cv2.rectangle(img, (round(box[0]), round(box[1])), (round(box[2]), round(box[3])), (0, 0, 255), 1)
    cv2.imwrite(str(path), img)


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


def peak_ram_gb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**30


def run(args) -> int:
    import warnings

    import numpy as np

    warnings.filterwarnings("ignore")  # library notices (e.g. the optional hole-filling extension is absent)
    t_start = time.time()
    prompts, boxes, spans = load_request(args.request)
    if not Path(args.video).is_file():
        raise ValueError(f"video not found: {args.video}")
    n_objects = len(prompts)

    home = find_home()
    label, config, checkpoint_name = MODELS[args.model]
    with stdout_to_stderr():
        torch, video_predictor, build_predictor = import_model_code(home)
    checkpoint = home / CHECKPOINT_DIR / checkpoint_name
    if not checkpoint.is_file():
        raise EnvironmentMissing(f"checkpoint not found: {checkpoint}")
    try:
        import cv2
    except ImportError as exc:
        raise EnvironmentMissing(f"OpenCV is not importable in this python ({exc})") from exc

    has_gpu = torch.cuda.is_available()
    if args.device == "gpu" and not has_gpu:
        raise ValueError("--device gpu was requested but PyTorch sees no GPU")
    device = torch.device("cuda" if (args.device != "cpu" and has_gpu) else "cpu")
    on_gpu = device.type == "cuda"
    device_label = f"gpu ({torch.cuda.get_device_name(0)})" if on_gpu else "cpu"
    if not on_gpu:
        say("running on the CPU, which is far too slow for more than a few frames")

    total = int((spans[:, 1] - spans[:, 0] + 1).sum())
    print(f"gapfill: 0/{total}", flush=True)

    # ---- frames: only the union of the spans, as shrunk JPEG bytes
    wanted = sorted(set().union(*(range(int(a), int(b) + 1) for a, b in spans)))
    frame_ids, jpegs, full, work = read_frames(args.video, wanted)
    local = {f: i for i, f in enumerate(frame_ids)}  # source frame -> index in the frame store
    for k in range(n_objects):
        if int(prompts[k]) not in local:
            raise ValueError(f"prompt frame {int(prompts[k])} of object {k} could not be read from the video")
    # A span is cut short where the video ended. Local indices are contiguous inside every span
    # because each span is a run of consecutive source frames.
    first = [local[int(spans[k, 0])] for k in range(n_objects)]
    last = [local[min(int(spans[k, 1]), frame_ids[-1])] for k in range(n_objects)]
    at = [local[int(prompts[k])] for k in range(n_objects)]
    sx, sy = work[0] / full[0], work[1] / full[1]

    # ---- model
    with stdout_to_stderr():
        predictor = build_predictor(config, str(checkpoint), device=device)
    if on_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
    rows: list[tuple] = []  # (object, frame, cx, cy, area, solidity, score)
    kernels: list = [None] * n_objects
    done = 0

    def measure(k: int, i: int, video_res_masks, out) -> None:
        """Clean object k's mask on local frame i and record it."""
        nonlocal done
        done += 1
        if done % PROGRESS_EVERY == 0 or done == total:
            print(f"gapfill: {done}/{total}", flush=True)
        if kernels[k] is None:
            return
        raw = (video_res_masks[0, 0] > 0).cpu().numpy()
        disc = plate_disc(raw, kernels[k])
        if debug_dir is not None and (i == at[k] or (i - at[k]) % 10 == 0):
            box = boxes[k] * (sx, sy, sx, sy) if i == at[k] else None
            write_debug_picture(debug_dir / f"obj{k}_{frame_ids[i]:06d}.jpg", jpegs[i], raw, disc, box)
        if disc is None:
            return
        area, cx, cy, solidity, _ = disc
        score = float(out["object_score_logits"].float().flatten()[0])
        # pixel-index coordinates: index c in the shrunk frame is (c + 0.5) / scale - 0.5 at full resolution
        rows.append((k, frame_ids[i], (cx + 0.5) / sx - 0.5, (cy + 0.5) / sy - 0.5, area / (sx * sy), solidity, score))

    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if on_gpu else contextlib.nullcontext()
    t_track = time.time()
    with torch.inference_mode(), autocast:
        original_loader = video_predictor.load_video_frames
        video_predictor.load_video_frames = lambda **kw: (
            FrameStore(torch, frame_ids, jpegs, kw["image_size"]), work[1], work[0],
        )  # fmt: skip
        try:
            state = predictor.init_state(video_path="in memory", offload_video_to_cpu=True, offload_state_to_cpu=True)
        finally:
            video_predictor.load_video_frames = original_loader

        for k in range(n_objects):
            box = (boxes[k] * (sx, sy, sx, sy)).astype(np.float32)
            predictor.add_new_points_or_box(state, frame_idx=at[k], obj_id=k, box=box)
        predictor.propagate_in_video_preflight(state)  # stores each prompt frame as that object's memory
        outputs = state["output_dict_per_obj"]

        # prompt frames first: they fix each object's opening disc
        for k in range(n_objects):
            out = outputs[k]["cond_frame_outputs"][at[k]]
            _, masks = predictor._get_orig_video_res_output(state, out["pred_masks"])
            size = opening_size((masks[0, 0] > 0).cpu().numpy())
            if size:
                kernels[k] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            else:
                say(f"object {k}: the box prompt on frame {int(prompts[k])} gave an empty mask; no output for it")
            measure(k, at[k], masks, out)

        # The same per-object steps as SAM2VideoPredictor.propagate_in_video, forwards over the
        # whole clip and then backwards, except that an object is only run on the frames between
        # its prompt and the end of its span in that direction, and old state is dropped.
        for reverse in (False, True):
            if reverse:
                order = range(max(at) - 1, min(first) - 1, -1)
                for k in range(n_objects):  # the end of the forward pass is no longer needed
                    for old in [j for j in outputs[k]["non_cond_frame_outputs"] if j > at[k] + KEEP_FRAMES]:
                        del outputs[k]["non_cond_frame_outputs"][old]
            else:
                order = range(min(at) + 1, max(last) + 1)
            for i in order:
                for k in range(n_objects):
                    if not (first[k] <= i < at[k] if reverse else at[k] < i <= last[k]):
                        continue
                    non_cond = outputs[k]["non_cond_frame_outputs"]
                    out, pred_masks = predictor._run_single_frame_inference(
                        inference_state=state, output_dict=outputs[k], frame_idx=i, batch_size=1,
                        is_init_cond_frame=False, point_inputs=None, mask_inputs=None, reverse=reverse,
                        run_mem_encoder=True,
                    )  # fmt: skip
                    non_cond[i] = out
                    _, masks = predictor._get_orig_video_res_output(state, pred_masks)
                    measure(k, i, masks, out)
                    # Keep the frames next to the prompt (the backward pass starts from them)
                    # and the recent ones; drop the rest.
                    old = i + KEEP_FRAMES if reverse else i - KEEP_FRAMES
                    if abs(old - at[k]) > KEEP_FRAMES:
                        non_cond.pop(old, None)
        if on_gpu:
            torch.cuda.synchronize()
    seconds = time.time() - t_track

    if not rows:
        raise RuntimeError("no object produced a mask on any frame")
    rows.sort(key=lambda r: (r[0], r[1]))
    table = np.array(rows, dtype=np.float64)
    save_atomic(
        Path(args.out),
        frame=table[:, 1].astype(np.int64),
        object=table[:, 0].astype(np.int64),
        centre=table[:, 2:4].astype(np.float32),
        area=table[:, 4].astype(np.float32),
        solidity=table[:, 5].astype(np.float32),
        score=table[:, 6].astype(np.float32),
        model=np.array(label),
        n_objects=np.array(n_objects),
    )
    note = f"{len(frame_ids)} frames, {n_objects} object(s), {done} object-frames in {seconds:.1f}s ({done / max(seconds, 1e-6):.1f}/s)"
    if on_gpu:
        note += f", peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB"
    ram = peak_ram_gb()
    if ram is not None:
        note += f", peak RAM {ram:.2f} GB"
    say(note)
    print(f"gapfill: done {time.time() - t_start:.1f}s on {device_label}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--video", required=True, help="source video")
    ap.add_argument("--request", required=True, help="npz with `frames` (K,), `boxes` (K,4) x0,y0,x1,y1 and `spans` (K,2)")
    ap.add_argument("--out", required=True, help="output npz")
    ap.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto")
    ap.add_argument("--model", choices=tuple(MODELS), default="tiny", help="SAM 2.1 checkpoint (install.py fetches tiny)")
    ap.add_argument("--debug-dir", help="write check pictures of every 10th tracked frame here")
    args = ap.parse_args(argv)
    try:
        return run(args)
    except EnvironmentMissing as exc:
        say(f"gap-filling environment is missing or incomplete: {exc}. Run tools/gapfill/install.py.")
        return EXIT_ENV
    except Exception as exc:  # noqa: BLE001 - contract: one-line message, non-zero exit
        say(f"error: {type(exc).__name__}: {' '.join(str(exc).split())}")
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
