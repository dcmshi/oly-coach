"""Label weight plates in data/frames with Grounding DINO (zero-shot), writing data/labels.json.

    python training/autolabel.py            # all frames
    python training/autolabel.py --preview 12   # label a few and write data/preview.jpg to eyeball

Boxes are kept only if they look like a plate seen from some angle: not tiny, not huge,
and not much wider than tall (a vertical disc never projects wider than its height).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL = "IDEA-Research/grounding-dino-base"
# Asked one at a time. In one prompt together ("bumper plate. weight plate. barbell disc.") the last phrase
# gives the best score to a box round the whole barbell, the plates themselves fall below the threshold, and
# frames with two plain plates against a white wall come out with no label at all.
PROMPTS = ("weight plate.", "round plate.", "wheel.")


def keep(box: np.ndarray, w: int, h: int) -> bool:
    """The size limits are shares of the long side, so a landscape frame is not judged more loosely than an
    upright one. From side-on and close by a plate fills up to 40% of it, and edge-on it is a tenth as wide as
    tall. Something both that tall and narrow is a person."""
    bw, bh, side = box[2] - box[0], box[3] - box[1], max(w, h)
    return 0.03 * side < bh < 0.45 * side and 0.1 < bw / bh < 1.25 and bw > 6 and (bh < 0.3 * side or bw > 0.6 * bh)


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.5) -> list[int]:
    order, out = list(np.argsort(-scores)), []
    while order:
        i = order.pop(0)
        out.append(i)
        rest = []
        for j in order:
            x0, y0 = np.maximum(boxes[i, :2], boxes[j, :2])
            x1, y1 = np.minimum(boxes[i, 2:], boxes[j, 2:])
            inter = max(0, x1 - x0) * max(0, y1 - y0)
            union = np.prod(boxes[i, 2:] - boxes[i, :2]) + np.prod(boxes[j, 2:] - boxes[j, :2]) - inter
            if inter / union < thr:
                rest.append(j)
        order = rest
    return out


def without_sleeve(boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Indices of the boxes to keep: not those wider than tall that hold a narrower box of the same height,
    which is the same plate without the end of the bar."""
    ok = []
    for i, b in enumerate(boxes):
        h = b[3] - b[1]
        ok.append(b[2] - b[0] <= 1.02 * h or not any(
            abs(o[1] - b[1]) < 0.08 * h and abs(o[3] - b[3]) < 0.08 * h and o[0] > b[0] - 0.05 * h and o[2] < b[2] + 0.05 * h
            and o[2] - o[0] < 0.92 * (b[2] - b[0]) and scores[j] > 0.5 * scores[i] for j, o in enumerate(boxes) if j != i))
    return np.flatnonzero(ok)


def is_group(box: np.ndarray, others: np.ndarray) -> bool:
    """A box drawn round a whole stack of plates: it swallows two or more other boxes."""
    inside = 0
    for o in others:
        x0, y0 = np.maximum(box[:2], o[:2])
        x1, y1 = np.minimum(box[2:], o[2:])
        if max(0, x1 - x0) * max(0, y1 - y0) > 0.7 * np.prod(o[2:] - o[:2]) and np.prod(o[2:] - o[:2]) < 0.7 * np.prod(
            box[2:] - box[:2]
        ):
            inside += 1
    return inside >= 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--out", default="data/labels.json")
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--preview", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to(device).eval()
    files = sorted(Path(args.frames).glob("*.jpg"))
    if args.preview:
        files = files[:: max(1, len(files) // args.preview)][: args.preview]
    labels, tiles = {}, []
    for n, f in enumerate(files):
        image = Image.open(f).convert("RGB")
        found = []
        for prompt in PROMPTS:
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
            with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                outputs = model(**inputs)
            res = processor.post_process_grounded_object_detection(
                outputs, threshold=args.threshold, text_threshold=0.1, target_sizes=[image.size[::-1]]
            )[0]
            found.append((res["boxes"].float().cpu().numpy(), res["scores"].float().cpu().numpy()))
        boxes, scores = (np.concatenate(v) for v in zip(*found))
        ok = [i for i in range(len(boxes)) if keep(boxes[i], *image.size)]
        boxes, scores = boxes[ok], scores[ok]
        ok = without_sleeve(boxes, scores)
        boxes, scores = boxes[ok], scores[ok]
        sel = nms(boxes, scores) if len(boxes) else []
        sel = [i for i in sel if not is_group(boxes[i], boxes[[j for j in sel if j != i]])]
        labels[f.name] = [[*map(float, boxes[i]), float(scores[i])] for i in sel]
        if args.preview:
            img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            for x0, y0, x1, y1, s in labels[f.name]:
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 3)
                cv2.putText(img, f"{s:.2f}", (int(x0), int(y0) - 4), 0, 0.7, (0, 255, 255), 2)
            tiles.append(cv2.resize(img, (270, 480)))
        print(f"\r{n + 1}/{len(files)}", end="")
    print()
    if args.preview:
        rows = [np.hstack(tiles[i: i + 6]) for i in range(0, len(tiles) - len(tiles) % 6 or len(tiles), 6)]
        cv2.imwrite("data/preview.jpg", np.vstack([r for r in rows if r.shape[1] == rows[0].shape[1]]))
    else:
        Path(args.out).write_text(json.dumps(labels))
        print(f"{sum(map(len, labels.values()))} boxes on {len(labels)} frames -> {args.out}")


if __name__ == "__main__":
    main()
