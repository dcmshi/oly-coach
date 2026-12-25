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
PROMPT = "bumper plate. weight plate. barbell disc."


def keep(box: np.ndarray, w: int, h: int) -> bool:
    bw, bh = box[2] - box[0], box[3] - box[1]
    return 0.03 * h < bh < 0.30 * h and 0.2 < bw / bh < 1.25 and bw > 8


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
    ap.add_argument("--threshold", type=float, default=0.16)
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
        inputs = processor(images=image, text=PROMPT, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        res = processor.post_process_grounded_object_detection(
            outputs, threshold=args.threshold, text_threshold=0.2, target_sizes=[image.size[::-1]]
        )[0]
        boxes, scores = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()
        ok = [i for i in range(len(boxes)) if keep(boxes[i], *image.size)]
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
