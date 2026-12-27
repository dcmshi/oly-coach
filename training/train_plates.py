"""Train a small CenterNet-style plate detector and export it to ONNX.

    python training/train_plates.py --epochs 40

Input: data/frames/*.jpg and data/labels.json (from autolabel.py, or build_labels.py for clips from
other gyms). Several folders can be given; a box with score 0 is one nobody is sure of, and is left
out of the loss.
Output: models/plates.onnx, taking a BGR-normalised image tensor and returning
a centre heatmap, box sizes and sub-cell offsets at 1/4 resolution.

The model is a ResNet-18 trunk with three upsampling stages. Plates are compact
blobs, so predicting "is there a plate centre here, and how big" per cell suits
them, needs no NMS operator, and is all plain convolutions for DirectML.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

STRIDE = 4
LONG_SIDE = 960  # what the tracker scales a frame to, whatever its shape
SIZE = (960, 544)  # (h, w) of a portrait phone video at that scale
CANVASES = ((SIZE, 0.5), ((736, 736), 0.3), ((544, 960), 0.2))  # training crops, one shape per batch, and how often
MEAN = np.array([0.406, 0.456, 0.485], dtype=np.float32)  # BGR
STD = np.array([0.225, 0.224, 0.229], dtype=np.float32)


class PlateNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4

        def up(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

        self.u3, self.u2, self.u1 = up(512, 256), up(256 + 256, 128), up(128 + 128, 64)
        self.fuse = up(64 + 64, 64)

        def head(n: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, n, 1))

        self.heat, self.wh, self.off = head(1), head(2), head(2)
        self.heat[-1].bias.data.fill_(-2.19)  # start from "no plate anywhere"

    def trunk(self, x: torch.Tensor):
        """Features at 1/4, 1/8, 1/16 and 1/32 of the input (shared with the shaft decoder of train_shaft.py)."""
        c1 = self.l1(self.stem(x))
        c2 = self.l2(c1)
        c3 = self.l3(c2)
        return c1, c2, c3, self.l4(c3)

    def decode(self, c1, c2, c3, c4):
        y = F.interpolate(self.u3(c4), size=c3.shape[-2:], mode="bilinear", align_corners=False)
        y = F.interpolate(self.u2(torch.cat([y, c3], 1)), size=c2.shape[-2:], mode="bilinear", align_corners=False)
        y = F.interpolate(self.u1(torch.cat([y, c2], 1)), size=c1.shape[-2:], mode="bilinear", align_corners=False)
        y = self.fuse(torch.cat([y, c1], 1))
        return torch.sigmoid(self.heat(y)), self.wh(y), self.off(y)

    def forward(self, x: torch.Tensor):
        return self.decode(*self.trunk(x))


# ------------------------------------------------------------------------------- data


def load(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    assert img is not None, f"unreadable image: {path}"
    return img


def dull(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Turn the plates into black, grey or steel ones: most footage at hand shows coloured bumpers."""
    keep, dark = random.uniform(0.0, 0.25), random.uniform(0.35, 1.0)
    mask = np.zeros(img.shape[:2], np.float32)
    for x0, y0, x1, y1 in boxes:
        centre = round(float(x0 + x1) / 2), round(float(y0 + y1) / 2)
        cv2.ellipse(mask, centre, (max(1, round(float(x1 - x0) / 2)), max(1, round(float(y1 - y0) / 2))), 0, 0, 360, 1.0, -1)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., None].astype(np.float32)
    plate = (grey + keep * (img - grey)) * dark
    m = cv2.GaussianBlur(mask, (0, 0), 1.0)[..., None]
    return (img * (1 - m) + plate * m).clip(0, 255).astype(np.uint8)


def augment(img: np.ndarray, boxes: np.ndarray, sure: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Random scale, crop, flip and colour. Hue is shifted freely so the detector learns
    'plate', not 'red thing': other gyms have black, blue, green and yellow bumpers.

    The scale is relative to the one the tracker uses, so that a plate filling a third of a
    square clip is seen at the size it will have in use, not shrunk to fit a portrait canvas."""
    h, w = img.shape[:2]
    s = float(np.exp(random.uniform(np.log(0.55), np.log(1.45)))) * LONG_SIDE / max(h, w)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=random.choice((cv2.INTER_LINEAR, cv2.INTER_AREA)))
    boxes = boxes * s
    if sure.any() and random.random() < 0.3:
        img = dull(img, boxes[sure])
    h, w = img.shape[:2]
    canvas = np.full((*size, 3), 114, dtype=np.uint8)
    ox = random.randint(min(0, size[1] - w), max(0, size[1] - w))
    oy = random.randint(min(0, size[0] - h), max(0, size[0] - h))
    if sure.any() and random.random() < 0.7:  # a crop with nothing in it teaches little: put a plate in most of them
        b = boxes[random.choice(np.flatnonzero(sure).tolist())]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if w > size[1]:
            ox = -int(np.clip(random.uniform(cx - 0.9 * size[1], cx - 0.1 * size[1]), 0, w - size[1]))
        if h > size[0]:
            oy = -int(np.clip(random.uniform(cy - 0.9 * size[0], cy - 0.1 * size[0]), 0, h - size[0]))
    x0, y0 = max(0, ox), max(0, oy)
    sx, sy = max(0, -ox), max(0, -oy)
    cw, ch = min(w - sx, size[1] - x0), min(h - sy, size[0] - y0)
    canvas[y0: y0 + ch, x0: x0 + cw] = img[sy: sy + ch, sx: sx + cw]
    boxes = boxes + np.array([ox, oy, ox, oy])
    if random.random() < 0.5:
        canvas = canvas[:, ::-1].copy()
        boxes = np.stack([size[1] - boxes[:, 2], boxes[:, 1], size[1] - boxes[:, 0], boxes[:, 3]], 1) if len(boxes) else boxes
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + random.randint(0, 179)) % 180 if random.random() < 0.6 else hsv[..., 0]
    hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.0 if random.random() < 0.15 else 0.6, 1.4), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * random.uniform(0.6, 1.3), 0, 255)
    canvas = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if random.random() < 0.3:  # lifts are fast: teach it vertical motion blur
        k = random.choice((5, 9, 13))
        canvas = cv2.blur(canvas, (1, k))
    if random.random() < 0.25:  # small web clips are enlarged to the working size
        k = random.uniform(0.35, 0.7)
        small = cv2.resize(canvas, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        canvas = cv2.resize(small, (size[1], size[0]), interpolation=random.choice((cv2.INTER_LINEAR, cv2.INTER_AREA)))
    return canvas, boxes


def paste(canvas: np.ndarray, boxes: np.ndarray, sure: np.ndarray, img: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Put a plate cut from another frame on the canvas, at any size and turned to any angle, now and then with
    something in front of it. There are far fewer gyms than frames; this shows each plate in front of all of them."""
    ch, cw = canvas.shape[:2]
    x0, y0, x1, y1 = (round(float(v)) for v in box)
    crop = img[max(0, y0): y1, max(0, x0): x1]
    bh = round(float(np.exp(random.uniform(np.log(35), np.log(0.4 * LONG_SIDE)))))
    aspect = min(1.0, crop.shape[1] / crop.shape[0])
    bw = max(6, round(bh * (aspect if random.random() < 0.4 else random.uniform(0.15, aspect) if aspect > 0.15 else aspect)))
    x, y = random.randint(-bw // 4, max(1, cw - 3 * bw // 4)), random.randint(-bh // 4, max(1, ch - 3 * bh // 4))
    plate = cv2.resize(crop, (bw, bh), interpolation=cv2.INTER_AREA)
    if random.random() < 0.4:
        plate = dull(plate, np.array([[0, 0, bw, bh]], np.float32))
    plate = np.clip(plate * random.uniform(0.6, 1.3), 0, 255).astype(np.uint8)
    mask = np.zeros((bh, bw), np.float32)
    cv2.ellipse(mask, (bw // 2, bh // 2), (max(1, bw // 2 - 1), max(1, bh // 2 - 1)), 0, 0, 360, 1.0, -1)
    if random.random() < 0.35:  # a rack upright, an arm, or the lifter's head in front of part of it
        w = round(bw * random.uniform(0.1, 0.4))
        a = random.choice((0, bw - w, random.randint(0, bw - w)))
        mask[:, a: a + w] = 0
    mask = cv2.GaussianBlur(mask, (0, 0), 0.8)[..., None]
    cx0, cy0, cx1, cy1 = max(0, x), max(0, y), min(cw, x + bw), min(ch, y + bh)
    part = (slice(cy0 - y, cy1 - y), slice(cx0 - x, cx1 - x))
    under = canvas[cy0: cy1, cx0: cx1]
    canvas[cy0: cy1, cx0: cx1] = (under * (1 - mask[part]) + plate[part] * mask[part]).astype(np.uint8)
    if len(boxes):  # a plate now mostly behind the new one is no longer something to insist on
        w = np.minimum(boxes[:, 2], x + bw) - np.maximum(boxes[:, 0], x)
        h = np.minimum(boxes[:, 3], y + bh) - np.maximum(boxes[:, 1], y)
        area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1)
        sure = sure & (np.clip(w, 0, None) * np.clip(h, 0, None) / area < 0.35)
    return canvas, np.concatenate([boxes, np.array([[x, y, x + bw, y + bh]], np.float32)]), np.append(sure, True)


def as_tracked(img: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The frame as the tracker shows it to the model: long side 960, sides padded to a multiple of 32."""
    h, w = img.shape[:2]
    s = LONG_SIDE / max(h, w)
    if s != 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    img = cv2.copyMakeBorder(img, 0, -img.shape[0] % 32, 0, -img.shape[1] % 32, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, boxes * s


def targets(boxes: np.ndarray, sure: np.ndarray, size: tuple[int, int]):
    """Heatmap, box sizes, offsets, the cells with a plate centre, and the weight of each cell in the heatmap loss."""
    oh, ow = size[0] // STRIDE, size[1] // STRIDE
    heat = np.zeros((1, oh, ow), np.float32)
    wh = np.zeros((2, oh, ow), np.float32)
    off = np.zeros((2, oh, ow), np.float32)
    mask = np.zeros((1, oh, ow), np.float32)
    weight = np.ones((1, oh, ow), np.float32)
    ys, xs = np.mgrid[:oh, :ow]
    for (x0, y0, x1, y1), known in zip(boxes, sure):
        cx, cy, bw, bh = (x0 + x1) / 2 / STRIDE, (y0 + y1) / 2 / STRIDE, (x1 - x0) / STRIDE, (y1 - y0) / STRIDE
        ix, iy = int(np.floor(cx)), int(np.floor(cy))
        if not known or bw < 1.5 or bh < 2:  # doubtful, or shrunk to a sliver: neither a plate nor background
            weight[0, max(0, int(y0 / STRIDE)): max(0, int(y1 / STRIDE) + 1), max(0, int(x0 / STRIDE)): max(0, int(x1 / STRIDE) + 1)] = 0
            continue
        if not (0 <= ix < ow and 0 <= iy < oh):
            continue
        sigma = max(1.0, min(bw, bh) / 6)
        heat[0] = np.maximum(heat[0], np.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * sigma**2)))
        wh[:, iy, ix] = (bw, bh)
        off[:, iy, ix] = (cx - ix, cy - iy)
        mask[0, iy, ix] = 1
    return heat, wh, off, mask, np.maximum(weight, heat > 0.3).astype(np.float32)


def split_boxes(labels: list) -> tuple[np.ndarray, np.ndarray]:
    """Boxes, and whether each is certain (a score of exactly 0 marks one that is not)."""
    boxes = np.array([b[:4] for b in labels], dtype=np.float32).reshape(-1, 4)
    return boxes, np.array([len(b) < 5 or b[4] > 0 for b in labels], dtype=bool)


class Frames(torch.utils.data.Dataset):
    """Training frames. An index is (which frame, canvas size), so that a batch shares one size.
    `pasted` is the share of frames that get plates from other frames as well."""

    def __init__(self, items: list[tuple[Path, list]], pasted: float = 0.0):
        self.items, self.pasted = items, pasted
        clips: dict[str, list[tuple[Path, np.ndarray]]] = {}
        for path, labels in items:
            boxes, sure = split_boxes(labels)
            for b in boxes[sure]:
                if b[3] - b[1] >= 50 and b.min() >= 0:
                    clips.setdefault(path.name[:8], []).append((path, b))
        self.plates = list(clips.values())  # by clip, so that a gym with many frames is not all one sees

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, at: tuple[int, tuple[int, int]]):
        i, size = at
        path, labels = self.items[i]
        boxes, sure = split_boxes(labels)
        if self.plates and random.random() < self.pasted:
            raw = load(path)
            for _ in range(random.randint(1, 3)):
                other, box = random.choice(random.choice(self.plates))
                raw, boxes, sure = paste(raw, boxes, sure, load(other), box)
            img, boxes = augment(raw, boxes, sure, size)
        else:
            img, boxes = augment(load(path), boxes, sure, size)
        return (torch.from_numpy(to_input(img)), *map(torch.from_numpy, targets(boxes, sure, size)))


class Batches(torch.utils.data.Sampler):
    """Shuffled batches, each with a canvas shape drawn from CANVASES. With weights, frames are drawn in
    proportion to them instead of once each."""

    def __init__(self, n: int, batch: int, weights: list[float] | None = None):
        self.n, self.batch, self.weights = n, batch, weights

    def __len__(self) -> int:
        return self.n // self.batch

    def __iter__(self):
        order = random.choices(range(self.n), self.weights, k=self.n) if self.weights else random.sample(range(self.n), self.n)
        for k in range(len(self)):
            size = random.choices([c for c, _ in CANVASES], [p for _, p in CANVASES])[0]
            yield [(i, size) for i in order[k * self.batch: (k + 1) * self.batch]]


def seed_worker(k: int) -> None:
    random.seed(torch.initial_seed() % 2**32)


def to_input(img: np.ndarray) -> np.ndarray:
    return ((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def loss_fn(pred, heat, wh, off, mask, weight):
    p, pwh, poff = pred
    p = p.clamp(1e-4, 1 - 1e-4)
    pos = heat.eq(1).float()
    focal = -((pos * (1 - p) ** 2 * torch.log(p) + (1 - pos) * (1 - heat) ** 4 * p**2 * torch.log(1 - p)) * weight).sum()
    n = pos.sum().clamp(min=1)
    reg = (F.l1_loss(pwh * mask, wh * mask, reduction="sum") * 0.1 + F.l1_loss(poff * mask, off * mask, reduction="sum"))
    return (focal + reg) / n


# --------------------------------------------------------------------------- decoding


def decode(heat: np.ndarray, wh: np.ndarray, off: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    """Peaks of the heatmap -> rows of (x0, y0, x1, y1, score) in input pixels."""
    h = heat[0]
    peak = (h == cv2.dilate(h, np.ones((3, 3), np.uint8))) & (h > threshold)
    ys, xs = np.nonzero(peak)
    out = []
    for y, x in zip(ys, xs):
        cx, cy = (x + off[0, y, x]) * STRIDE, (y + off[1, y, x]) * STRIDE
        bw, bh = wh[0, y, x] * STRIDE, wh[1, y, x] * STRIDE
        out.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, h[y, x]))
    return np.array(out, dtype=np.float32).reshape(-1, 5)


def iou(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


@torch.no_grad()
def evaluate(model, items: list[tuple[Path, list]], device, threshold: float = 0.3) -> tuple[float, float]:
    """Precision and recall against the labels at IoU 0.5, on frames prepared the way the tracker does it.
    A detection on a doubtful box counts neither way."""
    model.eval()
    tp = fp = fn = 0
    for path, labels in items:
        boxes, sure = split_boxes(labels)
        img, boxes = as_tracked(load(path), boxes)
        ph, pwh, poff = (t[0].cpu().numpy() for t in model(torch.from_numpy(to_input(img))[None].to(device))[:3])
        gts, doubt = boxes[sure], boxes[~sure]
        used = set()
        for d in sorted(decode(ph, pwh, poff, threshold), key=lambda d: -d[4]):
            j = max(range(len(gts)), key=lambda j: iou(d, gts[j]), default=None)
            if j is not None and j not in used and iou(d, gts[j]) >= 0.5:
                used.add(j)
                tp += 1
            elif not any(b[0] <= (d[0] + d[2]) / 2 <= b[2] and b[1] <= (d[1] + d[3]) / 2 <= b[3] for b in doubt):
                fp += 1
        fn += len(gts) - len(used)
    return tp / max(1, tp + fp), tp / max(1, tp + fn)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", default=["data/frames"], help="one or more folders of frames")
    ap.add_argument("--labels", nargs="+", default=["data/labels.json"], help="a label file for each folder")
    ap.add_argument("--hold-out", nargs="*", default=[], help="clip tags (the first 8 characters of a frame name) "
                    "to leave out altogether, for a test afterwards")
    ap.add_argument("--val", nargs="*", help="clip tags to validate on, instead of a random tenth of each folder")
    ap.add_argument("--paste", type=float, default=0.5, help="share of frames that get plates cut from other frames")
    ap.add_argument("--keep-last", action="store_true", help="export the weights of the last epoch, not those with the "
                    "best validation F1: with a handful of validation clips the best epoch is mostly luck")
    ap.add_argument("--out", default="models/plates.onnx")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)

    assert len(args.frames) == len(args.labels), "give a label file for each folder of frames"
    train: list[tuple[Path, list]] = []
    val: dict[str, list[tuple[Path, list]]] = {}
    for folder, file in zip(args.frames, args.labels):
        labels = json.loads(Path(file).read_text())
        items = [(Path(folder) / n, b) for n, b in sorted(labels.items()) if n[:8] not in args.hold_out]
        clips = sorted({p.name[:8] for p, _ in items})
        random.shuffle(clips)
        val_clips = set(clips) & set(args.val) if args.val is not None else set(clips[: max(1, len(clips) // 10)])  # whole clips, not frames
        train += [it for it in items if it[0].name[:8] not in val_clips]
        val[folder] = [it for it in items if it[0].name[:8] in val_clips]
        print(f"{folder}: {len(items)} frames from {len(clips)} clips, {len(val[folder])} frames of {len(val_clips)} clips for validation")

    # The frames of one clip are near-copies of each other, so a clip counts as the square root of their number.
    per_clip = Counter(p.name[:8] for p, _ in train)
    weights = [per_clip[p.name[:8]] ** -0.5 for p, _ in train]
    dl = torch.utils.data.DataLoader(Frames(train, args.paste), batch_sampler=Batches(len(train), args.batch, weights), num_workers=6,
                                     persistent_workers=True, worker_init_fn=seed_worker)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PlateNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl))
    best = 0.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, *want in dl:
            loss = loss_fn(model(x.to(device)), *(t.to(device) for t in want))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        line = f"epoch {epoch + 1}/{args.epochs} loss {total / len(dl):.3f}"
        if (epoch + 1) % 5 == 0 or epoch + 1 == args.epochs:
            scores = []
            for folder, items in val.items():
                if not items:
                    continue
                p, r = evaluate(model, items, device)
                scores.append(2 * p * r / max(1e-9, p + r))
                line += f"  {folder}: precision {p:.2f} recall {r:.2f} f1 {scores[-1]:.2f}"
            f1 = sum(scores) / max(1, len(scores))
            if f1 >= best or args.keep_last:
                best = f1
                torch.save(model.state_dict(), out.with_suffix(".pt"))
        print(line, flush=True)

    model.load_state_dict(torch.load(out.with_suffix(".pt")))
    model.eval().cpu()
    torch.onnx.export(
        model, torch.zeros(1, 3, *SIZE), str(out), input_names=["image"], output_names=["heat", "wh", "off"],
        dynamic_axes={"image": {0: "n", 2: "h", 3: "w"}}, opset_version=17, dynamo=False,
    )
    print(f"val f1 {best:.2f}; wrote {out}")


if __name__ == "__main__":
    main()
