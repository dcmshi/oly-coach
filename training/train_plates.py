"""Train a small CenterNet-style plate detector and export it to ONNX.

    python training/train_plates.py --epochs 40

Input: data/frames/*.jpg and data/labels.json (from autolabel.py).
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
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

STRIDE = 4
SIZE = (960, 544)  # (h, w) training canvas; portrait phone video at 960 long side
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


def augment(img: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Random scale, crop, flip and colour. Hue is shifted freely so the detector learns
    'plate', not 'red thing': other gyms have black, blue, green and yellow bumpers."""
    h, w = img.shape[:2]
    s = random.uniform(0.6, 1.3) * min(SIZE[0] / h, SIZE[1] / w)
    img = cv2.resize(img, (round(w * s), round(h * s)))
    boxes = boxes * s
    h, w = img.shape[:2]
    canvas = np.full((SIZE[0], SIZE[1], 3), 114, dtype=np.uint8)
    ox = random.randint(min(0, SIZE[1] - w), max(0, SIZE[1] - w))
    oy = random.randint(min(0, SIZE[0] - h), max(0, SIZE[0] - h))
    x0, y0 = max(0, ox), max(0, oy)
    sx, sy = max(0, -ox), max(0, -oy)
    cw, ch = min(w - sx, SIZE[1] - x0), min(h - sy, SIZE[0] - y0)
    canvas[y0: y0 + ch, x0: x0 + cw] = img[sy: sy + ch, sx: sx + cw]
    boxes = boxes + np.array([ox, oy, ox, oy])
    if random.random() < 0.5:
        canvas = canvas[:, ::-1].copy()
        boxes = np.stack([SIZE[1] - boxes[:, 2], boxes[:, 1], SIZE[1] - boxes[:, 0], boxes[:, 3]], 1) if len(boxes) else boxes
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + random.randint(0, 179)) % 180 if random.random() < 0.6 else hsv[..., 0]
    hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.0 if random.random() < 0.15 else 0.6, 1.4), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * random.uniform(0.6, 1.3), 0, 255)
    canvas = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if random.random() < 0.3:  # lifts are fast: teach it vertical motion blur
        k = random.choice((5, 9, 13))
        canvas = cv2.blur(canvas, (1, k))
    return canvas, boxes


def letterbox(img: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    s = min(SIZE[0] / h, SIZE[1] / w)
    img = cv2.resize(img, (round(w * s), round(h * s)))
    canvas = np.full((SIZE[0], SIZE[1], 3), 114, dtype=np.uint8)
    canvas[: img.shape[0], : img.shape[1]] = img
    return canvas, boxes * s


def targets(boxes: np.ndarray):
    oh, ow = SIZE[0] // STRIDE, SIZE[1] // STRIDE
    heat = np.zeros((1, oh, ow), np.float32)
    wh = np.zeros((2, oh, ow), np.float32)
    off = np.zeros((2, oh, ow), np.float32)
    mask = np.zeros((1, oh, ow), np.float32)
    ys, xs = np.mgrid[:oh, :ow]
    for x0, y0, x1, y1 in boxes:
        cx, cy, bw, bh = (x0 + x1) / 2 / STRIDE, (y0 + y1) / 2 / STRIDE, (x1 - x0) / STRIDE, (y1 - y0) / STRIDE
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < ow and 0 <= iy < oh) or bw < 2 or bh < 2:
            continue
        sigma = max(1.0, min(bw, bh) / 6)
        heat[0] = np.maximum(heat[0], np.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * sigma**2)))
        wh[:, iy, ix] = (bw, bh)
        off[:, iy, ix] = (cx - ix, cy - iy)
        mask[0, iy, ix] = 1
    return heat, wh, off, mask


class Frames(torch.utils.data.Dataset):
    def __init__(self, root: Path, items: list[tuple[str, list]], train: bool):
        self.root, self.items, self.train = root, items, train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        name, labels = self.items[i]
        img = cv2.imread(str(self.root / name))
        assert img is not None, f"unreadable image: {self.root / name}"
        boxes = np.array([b[:4] for b in labels], dtype=np.float32).reshape(-1, 4)
        img, boxes = augment(img, boxes) if self.train else letterbox(img, boxes)
        x = ((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
        return (torch.from_numpy(x), *map(torch.from_numpy, targets(boxes)))


def loss_fn(pred, heat, wh, off, mask):
    p, pwh, poff = pred
    p = p.clamp(1e-4, 1 - 1e-4)
    pos = heat.eq(1).float()
    focal = -(pos * (1 - p) ** 2 * torch.log(p) + (1 - pos) * (1 - heat) ** 4 * p**2 * torch.log(1 - p)).sum()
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
def evaluate(model, loader, device, threshold: float = 0.3) -> tuple[float, float]:
    """Precision and recall against the (auto-generated) labels at IoU 0.5."""
    model.eval()
    tp = fp = fn = 0
    for x, _heat, wh, off, mask in loader:
        ph, pwh, poff = (t.cpu().numpy() for t in model(x.to(device)))
        for b in range(len(x)):
            det = decode(ph[b], pwh[b], poff[b], threshold)
            m = mask[b, 0].numpy()
            gts = []
            for y, xx in zip(*np.nonzero(m)):
                cx, cy = (xx + off[b, 0, y, xx].item()) * STRIDE, (y + off[b, 1, y, xx].item()) * STRIDE
                bw, bh = wh[b, 0, y, xx].item() * STRIDE, wh[b, 1, y, xx].item() * STRIDE
                gts.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
            used = set()
            for d in det:
                j = max(range(len(gts)), key=lambda j: iou(d, gts[j]), default=None)
                if j is not None and j not in used and iou(d, gts[j]) >= 0.5:
                    used.add(j)
                    tp += 1
                else:
                    fp += 1
            fn += len(gts) - len(used)
    return tp / max(1, tp + fp), tp / max(1, tp + fn)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--labels", default="data/labels.json")
    ap.add_argument("--out", default="models/plates.onnx")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)

    labels = json.loads(Path(args.labels).read_text())
    clips = sorted({n.split("_")[0] for n in labels})
    random.shuffle(clips)
    val_clips = set(clips[: max(1, len(clips) // 10)])  # hold out whole clips, not frames
    items = sorted(labels.items())
    train = [it for it in items if it[0].split("_")[0] not in val_clips]
    val = [it for it in items if it[0].split("_")[0] in val_clips]
    print(f"{len(train)} train frames, {len(val)} val frames from {len(val_clips)} held-out clips")

    root = Path(args.frames)
    dl = torch.utils.data.DataLoader(Frames(root, train, True), batch_size=args.batch, shuffle=True, num_workers=4,
                                     drop_last=True, persistent_workers=True)
    vl = torch.utils.data.DataLoader(Frames(root, val, False), batch_size=args.batch, num_workers=2)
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
        for x, heat, wh, off, mask in dl:
            loss = loss_fn(model(x.to(device)), heat.to(device), wh.to(device), off.to(device), mask.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        line = f"epoch {epoch + 1}/{args.epochs} loss {total / len(dl):.3f}"
        if (epoch + 1) % 5 == 0 or epoch + 1 == args.epochs:
            p, r = evaluate(model, vl, device)
            f1 = 2 * p * r / max(1e-9, p + r)
            line += f"  val precision {p:.2f} recall {r:.2f} f1 {f1:.2f}"
            if f1 >= best:
                best = f1
                torch.save(model.state_dict(), out.with_suffix(".pt"))
        print(line, flush=True)

    model.load_state_dict(torch.load(out.with_suffix(".pt")))
    model.eval().cpu()
    torch.onnx.export(
        model, torch.zeros(1, 3, *SIZE), str(out), input_names=["image"], output_names=["heat", "wh", "off"],
        dynamic_axes={"image": {0: "n", 2: "h", 3: "w"}}, opset_version=17, dynamo=False,
    )
    print(f"best val f1 {best:.2f}; wrote {out}")


if __name__ == "__main__":
    main()
