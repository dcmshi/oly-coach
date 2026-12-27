"""Teach the plate detector to also mark the bar's shaft, and export both as one ONNX model.

    python training/shaft_frames.py runs/session path/to/videos
    python training/train_shaft.py --epochs 30

Input: data/shaft/frames and data/shaft/labels.json (from shaft_frames.py), and the trained
plate detector's weights (models/plates.pt). Output: models/plates_shaft.onnx, which returns
what models/plates.onnx returns plus a fourth map, `shaft`: per cell, whether the lifter's bar
passes through it.

The plate detector is not changed. Its trunk is frozen and shared; only a second decoder for
the shaft map is trained, so the plate outputs of the new file are those of the old one, and
the shaft costs one small decoder per frame instead of a second network.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from train_plates import MEAN, SIZE, STD, STRIDE, PlateNet

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oly_coach.trackers.shaft import fit_line  # numpy and OpenCV only

SIGMA = 1.0  # cells: half-width of the mark along the shaft


class ShaftNet(nn.Module):
    """A PlateNet with a second decoder on the same trunk features."""

    def __init__(self, plates: PlateNet):
        super().__init__()
        self.plates = plates
        for p in plates.parameters():
            p.requires_grad_(False)

        def up(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

        self.u3, self.u2, self.u1 = up(512, 256), up(256 + 256, 128), up(128 + 128, 64)
        self.fuse = up(64 + 64, 64)
        self.head = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, 1, 1))
        self.head[-1].bias.data.fill_(-2.19)

    def train(self, mode: bool = True):
        super().train(mode)
        self.plates.eval()  # frozen: its batch-norm statistics must not move
        return self

    def shaft(self, c1, c2, c3, c4) -> torch.Tensor:
        y = F.interpolate(self.u3(c4), size=c3.shape[-2:], mode="bilinear", align_corners=False)
        y = F.interpolate(self.u2(torch.cat([y, c3], 1)), size=c2.shape[-2:], mode="bilinear", align_corners=False)
        y = F.interpolate(self.u1(torch.cat([y, c2], 1)), size=c1.shape[-2:], mode="bilinear", align_corners=False)
        return torch.sigmoid(self.head(self.fuse(torch.cat([y, c1], 1))))

    def forward(self, x: torch.Tensor):
        feats = self.plates.trunk(x)
        return (*self.plates.decode(*feats), self.shaft(*feats))


# ------------------------------------------------------------------------------- data


def augment(img: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Random scale, crop, flip, colour and blur. Returns the canvas, the moved points and the scale."""
    h, w = img.shape[:2]
    s = random.uniform(0.6, 1.3) * min(SIZE[0] / h, SIZE[1] / w)
    img = cv2.resize(img, (round(w * s), round(h * s)))
    h, w = img.shape[:2]
    canvas = np.full((SIZE[0], SIZE[1], 3), 114, dtype=np.uint8)
    ox = random.randint(min(0, SIZE[1] - w), max(0, SIZE[1] - w))
    oy = random.randint(min(0, SIZE[0] - h), max(0, SIZE[0] - h))
    x0, y0, sx, sy = max(0, ox), max(0, oy), max(0, -ox), max(0, -oy)
    cw, ch = min(w - sx, SIZE[1] - x0), min(h - sy, SIZE[0] - y0)
    canvas[y0: y0 + ch, x0: x0 + cw] = img[sy: sy + ch, sx: sx + cw]
    pts = pts * s + np.array([ox, oy])
    if random.random() < 0.5:
        canvas = canvas[:, ::-1].copy()
        pts = np.stack([SIZE[1] - pts[:, 0], pts[:, 1]], 1)
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + random.randint(0, 179)) % 180 if random.random() < 0.6 else hsv[..., 0]
    hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.0 if random.random() < 0.15 else 0.6, 1.4), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * random.uniform(0.6, 1.3), 0, 255)
    canvas = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if random.random() < 0.4:  # the frames this is for are the ones the plates were too blurred in
        k = random.choice((5, 9, 13, 19))
        canvas = cv2.blur(canvas, (1, k))
    return canvas, pts, s


def letterbox(img: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(SIZE[0] / h, SIZE[1] / w)
    img = cv2.resize(img, (round(w * s), round(h * s)))
    canvas = np.full((SIZE[0], SIZE[1], 3), 114, dtype=np.uint8)
    canvas[: img.shape[0], : img.shape[1]] = img
    return canvas, pts * s, s


def targets(a: np.ndarray, b: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
    """The shaft map for a bar from plate centre a to plate centre b (canvas pixels), and a loss weight.

    The line between the centres is marked. Past each centre the bar goes on (the sleeve), in view
    on the near side and hidden on the far side, so for a few radii there the answer is not
    scored either way.
    """
    oh, ow = SIZE[0] // STRIDE, SIZE[1] // STRIDE
    ys, xs = np.mgrid[:oh, :ow].astype(np.float32)
    a, b, r = a / STRIDE, b / STRIDE, r / STRIDE
    d = b - a
    length = float(np.hypot(*d)) + 1e-6
    t = ((xs - a[0]) * d[0] + (ys - a[1]) * d[1]) / length**2
    off = np.abs((xs - a[0]) * d[1] - (ys - a[1]) * d[0]) / length  # distance to the endless line
    tc = np.clip(t, 0, 1)
    dist = np.hypot(xs - (a[0] + tc * d[0]), ys - (a[1] + tc * d[1]))
    heat = np.exp(-(dist**2) / (2 * SIGMA**2)).astype(np.float32)
    beyond = ((t < 0) | (t > 1)) & (off < 3) & (np.abs(tc - t) * length < 3 * r)
    weight = np.where(beyond & (heat < 0.5), 0.0, 1.0).astype(np.float32)
    return heat[None], weight[None]


class Frames(torch.utils.data.Dataset):
    def __init__(self, root: Path, items: list[tuple[str, dict]], train: bool):
        self.root, self.items, self.train = root, items, train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        name, lab = self.items[i]
        img = cv2.imread(str(self.root / name))
        assert img is not None, f"unreadable image: {self.root / name}"
        pts = np.array([lab["a"], lab["b"]], dtype=np.float32)
        img, pts, s = augment(img, pts) if self.train else letterbox(img, pts)
        r = (lab["ra"] + lab["rb"]) / 2 * s
        heat, weight = targets(pts[0], pts[1], r)
        x = ((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
        return torch.from_numpy(x), torch.from_numpy(heat), torch.from_numpy(weight), torch.from_numpy(pts), r


def loss_fn(p: torch.Tensor, heat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-4, 1 - 1e-4)
    bce = -(heat * torch.log(p) + (1 - heat) * torch.log(1 - p)) * weight * (1 + 20 * heat)
    inter = (p * heat * weight).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / ((p * weight).sum((1, 2, 3)) + (heat * weight).sum((1, 2, 3)) + 1)
    return bce.sum() / weight.sum().clamp(min=1) + dice.mean()


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, float, float]:
    """Share of frames with a line found, and the median and 90th-percentile distance of the bar's
    true middle from that line, in plate radii."""
    model.eval()
    found, errs, n = 0, [], 0
    for x, _heat, _weight, pts, r in loader:
        maps = model.shaft(*model.plates.trunk(x.to(device))).cpu().numpy()
        for b in range(len(x)):
            n += 1
            line = fit_line(maps[b, 0])
            if line is None:
                continue
            found += 1
            mid = pts[b].numpy().mean(0) / STRIDE
            errs.append(abs((mid - line[:2]) @ np.array([-line[3], line[2]])) * STRIDE / float(r[b]))
    if not errs:
        return 0.0, float("nan"), float("nan")
    return found / max(1, n), float(np.median(errs)), float(np.percentile(errs, 90))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/shaft")
    ap.add_argument("--plates", default="models/plates.pt", help="weights of the trained plate detector")
    ap.add_argument("--out", default="models/plates_shaft.onnx")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hold-out", nargs="*", default=[], help="clip tags (the first 8 characters of a frame name) "
                    "to keep out of training as well as the random tenth")
    args = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)

    root = Path(args.data)
    labels = json.loads((root / "labels.json").read_text())
    clips = sorted({n.split("_")[0] for n in labels})
    random.shuffle(clips)
    val_clips = set(clips[: max(1, len(clips) // 10)]) | set(args.hold_out)  # whole clips, not frames
    items = sorted(labels.items())
    train = [it for it in items if it[0].split("_")[0] not in val_clips]
    val = [it for it in items if it[0].split("_")[0] in val_clips]
    print(f"{len(train)} train frames, {len(val)} val frames from {len(val_clips)} held-out clips")

    dl = torch.utils.data.DataLoader(Frames(root / "frames", train, True), batch_size=args.batch, shuffle=True,
                                     num_workers=4, drop_last=True, persistent_workers=True)
    vl = torch.utils.data.DataLoader(Frames(root / "frames", val, False), batch_size=args.batch, num_workers=2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    plates = PlateNet(pretrained=False)
    plates.load_state_dict(torch.load(args.plates, map_location="cpu"))
    model = ShaftNet(plates).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, heat, weight, _pts, _r in dl:
            with torch.no_grad():
                feats = model.plates.trunk(x.to(device))
            loss = loss_fn(model.shaft(*feats), heat.to(device), weight.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        line = f"epoch {epoch + 1}/{args.epochs} loss {total / len(dl):.3f}"
        if (epoch + 1) % 5 == 0 or epoch + 1 == args.epochs:
            found, med, p90 = evaluate(model, vl, device)
            line += f"  val: line found in {found:.0%}, off the bar's middle by {med:.2f} radii (median), {p90:.2f} (90th pct)"
            score = (1 - found) + p90
            if score <= best:
                best = score
                torch.save(model.state_dict(), out.with_suffix(".pt"))
        print(line, flush=True)

    model.load_state_dict(torch.load(out.with_suffix(".pt")))
    model.eval().cpu()
    torch.onnx.export(
        model, torch.zeros(1, 3, *SIZE), str(out), input_names=["image"], output_names=["heat", "wh", "off", "shaft"],
        dynamic_axes={"image": {0: "n", 2: "h", 3: "w"}}, opset_version=17, dynamo=False,
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
