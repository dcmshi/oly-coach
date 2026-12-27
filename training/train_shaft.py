"""Teach the plate detector to also mark the bar's shaft, and export both as one ONNX model.

    python training/shaft_frames.py runs/session path/to/videos
    python training/train_shaft.py --epochs 30

Input: data/shaft/frames and data/shaft/labels.json (from shaft_frames.py), and the trained
plate detector's weights (models/plates.pt). Output: models/plates_shaft.onnx, which returns
what models/plates.onnx returns plus a fourth map, `shaft`: per cell, whether the lifter's bar
passes through it.

A frame can also be labelled as having no line ({"none": true}): from side-on the bar points at the
camera, and the map has to stay empty however many racks and safety bars there are. Without such
frames the model has only ever been asked where the line is, never whether there is one.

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
from train_plates import LONG_SIDE, SIZE, STRIDE, Batches, PlateNet, as_tracked, load, seed_worker, to_input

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


def augment(img: np.ndarray, pts: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, float]:
    """Random scale, crop, flip, colour and blur. Returns the canvas, the moved points and the scale."""
    h, w = img.shape[:2]
    s = random.uniform(0.6, 1.3) * LONG_SIDE / max(h, w)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=random.choice((cv2.INTER_LINEAR, cv2.INTER_AREA)))
    h, w = img.shape[:2]
    canvas = np.full((*size, 3), 114, dtype=np.uint8)
    ox = random.randint(min(0, size[1] - w), max(0, size[1] - w))
    oy = random.randint(min(0, size[0] - h), max(0, size[0] - h))
    if len(pts):  # keep the middle of the bar in the crop
        cx, cy = pts.mean(0) * s
        if w > size[1]:
            ox = -int(np.clip(random.uniform(cx - 0.8 * size[1], cx - 0.2 * size[1]), 0, w - size[1]))
        if h > size[0]:
            oy = -int(np.clip(random.uniform(cy - 0.9 * size[0], cy - 0.1 * size[0]), 0, h - size[0]))
    x0, y0, sx, sy = max(0, ox), max(0, oy), max(0, -ox), max(0, -oy)
    cw, ch = min(w - sx, size[1] - x0), min(h - sy, size[0] - y0)
    canvas[y0: y0 + ch, x0: x0 + cw] = img[sy: sy + ch, sx: sx + cw]
    pts = pts * s + np.array([ox, oy])
    if random.random() < 0.5:
        canvas = canvas[:, ::-1].copy()
        pts = np.stack([size[1] - pts[:, 0], pts[:, 1]], 1)
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + random.randint(0, 179)) % 180 if random.random() < 0.6 else hsv[..., 0]
    hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.0 if random.random() < 0.15 else 0.6, 1.4), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * random.uniform(0.6, 1.3), 0, 255)
    canvas = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if random.random() < 0.4:  # the frames this is for are the ones the plates were too blurred in
        k = random.choice((5, 9, 13, 19))
        canvas = cv2.blur(canvas, (1, k))
    return canvas, pts, s


def targets(pts: np.ndarray, r: float, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The shaft map for a bar between two plate centres (canvas pixels), and a loss weight. No points, empty map.

    The line between the centres is marked. Past each centre the bar goes on (the sleeve), in view
    on the near side and hidden on the far side, so for a few radii there the answer is not
    scored either way.
    """
    oh, ow = size[0] // STRIDE, size[1] // STRIDE
    if not len(pts):
        return np.zeros((1, oh, ow), np.float32), np.ones((1, oh, ow), np.float32)
    ys, xs = np.mgrid[:oh, :ow].astype(np.float32)
    a, b, r = pts[0] / STRIDE, pts[1] / STRIDE, r / STRIDE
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


def points(lab: dict) -> tuple[np.ndarray, float]:
    """The two plate centres (none for a frame with no line to find) and the mean plate radius."""
    if lab.get("none"):
        return np.zeros((0, 2), np.float32), 0.0
    return np.array([lab["a"], lab["b"]], dtype=np.float32), (lab["ra"] + lab["rb"]) / 2


class Frames(torch.utils.data.Dataset):
    """Training frames. An index is (which frame, canvas size), as in train_plates.py."""

    def __init__(self, items: list[tuple[Path, dict]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, at: tuple[int, tuple[int, int]]):
        i, size = at
        path, lab = self.items[i]
        pts, r = points(lab)
        img, pts, s = augment(load(path), pts, size)
        return tuple(map(torch.from_numpy, (to_input(img), *targets(pts, r * s, size))))


def loss_fn(p: torch.Tensor, heat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-4, 1 - 1e-4)
    bce = -(heat * torch.log(p) + (1 - heat) * torch.log(1 - p)) * weight * (1 + 20 * heat)
    inter = (p * heat * weight).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / ((p * weight).sum((1, 2, 3)) + (heat * weight).sum((1, 2, 3)) + 1)
    return bce.sum() / weight.sum().clamp(min=1) + dice.mean()


@torch.no_grad()
def evaluate(model, items: list[tuple[Path, dict]], device) -> dict[str, float]:
    """On frames prepared the way the tracker does it: the share of bars with a line found, the median and
    90th-percentile distance of the bar's true middle from it in plate radii, the median error of its
    direction in degrees, and the share of frames without a bar to see in which a line was found."""
    model.eval()
    found, off, turn, bars, empty, false = 0, [], [], 0, 0, 0
    for path, lab in items:
        pts, r = points(lab)
        raw = load(path)
        img, pts = as_tracked(raw, np.tile(pts, 2))  # it moves boxes; a point twice over is one
        maps = model.shaft(*model.plates.trunk(torch.from_numpy(to_input(img))[None].to(device))).cpu().numpy()
        line = fit_line(maps[0, 0])
        if not len(pts):
            empty, false = empty + 1, false + (line is not None)
            continue
        bars += 1
        if line is None:
            continue
        found += 1
        a, b = pts[:, :2] / STRIDE
        r = r * LONG_SIDE / max(raw.shape[:2]) / STRIDE
        off.append(abs(((a + b) / 2 - line[:2]) @ np.array([-line[3], line[2]])) / r)
        d = (b - a) / np.hypot(*(b - a))
        turn.append(np.degrees(np.arccos(np.clip(abs(d @ line[2:4]), 0, 1))))
    nan = float("nan")
    return {"found": found / bars if bars else nan, "off": float(np.median(off)) if off else nan,
            "off90": float(np.percentile(off, 90)) if off else nan, "turn": float(np.median(turn)) if turn else nan,
            "false": false / empty if empty else nan}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/shaft"], help="folders with frames/ and a label file; "
                    "each folder is drawn from equally often, however many frames it has")
    ap.add_argument("--label-name", nargs="+", default=["labels.json"], help="the label file's name in each folder, or one for all")
    ap.add_argument("--plates", default="models/plates.pt", help="weights of the trained plate detector")
    ap.add_argument("--out", default="models/plates_shaft.onnx")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hold-out", nargs="*", default=[], help="clip tags (the first 8 characters of a frame name) "
                    "to leave out altogether, for a test afterwards")
    args = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)

    names = args.label_name * len(args.data) if len(args.label_name) == 1 else args.label_name
    train: list[tuple[Path, dict]] = []
    weights: list[float] = []
    val: dict[str, list[tuple[Path, dict]]] = {}
    for folder, name in zip(args.data, names):
        root = Path(folder)
        labels = json.loads((root / name).read_text())
        items = [(root / "frames" / n, lab) for n, lab in sorted(labels.items())]
        clips = sorted({p.name[:8] for p, _ in items} - set(args.hold_out))
        random.shuffle(clips)
        val_clips = set(clips[: max(1, len(clips) // 10)])  # whole clips, not frames
        mine = [it for it in items if it[0].name[:8] in set(clips) - val_clips]
        train += mine
        weights += [1 / len(mine)] * len(mine)
        val[folder] = [it for it in items if it[0].name[:8] in val_clips]
        print(f"{folder}: {len(mine)} train frames, {len(val[folder])} val frames from {len(val_clips)} clips")

    dl = torch.utils.data.DataLoader(Frames(train), batch_sampler=Batches(len(train), args.batch, weights), num_workers=6,
                                     persistent_workers=True, worker_init_fn=seed_worker)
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
        for x, heat, weight in dl:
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
            score = 0.0
            for folder, items in val.items():
                e = evaluate(model, items, device)
                line += (f"  {folder}: line found in {e['found']:.0%}, off by {e['off']:.2f} radii (median), {e['off90']:.2f} (90th pct), "
                         f"{e['turn']:.1f} deg; false line in {e['false']:.0%} of frames without")
                score += sum(v for v in (1 - e["found"], e["off90"], e["false"]) if v == v)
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
