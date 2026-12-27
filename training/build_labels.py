"""Turn tracked clips and checked photos into training frames and labels for both decoders.

    python training/build_labels.py frames spec.json --videos path/to/videos     # pick and save the frames
    python training/autolabel.py --frames data/mixed/frames --out data/mixed/auto.json
    python training/build_labels.py labels spec.json                             # merge into the two label files

A clip followed by track_labels.py says where the lifted bar's plates are. Everything else in the
picture that looks like a plate comes from the zero-shot labels, which are wrong often enough in
an unfamiliar gym that they only count where a person said so. spec.json holds those decisions:

    {"clips": {"clip.mp4": {"view": "side", "per_clip": 40,
                            "ignore": ["far"],                      tracked, but half hidden all the time
                            "width": {"right": [0.73, "left"]},     cut by an upright: width over height, true edge
                            "plates": [[112, 330, 264, 504]],       parked plates, confirmed by eye
                            "not_plates": [[430, 440, 580, 540]],   confirmed to be something else
                            "doubt": [[0, 540, 144, 958]],          boxes to add to the undecided ones
                            "rest": "not_plates",                   what to make of the others; default: undecided
                            "shaft": "line"}},
     "photos": {"1a2b3c4d.jpg": {"plates": [0, 3], "not_plates": [2], "add": [[10, 20, 80, 140]], "shaft": [0, 3]}}}

Boxes are at the 960 px scale. For a photo, or a frame of a clip cut from many shots, the numbers are
those of the zero-shot boxes, then of the added ones, and `shaft` names the two that are the bar's plates.
What nobody decided on is written with score 0,
which train_plates.py leaves out of the loss: a doubtful box teaches nothing either way.

`shaft` says what the shaft map should learn from the clip. "line": the bar runs across the picture
and is the line between the two tracked plates. "none": it points at the camera, so there is no line
to find, whatever else in the room is long, thin and straight. "skip" (the default): leave it out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

LONG_SIDE = 960


def tag(name: str) -> str:
    return hashlib.sha1(name.encode()).hexdigest()[:8]


def overlap(a, b) -> float:
    """Intersection over the smaller box, so a box round part of a plate matches the plate."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return max(0.0, w) * max(0.0, h) / max(small, 1e-9)


def iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def tracked(z, clip: dict, size: tuple[int, int]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per plate its boxes and whether each is a whole plate. Cut by the frame's edge or by a face blur, it is not."""
    w, h = size
    out = {}
    for f in z.files:
        if not f.endswith("_box"):
            continue
        name, b = f[:-4], z[f].copy()
        ok = z[f"{name}_ok"].copy()
        bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
        if name in clip.get("width", {}):
            ratio, edge = clip["width"][name]
            if edge == "left":
                b[:, 2] = b[:, 0] + ratio * bh
            else:
                b[:, 0] = b[:, 2] - ratio * bh
            bw = b[:, 2] - b[:, 0]
        edge = (b[:, 0] <= 2) | (b[:, 1] <= 2) | (b[:, 2] >= w - 2) | (b[:, 3] >= h - 2)
        free = ok & ~edge
        if free.any():
            ok &= ~edge | ((bh > 0.85 * np.nanmedian(bh[free])) & (bw > 0.85 * np.nanmedian(bw[free])))
        else:
            ok &= ~edge
        for i in np.flatnonzero(ok):
            near = bw[max(0, i - 30): i + 31]
            ok[i] = bw[i] > 0.7 * np.nanpercentile(near, 75)
        out[name] = b, ok
    return out


def clip_size(path: Path) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(path))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return round(w * LONG_SIDE / max(w, h)), round(h * LONG_SIDE / max(w, h))


def pick(plates: dict[str, tuple[np.ndarray, np.ndarray]], ignored: list[str], n: int) -> np.ndarray:
    """Indices of frames with a whole plate, spread evenly over the heights the bar reached."""
    use = [k for k in plates if k not in ignored]
    good = np.any([plates[k][1] for k in use], axis=0)
    y = np.nanmean([np.where(plates[k][1], (plates[k][0][:, 1] + plates[k][0][:, 3]) / 2, np.nan) for k in use], axis=0) \
        if good.any() else np.zeros(0)
    idx = np.flatnonzero(good)
    order = idx[np.argsort(y[idx], kind="stable")]
    half = np.linspace(0, len(order) - 1, min(n, len(order))).astype(int)  # by height, which favours the turning points
    return np.unique(order[half])


def save_frames(video: Path, want: dict[int, Path]) -> None:
    cap, i = cv2.VideoCapture(str(video)), 0
    while want and cap.grab():
        if i in want:
            ok, f = cap.retrieve()
            s = LONG_SIDE / max(f.shape[:2])
            if s < 1:  # small clips are stored as they are; the labels are at the 960 scale all the same
                f = cv2.resize(f, (round(f.shape[1] * s), round(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
            if ok:
                cv2.imwrite(str(want[i]), f, [cv2.IMWRITE_JPEG_QUALITY, 93])
            want.pop(i)
        i += 1
    cap.release()


def do_frames(spec: dict, args: argparse.Namespace) -> None:
    root = Path(args.data)
    (root / "frames").mkdir(parents=True, exist_ok=True)
    index = {}
    for name, clip in spec["clips"].items():
        video = Path(args.videos) / name
        want: dict[int, Path] = {}
        if clip.get("frames") is not None:  # no plates followed: an empty bar, or a clip cut from many shots
            want = {int(i): root / "frames" / f"{tag(name)}_{int(i):06d}.jpg" for i in clip["frames"]}
        else:
            with np.load(root / "tracks" / f"{Path(name).stem}.npz") as z:
                plates, frames = tracked(z, clip, clip_size(video)), z["frames"]
            for j in pick(plates, clip.get("ignore", []), clip.get("per_clip", 40)):
                want[int(frames[j])] = root / "frames" / f"{tag(name)}_{int(frames[j]):06d}.jpg"
        for i, p in want.items():
            index[p.name] = {"clip": name, "frame": i}
        save_frames(video, {i: p for i, p in want.items() if not p.exists()})
        print(f"{name}: {len(want)} frames", flush=True)
    (root / "index.json").write_text(json.dumps(index))


def do_labels(spec: dict, args: argparse.Namespace) -> None:
    root = Path(args.data)
    auto = json.loads((root / "auto.json").read_text())
    index = json.loads((root / "index.json").read_text())
    plates_out: dict[str, list] = {}
    shaft_out: dict[str, dict] = {}
    cache: dict[str, tuple] = {}
    for frame, at in index.items():
        clip = spec["clips"].get(at["clip"])
        if clip is None or not (root / "frames" / frame).exists():
            continue
        im = cv2.imread(str(root / "frames" / frame))
        assert im is not None, f"unreadable image: {frame}"
        up = LONG_SIDE / max(im.shape[:2])
        guesses = [[*(v * up for v in b[:4]), b[4]] for b in auto.get(frame, [])]
        sure, doubt, known = [], [], []
        if clip.get("frames") is None:
            if at["clip"] not in cache:
                with np.load(root / "tracks" / f"{Path(at['clip']).stem}.npz") as z:
                    size = round(im.shape[1] * up), round(im.shape[0] * up)
                    cache[at["clip"]] = tracked(z, clip, size), {int(f): j for j, f in enumerate(z["frames"])}
            plates, where = cache[at["clip"]]
            j = where[at["frame"]]
            for k, (b, ok) in plates.items():
                if np.isfinite(b[j]).all():
                    known.append(b[j])
                    (sure if ok[j] and k not in clip.get("ignore", []) else doubt).append([float(v) for v in b[j]])
            lines = [(b[j], ok[j]) for k, (b, ok) in plates.items() if k not in clip.get("ignore", [])]
            if clip.get("shaft") == "line" and len(lines) == 2 and all(ok for _, ok in lines):
                (a, _), (c, _) = lines
                shaft_out[frame] = {"a": [(a[0] + a[2]) / 2 / up, (a[1] + a[3]) / 2 / up],
                                    "b": [(c[0] + c[2]) / 2 / up, (c[1] + c[3]) / 2 / up],
                                    "ra": (a[3] - a[1]) / 2 / up, "rb": (c[3] - c[1]) / 2 / up}
        if clip.get("shaft") == "none":
            shaft_out[frame] = {"none": True}
        for g in guesses:
            if any(overlap(g, b) > 0.5 for b in known):
                continue  # the tracked box is the better one
            if any(iou(g, b) > 0.4 for b in clip.get("plates", [])):
                sure.append(g[:4])
            elif clip.get("rest") != "not_plates" and not any(overlap(g, b) > 0.6 for b in clip.get("not_plates", [])):
                doubt.append(g[:4])
        # a parked plate the zero-shot model did not see this time may be behind the lifter: say nothing about it
        doubt += [list(b) for b in clip.get("doubt", [])]
        doubt += [list(b) for b in clip.get("plates", []) if not any(iou(b, s) > 0.4 for s in sure + known)]
        plates_out[frame] = [[v / up for v in b] + [1.0] for b in sure] + [[v / up for v in b] + [0.0] for b in doubt]
    for frame, p in spec.get("photos", {}).items():
        boxes = [list(map(float, b[:4])) for b in auto.get(frame, [])]
        sure = p.get("plates", [])
        out = [[*b, 1.0 if i in sure else 0.0] for i, b in enumerate(boxes) if i not in p.get("not_plates", [])]
        plates_out[frame] = out + [[*b, 1.0] for b in p.get("add", [])] + [[*b, 0.0] for b in p.get("doubt", [])]
        if p.get("shaft") == "none":
            shaft_out[frame] = {"none": True}
        elif p.get("shaft"):
            a, c = ((boxes + p.get("add", []))[k] for k in p["shaft"])
            shaft_out[frame] = {"a": [(a[0] + a[2]) / 2, (a[1] + a[3]) / 2], "b": [(c[0] + c[2]) / 2, (c[1] + c[3]) / 2],
                                "ra": (a[3] - a[1]) / 2, "rb": (c[3] - c[1]) / 2}
    (root / "labels.json").write_text(json.dumps(plates_out))
    (root / "shaft_labels.json").write_text(json.dumps(shaft_out))
    n = sum(1 for v in plates_out.values() for b in v if b[4] > 0)
    print(f"{len(plates_out)} frames, {n} plates, {sum(map(len, plates_out.values())) - n} boxes left out of the loss; "
          f"{sum('a' in v for v in shaft_out.values())} shaft lines, {sum('none' in v for v in shaft_out.values())} frames with none")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("frames", "labels"))
    ap.add_argument("spec")
    ap.add_argument("--videos", default="")
    ap.add_argument("--data", default="data/mixed", help="holds tracks/, frames/, auto.json; labels are written here")
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    (do_frames if args.step == "frames" else do_labels)(spec, args)


if __name__ == "__main__":
    main()
