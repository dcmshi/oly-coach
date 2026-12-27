"""Merging tracked plates, zero-shot boxes and a person's decisions into training labels."""

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

_path = Path(__file__).resolve().parents[1] / "training" / "build_labels.py"
_spec = importlib.util.spec_from_file_location("build_labels", _path)
assert _spec and _spec.loader
build_labels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_labels)


def boxes(n: int, *box: float) -> np.ndarray:
    return np.tile(np.array(box, float), (n, 1))


def track(tmp_path: Path, name: str, **plates: np.ndarray) -> None:
    (tmp_path / "tracks").mkdir(exist_ok=True)
    out: dict[str, np.ndarray] = {"frames": np.arange(len(next(iter(plates.values()))))}
    for k, b in plates.items():
        out |= {f"{k}_box": b, f"{k}_ok": np.isfinite(b).all(axis=1)}
    np.savez(tmp_path / "tracks" / f"{name}.npz", **out)  # type: ignore[arg-type]


def test_plate_cut_by_the_frame_edge_is_not_whole():
    b = boxes(60, 100, 50, 300, 250)
    b[:20, [1, 3]] = [0, 90]  # the top half of the lift is above the picture
    ok = build_labels.tracked(_npz(near=b), {}, (960, 960))["near"][1]
    assert not ok[:20].any()
    assert ok[20:].all()


def test_width_is_restored_when_an_upright_cuts_the_plate():
    b = boxes(5, 600, 200, 640, 300)
    fixed, ok = build_labels.tracked(_npz(right=b), {"width": {"right": [0.8, "left"]}}, (960, 960))["right"]
    assert fixed[0].tolist() == [600, 200, 680, 300]
    assert ok.all()


class _npz(dict):
    def __init__(self, **plates: np.ndarray):
        super().__init__({f"{k}_box": b for k, b in plates.items()} | {f"{k}_ok": np.ones(len(b), bool) for k, b in plates.items()})

    @property
    def files(self) -> list[str]:
        return list(self)


@pytest.mark.parametrize("shaft", ["line", "none", None])
def test_labels_from_a_clip(tmp_path: Path, shaft):
    name = "clip.mp4"
    track(tmp_path, "clip", left=boxes(3, 100, 200, 150, 300), right=boxes(3, 700, 220, 760, 330))
    (tmp_path / "frames").mkdir()
    frame = f"{build_labels.tag(name)}_000001.jpg"
    cv2.imwrite(str(tmp_path / "frames" / frame), np.zeros((480, 480, 3), np.uint8))  # half the working scale
    (tmp_path / "index.json").write_text(json.dumps({frame: {"clip": name, "frame": 1}}))
    auto = [[51, 101, 74, 149, 0.4],  # the left plate again
            [200, 300, 240, 360, 0.3],  # parked, confirmed
            [10, 10, 40, 40, 0.3],  # not a plate
            [300, 20, 330, 60, 0.3]]  # nobody said
    (tmp_path / "auto.json").write_text(json.dumps({frame: auto}))
    clip = {"plates": [[400, 600, 480, 720]], "not_plates": [[15, 15, 90, 90]]} | ({"shaft": shaft} if shaft else {})
    build_labels.do_labels({"clips": {name: clip}}, argparse.Namespace(data=str(tmp_path)))
    got = json.loads((tmp_path / "labels.json").read_text())[frame]
    assert [b[:4] for b in got if b[4] > 0] == [[50, 100, 75, 150], [350, 110, 380, 165], [200, 300, 240, 360]]
    assert [b[:4] for b in got if b[4] == 0] == [[300, 20, 330, 60]]
    lines = json.loads((tmp_path / "shaft_labels.json").read_text())
    if shaft == "line":
        assert lines[frame]["a"] == [62.5, 125]
        assert lines[frame]["b"] == [365, 137.5]
    else:
        assert lines == ({frame: {"none": True}} if shaft else {})


def test_labels_from_a_photo(tmp_path: Path):
    (tmp_path / "index.json").write_text("{}")
    (tmp_path / "auto.json").write_text(json.dumps({"p.jpg": [[0, 0, 10, 20, 0.5], [50, 0, 60, 20, 0.5], [5, 5, 9, 9, 0.2], [90, 0, 99, 9, 0.2]]}))
    photo = {"plates": [0, 1], "not_plates": [2], "shaft": [0, 1]}
    build_labels.do_labels({"clips": {}, "photos": {"p.jpg": photo}}, argparse.Namespace(data=str(tmp_path)))
    assert [b[4] for b in json.loads((tmp_path / "labels.json").read_text())["p.jpg"]] == [1.0, 1.0, 0.0]
    assert json.loads((tmp_path / "shaft_labels.json").read_text())["p.jpg"]["b"] == [55, 10]
