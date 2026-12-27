"""How frames and labels are prepared for training. Needs PyTorch, so it only runs in the training environment."""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import train_plates
import train_shaft

SIZE = (736, 736)


def test_undecided_box_is_left_out_of_the_loss():
    boxes = np.array([[100, 100, 200, 220], [400, 300, 500, 420]], np.float32)
    heat, _, _, mask, weight = train_plates.targets(boxes, np.array([True, False]), SIZE)
    assert mask.sum() == 1
    assert heat[0, 40, 37] == 1
    assert weight[0, 40, 37] == 1
    assert weight[0, 90, 112] == 0
    assert heat[0, 90, 112] == 0
    assert weight[0, 10, 10] == 1


def test_box_follows_the_plate_through_the_augmentation():
    img = np.full((960, 540, 3), 60, np.uint8)
    img[300:420, 200:300] = 250
    random.seed(0)
    for _ in range(20):
        out, boxes = train_plates.augment(img, np.array([[200, 300, 300, 420]], np.float32), np.array([False]), SIZE)
        x0, y0, x1, y1 = boxes[0]
        cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
        if 10 < cx < SIZE[1] - 10 and 10 < cy < SIZE[0] - 10 and cx - (x1 - x0) > 4:
            assert out[cy, cx].mean() > out[cy, int(cx - (x1 - x0) * 0.8)].mean() + 20 or out[cy, int(cx - (x1 - x0) * 0.8)].mean() == 114


def test_pasted_plate_takes_over_what_it_covers():
    random.seed(1)
    canvas = np.zeros((960, 960, 3), np.uint8)
    boxes = np.array([[0, 0, 960, 960], [5, 5, 9, 9]], np.float32)
    _, new, sure = train_plates.paste(canvas, boxes, np.array([True, True]), np.full((300, 300, 3), 200, np.uint8), np.array([50, 50, 250, 250]))
    assert len(new) == 3
    assert sure[0]
    assert sure[2]
    assert canvas.max() > 60


def test_a_frame_without_a_line_asks_for_an_empty_map():
    pts, r = train_shaft.points({"none": True})
    heat, weight = train_shaft.targets(pts, r, SIZE)
    assert heat.max() == 0
    assert weight.min() == 1
    pts, r = train_shaft.points({"a": [100, 300], "b": [500, 340], "ra": 60, "rb": 50})
    heat, weight = train_shaft.targets(pts, r, SIZE)
    assert heat[0, 80, 75] > 0.9
    assert weight.min() == 0  # the sleeves are not scored
