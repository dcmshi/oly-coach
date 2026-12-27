"""Shared fixtures. Everything is synthetic: no GPU, no network, no files outside tmp_path."""

from __future__ import annotations

import sys
import textwrap

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from oly_coach import body3d

from . import synth


@pytest.fixture(autouse=True)
def batch_in_process(monkeypatch):
    """`batch` analyses clips in this process, so that what a test patches is what runs."""
    monkeypatch.setenv("OLY_COACH_IN_PROCESS", "1")


@pytest.fixture(autouse=True)
def no_key_file(monkeypatch, tmp_path):
    """A real .env in the folder the tests run from is never read."""
    from oly_coach import review

    monkeypatch.setattr(review, "ENV_FILE", str(tmp_path / "no-such.env"))


@pytest.fixture(scope="session")
def squat_clip(tmp_path_factory):
    """(path, true plate centres) of a tiny one-rep squat-like clip, written once per session."""
    return synth.squat_video(tmp_path_factory.mktemp("clips") / "clip.mp4", reps=1)


@pytest.fixture(scope="session")
def snatch_bar():
    return synth.snatch()[0]


@pytest.fixture(scope="session")
def snatch_pose(snatch_bar):
    return synth.pose_for_pull(snatch_bar)


WORKER = """
    import argparse, sys
    import numpy as np
    ap = argparse.ArgumentParser()
    for name in ("--video", "--boxes", "--out", "--device", "--focal-px"):
        ap.add_argument(name)
    a = ap.parse_args()
    MODE
    req = np.load(a.boxes)
    frames = req["frames"]
    assert req["boxes"].shape == (len(frames), 4)
    joints = np.zeros((len(frames), 15, 3), np.float32)
    joints[:] = np.load(sys.argv[0] + ".joints.npy")
    print(f"body3d: {len(frames)}/{len(frames)}", flush=True)
    print("noise the caller should not echo", flush=True)
    np.savez(a.out, frames=frames, joints=joints, names=np.array(NAMES), up=np.array([0.0, -1.0, 0.0]),
             model="fake " + a.device, focal_px=float(a.focal_px or 1920))
    print("body3d: done 0.1s on test", flush=True)
"""


@pytest.fixture
def body3d_worker(tmp_path, monkeypatch):
    """Install a stand-in worker that honours the real one's command line and file formats."""

    def install(mode: str = "", joints: np.ndarray | None = None):
        tools = tmp_path / "tools" / "body3d"
        tools.mkdir(parents=True, exist_ok=True)
        script = tools / "worker.py"
        script.write_text(textwrap.dedent(WORKER).replace("MODE", mode).replace("NAMES", repr(list(body3d.NAMES))), encoding="utf-8")
        np.save(str(script) + ".joints.npy", (synth.figure3d(knee=100, trunk=20, shin=15, n=1) if joints is None else joints)[0])
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv(body3d.PYTHON_ENV, sys.executable)
        return script

    return install
