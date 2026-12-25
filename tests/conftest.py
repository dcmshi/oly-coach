"""Shared fixtures. Everything is synthetic: no GPU, no network, no files outside tmp_path."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pytest

from . import synth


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
