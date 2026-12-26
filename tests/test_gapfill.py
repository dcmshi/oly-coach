"""The plate gap-filling pass: what is asked of the model, and what of its answer is believed."""

from __future__ import annotations

import sys
import textwrap

import numpy as np
import pytest

from oly_coach import cli, gapfill
from oly_coach.types import BarTrack

from . import synth
from .test_cli import analysed, blank_clip

FPS = synth.FPS
R = 50.0
OFFSET = np.array([30.0, -4.0])  # the model's centre is the middle of the outline, not the hub


def plate(hidden=(), n: int | None = None) -> tuple[BarTrack, np.ndarray]:
    """A plate following a snatch, undetected in the `hidden` slices. Returns it and where it truly was."""
    x, y = synth.metric(synth.snatch()[0])
    truth = synth.to_track(x, y, origin=(140.0, 430.0)).xy_px[:n]
    xy, conf = truth.copy(), np.full(len(truth), 0.9)
    for sl in hidden:
        xy[sl], conf[sl] = np.nan, 0.0
    radius = np.where(conf > 0.5, R, np.nan)
    return BarTrack(xy, radius, conf, np.where(conf > 0.5, 0.8, np.nan)), truth


def followed(truth: np.ndarray, row: int = 0, frames=None, **over) -> gapfill.Followed:
    """What the worker returns for an object it followed perfectly, `OFFSET` from the hub."""
    f = np.arange(len(truth)) if frames is None else np.asarray(frames)
    m = len(f)
    cols = {"centre": truth[f] + OFFSET, "area": np.full(m, 7000.0), "solidity": np.full(m, 0.99), "score": np.full(m, 8.0)}
    for name, (where, value) in over.items():
        cols[name] = cols[name].copy()
        cols[name][np.isin(f, where)] = value
    return gapfill.Followed(f, np.full(m, row), cols["centre"], cols["area"], cols["solidity"], cols["score"], "test model")


def join(*parts: gapfill.Followed) -> gapfill.Followed:
    cat = lambda name: np.concatenate([getattr(p, name) for p in parts])  # noqa: E731
    return gapfill.Followed(cat("frame"), cat("object"), cat("centre"), cat("area"), cat("solidity"), cat("score"), parts[0].model)


GAP = slice(40, 62)  # the pull: blurred, so the detector misses it


# ------------------------------------------------------------------ the request


def test_nothing_is_asked_when_a_plate_was_seen_nearly_throughout():
    full, _ = plate()
    assert gapfill.request([full], FPS) is None
    few, _ = plate([slice(40, 43)])
    assert gapfill.request([few], FPS) is None
    hidden, _ = plate([GAP])
    other, _ = plate()  # the other plate was seen all through, so the bar never fell back to the wrists
    assert gapfill.request([hidden, other], FPS) is None


def test_request_shows_a_settled_detection_and_covers_the_gap():
    track, truth = plate([GAP])
    ask = gapfill.request([track], FPS)
    assert ask is not None and ask.plates == [0]
    t = int(ask.frames[0])
    assert track.conf[t] > 0.5 and np.linalg.norm(truth[t + 1] - truth[t - 1]) < 1.0  # at rest, so not blurred
    assert not GAP.start - 3 <= t < GAP.stop + 3  # and not on the edge of where the plate was lost
    x0, y0, x1, y1 = ask.boxes[0]
    assert (x0 + x1) / 2 == pytest.approx(truth[t, 0]) and (y0 + y1) / 2 == pytest.approx(truth[t, 1])
    assert y1 - y0 == pytest.approx(2 * R * 1.08) and x1 - x0 == pytest.approx(2 * R * 0.8 * 1.08)  # the ellipse, upright
    first, last = ask.spans[0]
    pad = round(gapfill.PAD_S * FPS)  # a second either side, and the prompt, within the clip
    assert first == max(0, min(t, GAP.start - pad)) and last == min(len(track) - 1, max(t, GAP.stop - 1 + pad))


def test_request_covers_only_what_no_plate_saw_and_skips_a_plate_never_seen():
    a, _ = plate([slice(30, 70)])
    b, _ = plate([slice(50, 90)])
    never = BarTrack(np.full_like(a.xy_px, np.nan), np.full(len(a), np.nan), np.zeros(len(a)))
    ask = gapfill.request([a, never, b], FPS)
    assert ask is not None and ask.plates == [0, 2]
    assert np.array_equal(gapfill.unseen([a, b]), (np.arange(len(a)) >= 50) & (np.arange(len(a)) < 70))
    pad = round(gapfill.PAD_S * FPS)
    for (first, last), t in zip(ask.spans, ask.frames):
        assert first == max(0, min(50 - pad, t)) and last == min(len(a) - 1, max(69 + pad, t))


def test_best_frame_falls_back_to_the_surest_detection():
    track, _ = plate([slice(0, 20), slice(22, None)])  # two detections: nothing has neighbours on both sides
    track.conf[21] = 0.95
    assert gapfill.best_frame(track) == 21
    assert gapfill.best_frame(BarTrack(np.full((5, 2), np.nan), np.full(5, np.nan), np.zeros(5))) is None


# ------------------------------------------------------------------ what is believed


def filled(track, got, ask=None):
    ask = ask or gapfill.request([track], FPS)
    return gapfill.fill([track], ask, got, FPS)


def test_gap_is_filled_at_the_hub_not_at_the_models_centre():
    track, truth = plate([GAP])
    (out,), outcome = filled(track, followed(truth))
    gap = np.arange(GAP.start, GAP.stop)
    assert outcome.filled[gap].all() and outcome.filled.sum() == len(gap) == outcome.wanted
    assert np.allclose(out.xy_px[gap], truth[gap], atol=0.5)  # the offset learnt where both saw it is taken off
    assert np.allclose(out.conf[gap], gapfill.FILLED_CONF) and np.allclose(out.radius_px[gap], R)
    seen = track.conf > 0.5
    assert np.array_equal(out.xy_px[seen], track.xy_px[seen]) and np.array_equal(out.conf[seen], track.conf[seen])
    assert "22 of them" in outcome.note() and "test model" in outcome.note() and not outcome.refused


def test_offset_that_drifts_as_the_bar_travels_is_followed():
    track, truth = plate([GAP])
    got = followed(truth)
    drift = np.linspace(0, 20, len(truth))[:, None] * [1.0, 0.0]  # perspective: 20 px over the clip
    got.centre += drift[got.frame]
    (out,), _ = filled(track, got)
    assert np.allclose(out.xy_px[GAP], truth[GAP], atol=1.5)


@pytest.mark.parametrize("what, value", [("area", 3000.0), ("area", 12000.0), ("solidity", 0.85), ("score", -1.0)])
def test_a_frame_that_does_not_look_like_the_whole_plate_is_left_to_the_wrists(what, value):
    track, truth = plate([GAP])
    bad = [45, 46, 47]
    (out,), outcome = filled(track, followed(truth, **{what: (bad, value)}))
    assert not outcome.filled[bad].any() and np.isnan(out.xy_px[bad]).all() and (out.conf[bad] == 0).all()
    assert outcome.filled.sum() == 22 - 3


def test_a_slightly_ragged_mask_all_through_is_still_used():
    """Started on a blurred frame the mask misses the sleeve: less convex everywhere, and still the plate."""
    track, truth = plate([GAP])
    got = followed(truth)
    got.solidity[:] = 0.92
    assert filled(track, got)[1].filled.sum() == 22


def test_frames_the_model_had_nothing_for_stay_empty():
    track, truth = plate([GAP])
    keep = np.r_[0:48, 55:len(truth)]  # hidden behind someone for a while
    (out,), outcome = filled(track, followed(truth, frames=keep))
    assert outcome.filled[40:48].all() and not outcome.filled[48:55].any() and outcome.filled[55:62].all()
    assert np.isnan(out.xy_px[48:55]).all()


def test_a_model_that_wandered_off_the_plate_is_not_used():
    track, truth = plate([GAP])
    got = followed(truth)
    got.centre[100:] += np.random.default_rng(0).normal(0, 60.0, (len(truth) - 100, 2))  # on something else from here
    (out,), outcome = filled(track, got)
    assert not outcome.filled.any() and np.array_equal(out.xy_px, track.xy_px, equal_nan=True)
    assert "Plate 1 was left as it was: the model and the detector disagreed" in outcome.note()
    assert "0 of them" in outcome.note()


def test_a_model_that_lost_the_plate_at_once_is_not_used():
    track, truth = plate([GAP])
    (_out,), outcome = filled(track, followed(truth, frames=np.arange(38, 46)))
    assert not outcome.filled.any() and "lost the plate almost at once" in outcome.refused[0]


def test_a_filled_frame_must_continue_the_detections_beside_it():
    track, truth = plate([GAP])
    got = followed(truth)
    got.centre[GAP.start] += [0.0, 80.0]  # a jump of 1.6 radii right after the last detection
    (_out,), outcome = filled(track, got)
    assert not outcome.filled[GAP.start] and outcome.filled[GAP.start + 1: GAP.stop].all()


def test_each_plate_is_judged_on_its_own_and_only_shared_gaps_are_filled():
    a, truth = plate([slice(30, 70)])
    b, _ = plate([slice(50, 90)])
    b.xy_px += [200.0, 0.0]
    ask = gapfill.request([a, b], FPS)
    wrong = followed(truth + np.array([200.0, 0.0]), row=1)
    wrong.centre[:] = [10.0, 10.0]  # stuck on a plate in the rack
    (out_a, out_b), outcome = gapfill.fill([a, b], ask, join(followed(truth), wrong), FPS)
    assert outcome.wanted == 20 and outcome.filled.sum() == 20 and outcome.filled[50:70].all()
    assert np.allclose(out_a.xy_px[50:70], truth[50:70], atol=0.5) and np.isnan(out_a.xy_px[30:50]).all()  # b saw those
    assert np.array_equal(out_b.xy_px, b.xy_px, equal_nan=True) and len(outcome.refused) == 1
    assert "Plate 2 was left as it was: the model was following something else" in outcome.refused[0]


# ------------------------------------------------------------------ through the command line

WORKER = """
    import argparse, sys
    import numpy as np
    ap = argparse.ArgumentParser()
    for name in ("--video", "--request", "--out", "--device"):
        ap.add_argument(name)
    a = ap.parse_args()
    MODE
    req = np.load(a.request)
    truth = np.load(sys.argv[0] + ".truth.npy")
    rows = [(f, k) for k, (lo, hi) in enumerate(req["spans"]) for f in range(lo, hi + 1)]
    frame, obj = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    assert req["boxes"].shape == (len(req["frames"]), 4) and all(lo <= f <= hi for f, (lo, hi) in zip(req["frames"], req["spans"]))
    print(f"gapfill: {len(rows)}/{len(rows)}", flush=True)
    print("noise the caller should not echo", flush=True)
    np.savez(a.out, frame=frame, object=obj, centre=(truth[frame] + [30.0, -4.0]).astype(np.float32),
             area=np.full(len(rows), 7000.0, np.float32), solidity=np.full(len(rows), 0.99, np.float32),
             score=np.full(len(rows), 8.0, np.float32), model="fake " + a.device, n_objects=len(req["frames"]))
    print("gapfill: done 0.1s on test", flush=True)
"""


@pytest.fixture
def clip(tmp_path, monkeypatch):
    """A cached snatch whose one plate was lost through the pull, and a stand-in worker that knows where it was."""
    track, truth = plate([GAP])
    out = tmp_path / "out"
    out.mkdir()
    pose = synth.pose_for_pull(BarTrack(truth, np.full(len(truth), R), np.ones(len(truth))))
    # the wrists are off the bar here, as they are when the hands are half hidden: only the plate says where it is
    for name in ("l_wrist", "r_wrist"):
        pose.xy_px[GAP, synth.KP[name], 1] += 25.0
    from oly_coach.trackers.barbell import fuse

    bar = fuse([track], pose, FPS)
    np.savez_compressed(out / "tracks.npz", bar_xy=bar.xy_px, bar_r=bar.radius_px, bar_conf=bar.conf, bar_aspect=bar.aspect,
                        plate0_xy=track.xy_px, plate0_r=track.radius_px, plate0_conf=track.conf, plate0_aspect=track.aspect,
                        pose_xy=pose.xy_px, pose_conf=pose.conf)

    def install(mode: str = ""):
        tools = tmp_path / "tools" / "gapfill"
        tools.mkdir(parents=True, exist_ok=True)
        script = tools / "worker.py"
        script.write_text(textwrap.dedent(WORKER).replace("MODE", mode), encoding="utf-8")
        np.save(str(script) + ".truth.npy", truth)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv(gapfill.PYTHON_ENV, sys.executable)

    return blank_clip(tmp_path / "snatch set 1.mp4", len(truth)), out, truth, install


def test_fill_gaps_flag_runs_the_worker_once_and_says_what_it_did(clip, capsys):
    src, out, _truth, install = clip
    install()
    args = ["analyze", str(src), "--no-video", "--no-keyframes", "--out", str(out)]
    assert cli.main(args) == 0
    plain = analysed(out)
    assert not (out / "gapfill.npz").exists() and not any("gap filling" in n for n in plain["notes"])  # only on request

    assert cli.main([*args, "--fill-gaps"]) == 0
    text = capsys.readouterr().out
    assert "plate gap filling over" in text and "plate gap filling: 22 of 22 frames without a plate filled" in text
    assert "noise the caller" not in text
    d = analysed(out)
    assert any(n.startswith("Plate gap filling (fake auto): no plate was detected in 22 frames; 22 of them") for n in d["notes"])
    assert d["lift"] == plain["lift"] and len(d["reps"]) == len(plain["reps"]) == 1
    assert not list(out.glob("gapfill.*.npz"))  # the request and the raw answer are tidied away

    assert cli.main([*args, "--fill-gaps"]) == 0  # kept beside the tracks and reused
    assert "using cached plate gap filling" in capsys.readouterr().out


def test_filled_frames_put_the_bar_on_the_plate_not_on_the_wrists(clip):
    src, out, truth, install = clip
    install()
    from oly_coach.trackers.barbell import fuse
    from oly_coach.types import PoseTrack

    with np.load(out / "tracks.npz") as z:
        track = BarTrack(z["plate0_xy"], z["plate0_r"], z["plate0_conf"], z["plate0_aspect"])
        pose = PoseTrack(z["pose_xy"], z["pose_conf"])
    ask = gapfill.request([track], FPS)
    got = gapfill.run(src, ask, out / "gapfill.npz", say=lambda line: None)
    better, _ = gapfill.fill([track], ask, got, FPS)
    before, after = fuse([track], pose, FPS), fuse(better, pose, FPS)
    middle = slice(GAP.start + 8, GAP.stop - 8)  # short stretches at either end are bridged anyway
    assert np.abs(before.xy_px[middle, 1] - truth[middle, 1]).max() > 5.0
    assert np.abs(after.xy_px[middle, 1] - truth[middle, 1]).max() < 1.0
    assert (after.conf[GAP] > 0.5).all() and (before.conf[middle] < 0.5).all()


def test_a_changed_request_is_not_answered_from_the_cache(clip, capsys):
    src, out, _truth, install = clip
    install()
    args = ["analyze", str(src), "--no-video", "--no-keyframes", "--fill-gaps", "--out", str(out)]
    assert cli.main(args) == 0
    with np.load(out / "gapfill.npz") as z:
        arrays = {k: z[k] for k in z.files}
    arrays["asked_spans"] = arrays["asked_spans"] + 1
    np.savez_compressed(out / "gapfill.npz", **arrays)
    capsys.readouterr()
    assert cli.main(args) == 0
    assert "using cached plate gap filling" not in capsys.readouterr().out


@pytest.mark.parametrize("mode, says", [
    ("print('gapfill: no checkpoint', file=sys.stderr); sys.exit(3)", "the gap-filling environment is incomplete: no checkpoint"),
    ("print('gapfill: video unreadable', file=sys.stderr); sys.exit(2)", "the gap-filling worker failed (2): video unreadable"),
    ("np.savez(a.out, frame=np.arange(3)); sys.exit(0)", "the gap-filling worker's result could not be read"),
])
def test_a_failed_pass_is_reported_and_the_analysis_still_finishes(clip, capsys, mode, says):
    src, out, _truth, install = clip
    install(mode)
    assert cli.main(["analyze", str(src), "--no-video", "--no-keyframes", "--fill-gaps", "--out", str(out)]) == 0
    assert f"plate gap filling skipped: {says}" in capsys.readouterr().out
    assert len(analysed(out)["reps"]) == 1 and not list(out.glob("gapfill*"))


def test_without_the_environment_the_pass_is_skipped(clip, capsys, monkeypatch):
    src, out, _truth, _install = clip
    monkeypatch.chdir(out)
    monkeypatch.setenv(gapfill.PYTHON_ENV, str(out / "no such python"))
    assert cli.main(["analyze", str(src), "--no-video", "--no-keyframes", "--fill-gaps", "--out", str(out)]) == 0
    assert "plate gap filling skipped: the gap-filling environment is not installed" in capsys.readouterr().out


def test_tracks_cached_without_plates_cannot_be_filled(clip, capsys):
    src, out, _truth, install = clip
    install()
    with np.load(out / "tracks.npz") as z:
        old = {k: z[k] for k in z.files if not k.startswith("plate")}
    np.savez_compressed(out / "tracks.npz", **old)
    assert cli.main(["analyze", str(src), "--no-video", "--no-keyframes", "--fill-gaps", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "plate gap filling skipped: these tracks were cached without separate plate tracks; pass --retrack-bar" in text
