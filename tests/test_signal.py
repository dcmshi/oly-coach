import numpy as np
import pytest

from oly_coach.signal import angle_deg, despike, fill_gaps, from_vertical_deg, smooth

NAN = np.nan

# ---------------------------------------------------------------- fill_gaps


def test_fill_gaps_respects_max_gap():
    x = np.array([0.0, NAN, 2.0, NAN, NAN, NAN, 6.0])
    assert np.allclose(fill_gaps(x), [0, 1, 2, 3, 4, 5, 6])
    out = fill_gaps(x, max_gap=2)
    assert out[1] == 1 and np.isnan(out[3:6]).all()


def test_fill_gaps_max_gap_is_inclusive():
    x = np.array([0.0, NAN, NAN, 3.0])
    assert np.allclose(fill_gaps(x, max_gap=2), [0, 1, 2, 3])
    assert np.isnan(fill_gaps(x, max_gap=1)[1:3]).all()


def test_fill_gaps_holds_edges():
    x = np.array([NAN, NAN, 5.0, 7.0, NAN])
    assert np.allclose(fill_gaps(x), [5, 5, 5, 7, 7])


def test_fill_gaps_short_edges_survive_max_gap():
    x = np.array([NAN, 5.0, 7.0, NAN])
    assert np.allclose(fill_gaps(x, max_gap=3), [5, 5, 7, 7])


def test_fill_gaps_all_nan_and_no_nan():
    assert np.isnan(fill_gaps(np.full(4, NAN))).all()
    x = np.array([1.0, 2.0, 4.0])
    out = fill_gaps(x)
    assert np.array_equal(out, x) and out is not x


def test_fill_gaps_does_not_modify_input_and_accepts_lists():
    x = np.array([0.0, NAN, 2.0])
    fill_gaps(x)
    assert np.isnan(x[1])
    assert np.allclose(fill_gaps([0, NAN, 2]), [0, 1, 2])


def test_fill_gaps_2d_columns_are_independent():
    x = np.array([[0.0, 10.0], [NAN, 20.0], [2.0, NAN], [3.0, 40.0]])
    out = fill_gaps(x)
    assert out.shape == x.shape
    assert np.allclose(out, [[0, 10], [1, 20], [2, 30], [3, 40]])
    out = fill_gaps(np.array([[0.0, 1.0], [NAN, NAN], [NAN, NAN], [3.0, 4.0]]), max_gap=1)
    assert np.isnan(out[1:3]).all()


# ------------------------------------------------------------------ despike


def test_despike_removes_a_glitch_and_keeps_the_rest():
    x = np.arange(30, dtype=float)
    x[12] = 500.0
    out = despike(x)
    assert out[12] == pytest.approx(12, abs=1.0)
    keep = np.arange(30) != 12
    assert np.array_equal(out[keep], x[keep])


def test_despike_leaves_smooth_signals_alone():
    t = np.linspace(0, 1, 120)
    for x in (np.sin(2 * np.pi * t), 3 * t, np.full(120, 2.5)):
        assert np.allclose(despike(x), x)


def test_despike_keeps_nans_and_skips_sparse_windows():
    x = np.array([1.0, NAN, 1.0, 1.0, 90.0, 1.0, 1.0, NAN, 1.0])
    out = despike(x)
    assert np.isnan(out[[1, 7]]).all() and out[4] == 1.0
    sparse = np.array([NAN, 5.0, NAN, NAN, NAN, NAN, NAN, NAN, 9.0])
    assert np.array_equal(despike(sparse), sparse, equal_nan=True)


def test_despike_2d():
    x = np.stack([np.arange(20.0), np.arange(20.0) * 2], axis=1)
    x[7, 1] = -300
    out = despike(x)
    assert out.shape == x.shape and np.array_equal(out[:, 0], x[:, 0])
    assert out[7, 1] == pytest.approx(14, abs=2.0)


# ------------------------------------------------------------------- smooth


@pytest.mark.parametrize("fps", [24.0, 30.0, 60.0, 120.0, 240.0])
def test_smooth_reproduces_a_quadratic_and_its_derivatives(fps):
    t = np.arange(0, 2, 1 / fps)
    x = 3 * t**2 + 2 * t + 1
    inner = slice(int(0.25 * fps), -int(0.25 * fps))  # the ends of a curved record are not followed exactly
    assert np.allclose(smooth(x, fps)[inner], x[inner], atol=0.01)
    assert np.allclose(smooth(x, fps, deriv=1)[inner], (6 * t + 2)[inner], atol=0.05)
    assert np.allclose(smooth(x, fps, deriv=2)[inner], 6.0, atol=0.3)


def test_smooth_derivative_of_a_sine():
    fps = 60.0
    t = np.arange(0, 3, 1 / fps)
    x = 0.5 * np.sin(2 * np.pi * 0.5 * t)
    v = smooth(x, fps, deriv=1)
    inner = slice(10, -10)
    assert np.allclose(v[inner], 0.5 * np.pi * np.cos(np.pi * t)[inner], atol=0.02)
    assert np.allclose(smooth(x, fps)[inner], x[inner], atol=0.002)


def test_smooth_reduces_noise():
    rng = np.random.default_rng(1)
    t = np.arange(0, 2, 1 / 60)
    clean = np.sin(2 * np.pi * t)
    noisy = clean + rng.normal(0, 0.05, len(t))
    assert np.std(smooth(noisy, 60.0) - clean) < 0.6 * np.std(noisy - clean)


def test_smooth_puts_nans_back_where_they_were():
    t = np.arange(0, 1, 1 / 60)
    x = 2 * t
    x[20:25] = NAN
    out = smooth(x, 60.0)
    assert np.isnan(out[20:25]).all() and np.isfinite(np.delete(out, np.s_[20:25])).all()
    assert np.allclose(np.delete(out, np.s_[20:25]), np.delete(2 * t, np.s_[20:25]), atol=1e-8)
    v = smooth(x, 60.0, deriv=1)
    assert np.isnan(v[20:25]).all() and np.allclose(np.delete(v, np.s_[20:25]), 2.0, atol=1e-6)


def test_smooth_all_nan():
    assert np.isnan(smooth(np.full(30, NAN), 60.0)).all()


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_smooth_inputs_too_short_to_filter(n):
    x = np.arange(n, dtype=float)
    assert np.array_equal(smooth(x, 60.0), x)
    assert np.array_equal(smooth(x, 60.0, deriv=1), np.zeros(n))


@pytest.mark.parametrize("n", [4, 5, 6, 9])
def test_smooth_short_inputs_are_differentiated_unfiltered(n):
    x = 2.0 * np.arange(n)
    assert np.allclose(smooth(x, 60.0), x)
    assert np.allclose(smooth(x, 60.0, deriv=1), 120.0)


def test_smooth_does_not_modify_input():
    x = np.arange(40.0)
    x[5] = NAN
    before = x.copy()
    smooth(x, 60.0)
    assert np.array_equal(x, before, equal_nan=True)


# ------------------------------------------------------------------- angles


@pytest.mark.parametrize(
    "a, b, c, expected",
    [
        ((1, 0), (0, 0), (0, 1), 90.0),
        ((-1, 0), (0, 0), (1, 0), 180.0),
        ((1, 0), (0, 0), (2, 0), 0.0),
        ((1, 0), (0, 0), (np.cos(np.pi / 3), np.sin(np.pi / 3)), 60.0),
        ((5, 5), (4, 4), (4, 9), 45.0),
    ],
)
def test_angle_deg(a, b, c, expected):
    # pixel-sized vectors: the guard against division by zero costs ~0.002 degrees on unit vectors
    got = angle_deg(100 * np.array([a], float), 100 * np.array([b], float), 100 * np.array([c], float))
    assert got.shape == (1,) and got[0] == pytest.approx(expected, abs=1e-3)


def test_angle_deg_tracks_and_degenerate_points():
    a = np.array([[1.0, 0.0], [0.0, 0.0], [NAN, 0.0]])
    b = np.zeros((3, 2))
    c = np.array([[0.0, 2.0], [0.0, 1.0], [0.0, 1.0]])
    got = angle_deg(a, b, c)
    assert got[0] == pytest.approx(90.0)
    assert np.isfinite(got[1])  # a == b: no division by zero
    assert np.isnan(got[2])


@pytest.mark.parametrize(
    "upper, facing, expected",
    [
        ((0, -1), 1, 0.0),  # image y grows downward: straight up
        ((1, -1), 1, 45.0),
        ((1, -1), -1, -45.0),
        ((-1, -1), -1, 45.0),
        ((1, 0), 1, 90.0),
        ((0, 1), 1, 180.0),
    ],
)
def test_from_vertical_deg(upper, facing, expected):
    got = from_vertical_deg(np.zeros((1, 2)), np.array([upper], float), facing)
    assert got[0] == pytest.approx(expected)


# ------------------------------------------------------------------- Butterworth behaviour


@pytest.mark.parametrize("fps", [30.0, 60.0, 240.0])
def test_smooth_is_three_db_down_at_the_cutoff_and_has_no_lag(fps):
    """4th-order zero-lag Butterworth: amplitude 1/sqrt(2) at the cut-off whatever the frame rate, phase untouched."""
    from oly_coach.signal import CUTOFF_HZ

    t = np.arange(0, 6, 1 / fps)
    inner = slice(int(fps), -int(fps))
    at_cutoff = np.sin(2 * np.pi * CUTOFF_HZ * t)
    out = smooth(at_cutoff, fps)
    assert np.std(out[inner]) / np.std(at_cutoff[inner]) == pytest.approx(1 / np.sqrt(2), abs=0.01)
    assert np.corrcoef(out[inner], at_cutoff[inner])[0, 1] > 0.999  # in phase
    slow = np.sin(2 * np.pi * 1.0 * t)  # a lift's own movement passes untouched
    assert np.allclose(smooth(slow, fps)[inner], slow[inner], atol=0.01)
    fast = np.sin(2 * np.pi * 12.0 * t)  # jitter is removed
    assert np.max(np.abs(smooth(fast, fps)[inner])) < 0.15


def test_cutoff_argument_changes_the_filter():
    t = np.arange(0, 4, 1 / 60)
    x = np.sin(2 * np.pi * 5.0 * t)
    inner = slice(60, -60)
    assert np.max(np.abs(smooth(x, 60.0, cutoff_hz=10.0)[inner])) > 0.9
    assert np.max(np.abs(smooth(x, 60.0, cutoff_hz=2.0)[inner])) < 0.1


def test_residual_cutoff_finds_where_the_signal_ends_and_the_noise_begins():
    from oly_coach.signal import residual_cutoff

    rng = np.random.default_rng(3)
    fps = 60.0
    t = np.arange(0, 10, 1 / fps)
    noise = rng.normal(0, 0.003, len(t))
    slow = 0.3 * np.sin(2 * np.pi * 0.5 * t) + noise
    quick = slow + 0.1 * np.sin(2 * np.pi * 5.0 * t)
    f_slow, f_quick = residual_cutoff(slow, fps), residual_cutoff(quick, fps)
    assert f_slow is not None and f_quick is not None
    assert f_slow < 4.0 < 5.0 < f_quick <= 0.4 * fps


def test_residual_cutoff_needs_a_signal():
    from oly_coach.signal import residual_cutoff

    assert residual_cutoff(np.zeros(100), 60.0) is None  # flat
    assert residual_cutoff(np.arange(10.0), 60.0) is None  # too short
    assert residual_cutoff(np.full(100, NAN), 60.0) is None
    assert residual_cutoff(np.sin(np.arange(100.0)), 6.0) is None  # too few frequencies to fit a line to
