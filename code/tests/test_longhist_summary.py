"""Hand-made sequences for the summary features of wildfire/longhist.py.

Days run oldest -> newest: column 0 is the oldest day of the window, the last
column is day d-1 (the day before the sample date).

Run from code/:  python -m pytest -q tests/test_longhist_summary.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wildfire import longhist as L  # noqa: E402

RAIN = "total_precipitation_sum"
WET = 0.005   # 5 mm in metres (>= 1 mm threshold)


def rain_feats(rows, W=10):
    """Summary features of rain-only sequences (list of length-W lists, metres)."""
    seq = np.asarray(rows, np.float32)[:, :, None]
    S, names = L.summary(seq, [RAIN], W)
    return {n: S[:, j] for j, n in enumerate(names)}


def test_days_since_wet_direction():
    W = 10
    z = [0.0] * W
    yesterday = z[:-1] + [WET]           # wet on d-1
    two_ago = z[:-2] + [WET, 0.0]        # wet on d-2
    oldest = [WET] + z[1:]               # wet on the oldest day (d-10)
    never = z
    both = [WET] + z[1:-3] + [WET, 0.0, 0.0]   # oldest and d-3 wet: most recent counts
    f = rain_feats([yesterday, two_ago, oldest, never, both], W)
    assert f["rain_days_since_wet"].tolist() == [0, 1, 9, 10, 2]


def test_days_since_wet_threshold_and_missing():
    W = 10
    below = [0.0] * 9 + [0.0009]          # < 1 mm on d-1 is dry
    at = [0.0] * 9 + [L.DRY_M]            # exactly 1 mm counts as wet
    nan_last = [0.0] * 4 + [WET] + [0.0] * 4 + [np.nan]   # missing d-1, wet d-6
    f = rain_feats([below, at, nan_last], W)
    assert f["rain_days_since_wet"].tolist() == [10, 0, 5]


def test_days_since_wet_helper_matches_naive_loop():
    rng = np.random.default_rng(0)
    for W in (10, 30, 60):
        wet = rng.random((500, W)) < 0.15
        got = L.days_since_wet(wet, W)
        for i in range(len(wet)):
            idx = np.where(wet[i])[0]
            want = W if len(idx) == 0 else (W - 1 - idx.max())
            assert got[i] == want


def test_drydays_cum_and_longest_dry_use_the_latest_days():
    W = 10
    # wet on the 3 oldest days, dry for the 7 latest
    x = [WET] * 3 + [0.0] * 7
    f = rain_feats([x], W)
    assert f["rain_drydays7"][0] == 7            # last 7 days all dry
    assert f["rain_drydays10"][0] == 7
    assert np.isclose(f["rain_cum7"][0], 0.0)
    assert np.isclose(f["rain_cum10"][0], 3 * WET)
    assert f["rain_longest_dry10"][0] == 7
    # dry spell in the middle: longest run, not the trailing one
    y = [0.0] * 5 + [WET] + [0.0] * 2 + [WET, 0.0]
    g = rain_feats([y], W)
    assert g["rain_longest_dry10"][0] == 5
    assert g["rain_drydays7"][0] == 5            # last 7: 0,0,WET,0,0,WET,0


def test_last_mean_min_max_and_trend_sign():
    W = 10
    rising = np.arange(W, dtype=np.float32)          # 0 (oldest) .. 9 (d-1)
    seq = np.stack([rising, rising[::-1]])[:, :, None]
    S, names = L.summary(seq, ["temperature_2m_max"], W)
    f = {n: S[:, j] for j, n in enumerate(names)}
    assert f["temperature_2m_max_last"].tolist() == [9, 0]      # value on d-1
    assert np.allclose(f["temperature_2m_max_slope10"], [1, -1])  # warming towards the date is +
    assert np.allclose(f["temperature_2m_max_slope7"], [1, -1])
    # 7-day window = the 7 latest days (3..9 for the rising row)
    assert np.isclose(f["temperature_2m_max_mean7"][0], 6.0)
    assert f["temperature_2m_max_min7"][0] == 3 and f["temperature_2m_max_max7"][0] == 9
    assert f["temperature_2m_max_min7"][1] == 0 and f["temperature_2m_max_max7"][1] == 6


def test_window_takes_the_latest_days_of_a_longer_sequence():
    # a 60-day sequence summarised with W=10 must use days d-10..d-1 only
    x = np.zeros(60, np.float32)
    x[0] = WET           # 60 days ago: outside a 10-day window
    f = rain_feats([x[-10:]], 10)
    seq = x[None, :, None]
    S, names = L.summary(seq, [RAIN], 10)
    g = {n: S[:, j] for j, n in enumerate(names)}
    assert g["rain_days_since_wet"][0] == 10 == f["rain_days_since_wet"][0]
    S60, n60 = L.summary(seq, [RAIN], 60)
    assert dict(zip(n60, S60[0]))["rain_days_since_wet"] == 59
