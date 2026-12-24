"""Long weather histories (up to 60 days) and weather against normal.

Data (pulled from Earth Engine, data/extra/):
- features60_<set>.csv: the 7 ERA5-Land bands for each of the 60 days
  before the sample date, <band>_d0 ... <band>_d59, d0 = date - 60 (oldest),
  d59 = date - 1. The last 10 days (d50-d59) are the old 10-day inputs.
- clim_<set>.csv: <band>_clim_mean / <band>_clim_sd, mean and sd over
  1991-2020 of the daily values within +-15 days of the sample's day of
  year, at the sample point.

Arrays are aligned to the rows of data.load_task (2020 already dropped) or
data.load_map, and cached as float32 .npy files.

Input sets built here:
- window W (10, 30, 60): the last W days of the 60.
- channels: 'raw' (7 bands), 'anom' (anomaly and standardised anomaly per
  band: 14 channels), 'both' (raw + anomalies: 21 channels).
  anomaly = value - clim_mean; standardised anomaly = anomaly / clim_sd,
  set to missing where clim_sd is (near) zero.
- representation for tabular models: 'raw' (every day of every channel,
  day-major) or 'summary' (per channel: mean, min, max, OLS trend slope over
  the last 7/14/30/60 days (windows <= W), the last value; for raw rain also
  dry days (< 1 mm) and cumulative rain per window, the longest dry spell and
  days since the most recent day with >= 1 mm in the whole window: 0 if day
  d-1 was wet, W if no day of the window was). Days run oldest -> newest
  (the last column is d-1), so '_last' is d-1 and a positive slope means
  rising towards the sample date.
Scaling is unchanged: clip to the 0.1-99.9 percentiles and standardise with
training rows only; one set of statistics per daily channel shared by all
its days; summary features are scaled column by column; missing -> 0.
"""
import numpy as np
import pandas as pd

from .config import CACHE, DATA, ERA5
from .data import Arrays, _apply, _clip_scale, build_arrays, load_map, load_task

EXTRA = DATA / "extra"
N60 = 60
FILES = {"where": "all", "when": "xover", "mapmonth": "mapmonth"}
DRY_M = 0.001          # 1 mm of rain, in metres (ERA5 units)
SUM_WINDOWS = (7, 14, 30, 60)
SD_GUARD = 1e-3        # clim_sd below SD_GUARD * median sd of the band -> missing


def _frame(kind):
    return load_map() if kind == "mapmonth" else load_task(kind)


def load_long(kind):
    """(X60 (N, 60, 7), clim_mean (N, 7), clim_sd (N, 7)) aligned to the rows
    of load_task(kind) / load_map()."""
    f = CACHE / f"long_{kind}.npz"
    df = _frame(kind)
    if f.exists():
        z = np.load(f)
        assert (z["sample_id"] == df.sample_id.to_numpy()).all()
        return z["X"], z["cm"], z["csd"]
    sid = df.sample_id.to_numpy()
    cols60 = [f"{b}_d{i}" for i in range(N60) for b in ERA5]  # day-major
    h = pd.read_csv(EXTRA / f"features60_{FILES[kind]}.csv", dtype={c: np.float32 for c in cols60}).set_index("sample_id")
    h = h.reindex(sid)
    assert len(h) == len(sid)
    X = h[cols60].to_numpy(np.float32).reshape(len(sid), N60, len(ERA5))
    del h
    c = pd.read_csv(EXTRA / f"clim_{FILES[kind]}.csv").set_index("sample_id").reindex(sid)
    cm = c[[f"{b}_clim_mean" for b in ERA5]].to_numpy(np.float32)
    csd = c[[f"{b}_clim_sd" for b in ERA5]].to_numpy(np.float32)
    np.savez(f, sample_id=sid, X=X, cm=cm, csd=csd)
    return X, cm, csd


def channels(X, cm, csd, chans):
    """Daily channels (N, T, C) and their names."""
    names = []
    parts = []
    if chans in ("raw", "both"):
        parts.append(X); names += list(ERA5)
    if chans in ("anom", "both"):
        an = X - cm[:, None, :]
        med = np.nanmedian(csd, axis=0)
        sd = np.where(csd > SD_GUARD * med[None, :], csd, np.nan)
        z = an / sd[:, None, :]
        parts += [an, z]
        names += [f"{b}_anom" for b in ERA5] + [f"{b}_zanom" for b in ERA5]
    return np.concatenate(parts, axis=2).astype(np.float32), names


def _slope(x):
    """OLS slope per row of x (N, k) against day index, ignoring NaN."""
    k = x.shape[1]
    t = np.arange(k, dtype=np.float64)[None, :]
    w = np.isfinite(x)
    n = w.sum(1)
    xs = np.where(w, x, 0.0)
    tb = (t * w).sum(1) / np.maximum(n, 1)
    xb = xs.sum(1) / np.maximum(n, 1)
    dt = np.where(w, t - tb[:, None], 0.0)
    num = (dt * (xs - xb[:, None]) * w).sum(1)
    den = (dt ** 2).sum(1)
    out = np.where((n >= 2) & (den > 0), num / np.where(den > 0, den, 1), np.nan)
    return out


def _longest_run(b):
    """Longest run of True per row of a boolean (N, k) array."""
    best = np.zeros(b.shape[0], np.int32); cur = np.zeros(b.shape[0], np.int32)
    for j in range(b.shape[1]):
        cur = np.where(b[:, j], cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def days_since_wet(wet, W=None):
    """Days since the most recent wet day per row of a boolean (N, k) array
    ordered oldest -> newest (last column = day d-1). Yesterday wet -> 0;
    no wet day -> W (default k)."""
    wet = np.asarray(wet, bool)
    W = wet.shape[1] if W is None else W
    return np.where(wet.any(1), np.argmax(wet[:, ::-1], 1), W)


def summary(seq, names, W):
    """Summary features of the last W days of seq (N, T, C) (unscaled)."""
    s = seq[:, -W:, :].astype(np.float64)
    wins = sorted(set([k for k in SUM_WINDOWS if k <= W] + [W]))
    feats, fnames = [], []
    with np.errstate(all="ignore"):
        import warnings
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for j, nm in enumerate(names):
            x = s[:, :, j]
            feats.append(x[:, -1]); fnames.append(f"{nm}_last")
            for k in wins:
                xk = x[:, -k:]
                feats += [np.nanmean(xk, 1), np.nanmin(xk, 1), np.nanmax(xk, 1), _slope(xk)]
                fnames += [f"{nm}_mean{k}", f"{nm}_min{k}", f"{nm}_max{k}", f"{nm}_slope{k}"]
            if nm == "total_precipitation_sum":
                ok = np.isfinite(x)
                wet = ok & (x >= DRY_M)
                dry = ok & (x < DRY_M)
                for k in wins:
                    feats += [dry[:, -k:].sum(1).astype(float), np.nansum(x[:, -k:], 1)]
                    fnames += [f"rain_drydays{k}", f"rain_cum{k}"]
                feats.append(_longest_run(dry).astype(float)); fnames.append(f"rain_longest_dry{W}")
                # days since the most recent day with >= 1 mm: day d-1 (the last
                # column) wet -> 0, d-2 -> 1, ..., oldest day of the window -> W-1;
                # no wet day in the window -> W. (Before v4 this was W-1-k, i.e.
                # reversed: review finding F6.)
                last_wet = days_since_wet(wet, W)
                feats.append(last_wet.astype(float)); fnames.append("rain_days_since_wet")
    return np.stack(feats, 1).astype(np.float32), fnames


def build(kind, train_mask, W=10, chans="raw", rep="seq", fixed_cols=None, stats=None):
    """Arrays for window W and channel set chans.
    rep='seq': seq = (N, W, C) scaled daily channels (for LSTM, and flat =
    day-major raw columns for tabular models); rep='summary': seq is empty
    and fixed = [scaled summary features, fixed inputs].
    stats: statistics from a previous call (training rows) to apply as is."""
    df = _frame(kind)
    base = build_arrays(df, train_mask if stats is None else None, daily_vars=[],
                        fixed_cols=fixed_cols, stats=stats)
    X, cm, csd = load_long(kind)
    seq, names = channels(X[:, -W:, :], cm, csd, chans)
    tm = None if stats is not None else np.asarray(train_mask, bool)
    new = dict(base.stats)
    if rep == "seq":
        out = np.zeros_like(seq)
        for j, nm in enumerate(names):
            st = stats[nm] if stats is not None else _clip_scale(seq[tm, :, j].ravel())
            new[nm] = st
            out[:, :, j] = _apply(seq[:, :, j], st)
        a = Arrays(out, base.fixed, base.y, names, base.fixed_cols, base.meta, new)
        a.flat_cols = [f"{v}_d{i}" for i in range(W) for v in names] + list(base.fixed_cols)
        return a
    S, snames = summary(seq, names, W)
    Z = np.zeros_like(S)
    for j, nm in enumerate(snames):
        st = stats[nm] if stats is not None else _clip_scale(S[tm, j])
        new[nm] = st
        Z[:, j] = _apply(S[:, j], st)
    a = Arrays(np.zeros((len(S), 0, len(names)), np.float32), np.hstack([Z, base.fixed]).astype(np.float32),
               base.y, names, snames + list(base.fixed_cols), base.meta, new)
    a.flat_cols = snames + list(base.fixed_cols)
    return a


def split(task, fixed_cols, W=10, chans="raw", rep="seq"):
    """Train 2012-2018 / val 2019 arrays (2020 dropped by load_task)."""
    df = load_task(task)
    tr = (df.split == "train").to_numpy()
    va = (df.split == "val").to_numpy()
    a = build(task, tr, W, chans, rep, fixed_cols)
    t, v = a.subset(np.where(tr)[0]), a.subset(np.where(va)[0])
    t.flat_cols = v.flat_cols = a.flat_cols
    return t, v
