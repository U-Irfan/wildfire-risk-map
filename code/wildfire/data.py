"""Loading, scaling and array building.

One sample = one place on one day. Inputs = the 10 days before the day
(d0 = day -10 ... d9 = day -1) plus fixed inputs.

Test year 2020 is locked: rows with split == 'test' are dropped as soon as
the files are read, so no experiment can score, tune on, or see them.

Sampling rules behind the two tasks (see README "Protocol notes"): the
where task's no-fire places avoid WUI fires in the round(lat, 1),
round(lon, 1) box +-3 days; the when task's same-place controls are dropped
if any California fire is in the floor(lat / 0.1), floor(lon / 0.1) box
+-3 days (so fires in busy boxes have fewer controls). Housing-density
bands were cut on all 2012-2020 fires (design only). 2020 rows of
samples_all carry 2010-map block values (history.py).

Scaling (reproduces the original): each input is clipped to its 0.1-99.9
percentiles and standardised (mean 0, sd 1). Statistics come from training
rows only. A daily variable uses one set of statistics pooled over all 10
days, so every day of a variable gets the same scaling. Missing values
(about 1.8%) become 0 after standardising. Fire-history counts and
distances, housing density and block area arrive already log1p-transformed
in history_features.csv (as in the original pipeline). Aspect enters as its
sine and cosine. The flattened matrix is day-major (all variables of day 0,
then day 1, ...), as in the original pipeline.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import (BLOCK, CACHE, DATA, ERA5, EXTRA_FILE, FIXED, HISTORY,
                     N_DAYS, TASK_FILES)

LOG1P = set()  # extra inputs are already transformed in history_features.csv
_RAW = {}


def daily_cols(var):
    return [f"{var}_d{i}" for i in range(N_DAYS)]


def load_extra():
    """Per-sample extra inputs (fire history + WUI block), keyed by sample_id."""
    if not EXTRA_FILE.exists():
        raise FileNotFoundError(f"{EXTRA_FILE} missing: run python -m wildfire.blocks && python -m wildfire.history")
    return pd.read_csv(EXTRA_FILE).drop(columns=["source"], errors="ignore")


def load_task(task):
    """Samples + raw features (+ history, + block if present) for 'where'
    (fire vs matched no-fire places) or 'when' (same place 7 days before /
    after). Test (2020) rows are removed here."""
    if task in _RAW:
        return _RAW[task]
    cache = CACHE / f"raw_{task}.pkl"
    sf, ff = TASK_FILES[task]
    if cache.exists():
        df = pd.read_pickle(cache)
    else:
        s = pd.read_csv(DATA / sf)
        s = s[s.split != "test"].copy()  # 2020 locked
        f = pd.read_csv(DATA / ff)
        df = s.merge(f, on="sample_id", how="left", validate="1:1")
        df = df.merge(load_extra(), on="sample_id", how="left", validate="1:1")
        df = df.copy()
        asp = np.deg2rad(df["aspect"].to_numpy(float))
        df["aspect_sin"], df["aspect_cos"] = np.sin(asp), np.cos(asp)
        df["date"] = pd.to_datetime(df["date"])
        df["year"] = df.date.dt.year
        fire_year = df[df.label == 1].set_index("pair_id").year
        df["pair_year"] = df.pair_id.map(fire_year).astype(int)
        df = df.reset_index(drop=True)
        df.to_pickle(cache)
    assert (df.split != "test").all()
    _RAW[task] = df
    return df


@dataclass
class Arrays:
    seq: np.ndarray          # (N, 10, V) standardised daily inputs
    fixed: np.ndarray        # (N, F) standardised fixed inputs
    y: np.ndarray            # (N,) 0/1
    daily_vars: list
    fixed_cols: list
    meta: pd.DataFrame       # sample_id, pair_id, lat, lon, date, ...
    stats: dict = field(default_factory=dict)

    @property
    def flat(self):
        """(N, 10V + F): day-major daily columns (all variables of d0, then d1,
        ...), then fixed inputs, as in the original pipeline."""
        n = len(self.y)
        return np.hstack([self.seq.reshape(n, -1), self.fixed]).astype(np.float32)

    @property
    def flat_names(self):
        return [f"{v}_d{i}" for i in range(N_DAYS) for v in self.daily_vars] + list(self.fixed_cols)

    def subset(self, idx):
        idx = np.asarray(idx)
        return Arrays(self.seq[idx], self.fixed[idx], self.y[idx], self.daily_vars,
                      self.fixed_cols, self.meta.iloc[idx].reset_index(drop=True),
                      self.stats)


def _clip_scale(train_vals):
    v = train_vals[np.isfinite(train_vals)]
    lo, hi = np.percentile(v, [0.1, 99.9])
    c = np.clip(v, lo, hi)
    mu, sd = c.mean(), c.std()
    return lo, hi, mu, (sd if sd > 0 else 1.0)


def _apply(x, st):
    lo, hi, mu, sd = st
    out = (np.clip(x, lo, hi) - mu) / sd
    return np.where(np.isfinite(out), out, 0.0)


def build_arrays(df, train_mask, daily_vars=ERA5, fixed_cols=FIXED, stats=None):
    """Standardise with statistics from rows where train_mask is True, or
    with given stats (e.g. training statistics applied to map cells)."""
    train_mask = np.asarray(train_mask, bool) if stats is None else None
    n = len(df)
    seq = np.zeros((n, N_DAYS, len(daily_vars)), np.float32)
    new_stats = {}
    for j, v in enumerate(daily_vars):
        x = df[daily_cols(v)].to_numpy(float)
        st = stats[v] if stats is not None else _clip_scale(x[train_mask].ravel())
        new_stats[v] = st
        seq[:, :, j] = _apply(x, st)
    fixed = np.zeros((n, len(fixed_cols)), np.float32)
    for j, c in enumerate(fixed_cols):
        x = df[c].to_numpy(float)
        if c in LOG1P:
            x = np.log1p(x)
        st = stats[c] if stats is not None and c in stats else _clip_scale(x[train_mask])
        new_stats[c] = st
        fixed[:, j] = _apply(x, st)
    meta_cols = [c for c in ["sample_id", "pair_id", "lat", "lon", "date",
                             "fire_acres", "label", "split", "year", "pair_year"]
                 if c in df]
    return Arrays(seq, fixed, df.label.to_numpy(np.int64), list(daily_vars),
                  list(fixed_cols), df[meta_cols].reset_index(drop=True), new_stats)


def load_map():
    """October 2019 map cell-days (5,003 WUI cells * 31 days): samples_mapmonth
    + features_mapmonth + extra inputs. The 'label' column of the samples file
    is a placeholder; observed fires are attached by the caller."""
    cache = CACHE / "raw_mapmonth.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    s = pd.read_csv(DATA / "samples_mapmonth.csv")
    f = pd.read_csv(DATA / "features_mapmonth.csv")
    df = s.merge(f, on="sample_id", how="left", validate="1:1")
    df = df.merge(load_extra(), on="sample_id", how="left", validate="1:1").copy()
    asp = np.deg2rad(df["aspect"].to_numpy(float))
    df["aspect_sin"], df["aspect_cos"] = np.sin(asp), np.cos(asp)
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df.date.dt.year
    df["pair_year"] = df.year
    df = df.reset_index(drop=True)
    df.to_pickle(cache)
    return df


def fixed_inputs(history=False):
    """Default fixed inputs; with history=True add the WUI block and fire
    history inputs (original pipeline order: block, then history)."""
    cols = list(FIXED)
    if history:
        cols += BLOCK + HISTORY
    return cols


def get_split(task, history=False, daily_vars=ERA5, fixed_cols=None):
    """Standard split: train = 2012-2018, val = 2019. Returns (train, val)."""
    df = load_task(task)
    if fixed_cols is None:
        fixed_cols = fixed_inputs(history)
    tr = (df.split == "train").to_numpy()
    va = (df.split == "val").to_numpy()
    a = build_arrays(df, tr, daily_vars, fixed_cols)
    return a.subset(np.where(tr)[0]), a.subset(np.where(va)[0])


# Task variants used throughout: name -> (task, history)
VARIANTS = {
    "where": ("where", False),          # where, conditions only (global inputs)
    "where_hist": ("where", True),      # where + fire history (+ block)
    "when": ("when", False),            # same-place / case-crossover
}
VARIANT_LABELS = {"where": "Where (conditions only)",
                  "where_hist": "Where + history + block",
                  "when": "When (same place)"}
