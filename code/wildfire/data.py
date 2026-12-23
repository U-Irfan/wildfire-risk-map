"""Loading, scaling and array building.

One sample = one place on one day. Inputs = the 10 days before the day
(d0 = day -10 ... d9 = day -1) plus fixed inputs.

Test year 2020 is locked: rows with split == 'test' are dropped as soon as
the files are read, so no experiment can score, tune on, or see them.

Scaling (reproduces the original): each input is clipped to its 0.1-99.9
percentiles and standardised (mean 0, sd 1). Statistics come from training
rows only. A daily variable uses one set of statistics pooled over all 10
days, so every day of a variable gets the same scaling. Missing values
(about 1.8%) become 0 after standardising. Fire-history counts and
distances, block housing density and block area are log1p-transformed
first (they are heavy-tailed).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import (BLOCK_FILE, CACHE, DATA, ERA5, FIXED, HISTORY, N_DAYS,
                     TASK_FILES)
from .history import load_history

LOG1P = set(HISTORY) | {"blk_huden", "blk_area_km2"}  # heavy-tailed
_RAW = {}


def daily_cols(var):
    return [f"{var}_d{i}" for i in range(N_DAYS)]


def load_block_features():
    """Optional SILVIS WUI block inputs (housing density, block size,
    vegetation share, ...) keyed by sample_id. Returns (df, columns) or
    (None, []) when block_features.csv is not present yet."""
    if not BLOCK_FILE.exists():
        return None, []
    b = pd.read_csv(BLOCK_FILE)
    cols = [c for c in b.columns if c != "sample_id"]
    return b, cols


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
        h = load_history(task, sf)
        df = df.merge(h, on="sample_id", how="left", validate="1:1")
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df["year"] = df.date.dt.year
        fire_year = df[df.label == 1].set_index("pair_id").year
        df["pair_year"] = df.pair_id.map(fire_year).astype(int)
        df = df.reset_index(drop=True)
        df.to_pickle(cache)
    b, bcols = load_block_features()
    if b is not None:
        df = df.merge(b, on="sample_id", how="left")
    assert (df.split != "test").all()
    _RAW[task] = df
    return df


def block_columns():
    return load_block_features()[1]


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
        """(N, 10V + F): var-major daily columns (v_d0..v_d9 per var), then fixed."""
        n = len(self.y)
        s = np.transpose(self.seq, (0, 2, 1)).reshape(n, -1)
        return np.hstack([s, self.fixed]).astype(np.float32)

    @property
    def flat_names(self):
        return [c for v in self.daily_vars for c in daily_cols(v)] + list(self.fixed_cols)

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


def build_arrays(df, train_mask, daily_vars=ERA5, fixed_cols=FIXED):
    """Standardise with statistics from rows where train_mask is True."""
    train_mask = np.asarray(train_mask, bool)
    n = len(df)
    seq = np.zeros((n, N_DAYS, len(daily_vars)), np.float32)
    stats = {}
    for j, v in enumerate(daily_vars):
        x = df[daily_cols(v)].to_numpy(float)
        st = _clip_scale(x[train_mask].ravel())
        stats[v] = st
        seq[:, :, j] = _apply(x, st)
    fixed = np.zeros((n, len(fixed_cols)), np.float32)
    for j, c in enumerate(fixed_cols):
        x = df[c].to_numpy(float)
        if c in LOG1P:
            x = np.log1p(x)
        st = _clip_scale(x[train_mask])
        stats[c] = st
        fixed[:, j] = _apply(x, st)
    meta_cols = [c for c in ["sample_id", "pair_id", "lat", "lon", "date",
                             "fire_acres", "label", "split", "year", "pair_year"]
                 if c in df]
    return Arrays(seq, fixed, df.label.to_numpy(np.int64), list(daily_vars),
                  list(fixed_cols), df[meta_cols].reset_index(drop=True), stats)


def fixed_inputs(history=False, block=True):
    """Default fixed inputs; with history=True add fire history and, if the
    block file is present, block features."""
    cols = list(FIXED)
    if history:
        cols += HISTORY
        if block:
            cols += block_columns()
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
