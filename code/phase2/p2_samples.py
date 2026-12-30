"""Phase 2 step "samples": matched fire / no-fire samples for the contiguous US.

Same rules as the California pipeline (wildfire/build_samples.py), vectorised
for ~10x more fires, with one deliberate change: no-fire places are drawn from
the fire's OWN STATE (California had one state, so this is the same rule there).
Without it a Georgia fire could be matched with a Montana control and the
"where" task would mostly learn climate zones.

  fires     FPA FOD (6th ed.) 2001-2020, any size, point inside an Intermix or
            Interface block of the latest WUI map at or before the fire year
            (2001-09 -> 2000 map, 2010-19 -> 2010 map, 2020 -> 2020 map)
  where     2 no-fire rows per fire: same year, fire date +-30 days, a WUI block
            of the same state and the same housing-density band (deciles of the
            fires' housing density, cut per map decade), block picked with
            probability ~ area, point = block centroid (may cross New Year, not
            before 2001; keeps the fire's split).  Rejected if any WUI fire
            is in the same 0.1 deg box (round) within +-3 days.
  when      same-place controls: the fire's point 7 days before and after;
            dropped if ANY FOD fire (WUI or not) is in the same 0.1 deg box
            (floor) within +-3 days.  Controls keep the fire's split and pair_id.
  split     <=2018 train, 2019 validation, 2020 test (locked).
  history   for every row: all FOD fires (any size/cause) in the 10 years before
            the reference date (the fire's own date for "when" controls, so a
            d+7 control cannot see its own fire): counts within 1/5/10 km and
            distance to the nearest (searched up to 50 km).  Measured from the
            BLOCK CENTROID for fires and controls alike (review finding: FOD
            points repeat exactly, so a fire point "sees" earlier reports at
            0 m while a centroid control never can).
Outputs in <root>\\samples: conus_where.parquet, conus_when.parquet (fire rows
+ controls), conus_history.parquet, sample_summary.json.
ids: where 60,000,000+, when-controls 70,000,000+ (fire rows keep their ids).
"""
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from p2_common import HERE, LOGS, Waiting, log

SEED = 0
NEG_PER_POS = 2
SEASON_DAYS = 30
BURN_DAYS = 3
XOVER_DAYS = 7
N_BINS = 10
HIST_YEARS = 10
HIST_RADII = (1.0, 5.0, 10.0)
NEAR_MAX_KM = 50.0
EARTH_KM = 6371.0088
ID_WHERE, ID_WHEN = 60_000_000, 70_000_000
VEG_FOR = {1990: 1992, 2000: 2001, 2010: 2011, 2020: 2019}
CONUS = set("AL AZ AR CA CO CT DE DC FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV "
            "NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())


def split_of(year):
    y = np.asarray(year)
    return np.where(y <= 2018, "train", np.where(y == 2019, "val", "test"))


def day_int(d):
    return pd.to_datetime(d).values.astype("datetime64[D]").astype(np.int64)


def key_round(lat, lon, day):
    """0.1 deg box (rounded) + day -> one int64 key."""
    la = np.round(np.asarray(lat, float) * 10).astype(np.int64) + 1000
    lo = np.round(np.asarray(lon, float) * 10).astype(np.int64) + 2000
    return (la * 4000 + lo) * 100000 + np.asarray(day, np.int64)


def key_floor(lat, lon, day):
    la = np.floor(np.asarray(lat, float) / 0.1).astype(np.int64) + 1000
    lo = np.floor(np.asarray(lon, float) / 0.1).astype(np.int64) + 2000
    return (la * 4000 + lo) * 100000 + np.asarray(day, np.int64)


def burn_keys(lat, lon, day, keyfn):
    ks = [keyfn(lat, lon, day + off) for off in range(-BURN_DAYS, BURN_DAYS + 1)]
    return np.unique(np.concatenate(ks))


# ------------------------------------------------------------------ inputs
def load_inputs(root):
    bdir = root / "blocks"
    bpath, fpath = bdir / "blocks_west.csv.gz", bdir / "fires_in_wui_west.csv"
    if not (bpath.exists() and fpath.exists()):
        raise Waiting("WUI export not done yet")
    t = time.time()
    fires = pd.read_csv(fpath, low_memory=False)
    fires["date"] = pd.to_datetime(fires["discovery_date"]).dt.normalize()
    fires = fires[fires.state.isin(CONUS) & fires.date.dt.year.between(2001, 2020)]
    fires = fires.dropna(subset=["latitude", "longitude"]).drop_duplicates("fod_id")
    usecols = None
    blocks = pd.read_csv(bpath, low_memory=False, usecols=usecols)
    blocks = blocks[blocks.state.isin(CONUS)].reset_index(drop=True)
    log("samples: %d FOD fires 2001-2020, %d blocks (%.1f min)"
        % (len(fires), len(blocks), (time.time() - t) / 60))
    return fires.reset_index(drop=True), blocks


def block_feats(df, decade, prefix=""):
    """Block attributes of the map decade, renamed to fixed feature names."""
    out = pd.DataFrame(index=df.index)
    g = lambda c: df[prefix + c] if prefix + c in df else np.nan
    out["huden"] = g("huden_%d" % decade)
    prev = decade - 10
    out["huden_prev"] = g("huden_%d" % prev) if prev >= 1990 else np.nan
    out["veg_pct"] = g("veg_%d" % VEG_FOR[decade])
    out["wui_flag"] = g("wui_flag_%d" % decade)
    out["wui_class"] = g("wui_class_%d" % decade)
    out["block_area_km2"] = df[prefix + "area_km2"] if prefix + "area_km2" in df else df.get("block_area_km2")
    out["wui_decade"] = decade
    return out


# ------------------------------------------------------------------ where
def build_where(fires_wui, blocks, rng):
    pos = fires_wui.copy()
    pos["dec"] = pos["wui_decade"].astype(int)
    rows = []
    t0 = time.time()
    for dec, pd_dec in pos.groupby("dec"):
        dens = pd_dec["huden_%d" % dec].fillna(0).to_numpy(float)
        edges = np.quantile(dens, np.linspace(0.1, 0.9, N_BINS - 1))
        fbin = np.digitize(dens, edges)
        wb = blocks[blocks["wui_flag_%d" % dec].fillna(0).astype(int) > 0]
        bbin = np.digitize(wb["huden_%d" % dec].fillna(0).to_numpy(float), edges)
        barea = wb["area_km2"].clip(lower=0).fillna(0).to_numpy(float)
        bstate = wb["state"].to_numpy()
        bidx = wb.index.to_numpy()
        # pools of block indices per (state, band)
        key_b = pd.Series(np.arange(len(wb))).groupby([bstate, bbin]).indices
        nat_b = pd.Series(np.arange(len(wb))).groupby(bbin).indices
        fstate = pd_dec["state"].to_numpy()
        n_fb = 0
        for (st, b), fi in pd.Series(np.arange(len(pd_dec))).groupby([fstate, fbin]).indices.items():
            pool = key_b.get((st, b))
            if pool is None or len(pool) == 0:
                pool = nat_b.get(b)
                n_fb += len(fi)
            p = barea[pool]
            p = p / p.sum() if p.sum() > 0 else None
            need = len(fi) * NEG_PER_POS * 3
            pick = rng.choice(pool, size=need, p=p)
            rows.append(pd.DataFrame({"fi": np.repeat(pd_dec.index.to_numpy()[fi], NEG_PER_POS * 3),
                                      "blk": bidx[pick]}))
        log("  where decade %d: %d fires, %d WUI blocks, %d fires used the national pool "
            "(%.1f min)" % (dec, len(pd_dec), len(wb), n_fb, (time.time() - t0) / 60))
    cand = pd.concat(rows, ignore_index=True)
    cand = cand.sample(frac=1, random_state=SEED).reset_index(drop=True)
    fdate = day_int(pos.loc[cand.fi, "date"])
    cand["day"] = fdate + rng.integers(-SEASON_DAYS, SEASON_DAYS + 1, len(cand))
    cand["lat"] = blocks.loc[cand.blk, "lat"].to_numpy()
    cand["lon"] = blocks.loc[cand.blk, "lon"].to_numpy()
    burn = burn_keys(pos.latitude.to_numpy(), pos.longitude.to_numpy(), day_int(pos.date), key_round)
    first_ok = day_int(pd.Series([pd.Timestamp("2001-01-01")]))[0]
    ok = (cand["day"].to_numpy() >= first_ok) & ~np.isin(key_round(cand.lat, cand.lon, cand.day), burn)
    cand = cand[ok]
    cand["k"] = cand.groupby("fi").cumcount()
    neg = cand[cand.k < NEG_PER_POS]
    n_ctrl = neg.groupby("fi").size().reindex(pos.index, fill_value=0)
    log("  where: %d no-fire rows, %d fires with fewer than %d controls (kept)"
        % (len(neg), int((n_ctrl < NEG_PER_POS).sum()), NEG_PER_POS))
    # assemble
    bc = blocks.set_index("block_id")[["lat", "lon"]]
    bc = bc[~bc.index.duplicated()]
    bid = pd.to_numeric(pos.block_id, errors="coerce")
    bc.index = pd.to_numeric(pd.Series(bc.index), errors="coerce").to_numpy()
    fb = bc.reindex(bid.to_numpy())
    P = pd.DataFrame({"lat": pos.latitude, "lon": pos.longitude, "date": pos.date,
                      "hist_lat": np.where(fb.lat.notna(), fb.lat.to_numpy(), pos.latitude.to_numpy()),
                      "hist_lon": np.where(fb.lon.notna(), fb.lon.to_numpy(), pos.longitude.to_numpy()),
                      "fire_acres": pos.fire_size, "label": 1, "pair_id": pos.fod_id,
                      "state": pos.state, "cause": pos.nwcg_cause_classification})
    P = pd.concat([P, pd.concat([block_feats(pos.loc[pos.dec == d], d) for d in sorted(pos.dec.unique())])
                   .loc[pos.index]], axis=1)
    nb = blocks.loc[neg.blk.to_numpy()].reset_index(drop=True)
    N = pd.DataFrame({"lat": neg.lat.to_numpy(), "lon": neg.lon.to_numpy(),
                      "hist_lat": neg.lat.to_numpy(), "hist_lon": neg.lon.to_numpy(),
                      "date": pd.to_datetime(neg.day.to_numpy().astype("datetime64[D]")),
                      "fire_acres": 0.0, "label": 0,
                      "pair_id": pos.loc[neg.fi, "fod_id"].to_numpy(),
                      "state": nb.state.to_numpy(), "cause": None})
    ndec = pos.loc[neg.fi, "dec"].to_numpy()
    nf = pd.concat([block_feats(nb.iloc[np.nonzero(ndec == d)[0]], d) for d in sorted(set(ndec))])
    N = pd.concat([N, nf.sort_index()], axis=1)
    S = pd.concat([P.reset_index(drop=True), N], ignore_index=True)
    S = S.sample(frac=1, random_state=SEED).reset_index(drop=True)
    S.insert(0, "sample_id", ID_WHERE + np.arange(len(S), dtype=np.int64))
    case = S[S.label == 1].set_index("pair_id").date
    S["case_year"] = case.reindex(S.pair_id.to_numpy()).dt.year.to_numpy()
    S["split"] = split_of(S.case_year)                      # controls keep their fire's split
    S["hist_ref_date"] = S["date"]
    return S


# ------------------------------------------------------------------ when
def build_when(where, all_fires):
    f = where[where.label == 1].sort_values("sample_id").reset_index(drop=True)
    parts = []
    for off in (-XOVER_DAYS, XOVER_DAYS):
        c = f.copy()
        c["date"] = c.date + pd.Timedelta(days=off)
        c["_off"] = off
        parts.append(c)
    c = pd.concat(parts, ignore_index=True).sort_values(["sample_id", "_off"]).reset_index(drop=True)
    burn = burn_keys(all_fires.latitude.to_numpy(), all_fires.longitude.to_numpy(),
                     day_int(all_fires.date), key_floor)
    keep = ~np.isin(key_floor(c.lat, c.lon, day_int(c.date)), burn) & (c.date >= pd.Timestamp("2001-01-01")).to_numpy()
    c = c[keep].reset_index(drop=True)
    c["label"] = 0
    c["fire_acres"] = 0.0
    c["hist_ref_date"] = c["date"] - pd.to_timedelta(c["_off"], unit="D")   # = the case date
    c["sample_id"] = ID_WHEN + np.arange(len(c), dtype=np.int64)
    out = pd.concat([f, c.drop(columns="_off")], ignore_index=True)
    out = out.sort_values(["date", "sample_id"], kind="stable").reset_index(drop=True)
    log("  when: %d fires, %d controls (%d dropped: another fire within +-3 days, or before 2001)"
        % (len(f), len(c), int((~keep).sum())))
    return out


# ------------------------------------------------------------------ history
def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def rolling_history(samples, fod, chunk=50000):
    """Counts of FOD fires within 1/5/10 km in [ref - 3652 d, ref) and the nearest
    such fire (up to 50 km).  Per month of reference dates: counts on a tree of
    the fires in [month start - 3652, month end] (C-speed), minus the exact
    over-counts at both ends of that window (two one-month trees)."""
    from scipy.spatial import cKDTree
    W = int(round(365.25 * HIST_YEARS))
    fd = day_int(fod.date)
    order = np.argsort(fd, kind="stable")
    fd = fd[order]
    fxyz = _xyz(fod.latitude.to_numpy()[order], fod.longitude.to_numpy()[order])
    ref = day_int(samples.hist_ref_date)
    la = samples["hist_lat"] if "hist_lat" in samples else samples["lat"]
    lo = samples["hist_lon"] if "hist_lon" in samples else samples["lon"]
    sx = _xyz(la.to_numpy(), lo.to_numpy())
    chord = lambda km: 2 * np.sin(km / EARTH_KM / 2)
    rads = [chord(r) for r in HIST_RADII]
    res = np.full((len(samples), 4), np.nan)
    mkey = ref.astype("datetime64[D]").astype("datetime64[M]")
    t0 = time.time()
    months = np.unique(mkey)

    def edge_count(lo, hi, ii, keep_fn):
        """Per sample in ii: fires with day in [lo, hi] inside each radius whose
        day passes keep_fn(day, ref) -- the over-count to subtract."""
        a, b = np.searchsorted(fd, lo), np.searchsorted(fd, hi, side="right")
        out = np.zeros((len(ii), len(rads)))
        if b <= a:
            return out
        t = cKDTree(fxyz[a:b])
        lst = t.query_ball_point(sx[ii], rads[-1])
        for n, (l, s_i) in enumerate(zip(lst, ii)):
            if not l:
                continue
            l = np.asarray(l)
            dd = fd[a:b][l]
            m = keep_fn(dd, ref[s_i])
            if not m.any():
                continue
            dist = np.linalg.norm(fxyz[a:b][l[m]] - sx[s_i], axis=1)
            out[n] = [(dist <= r).sum() for r in rads]
        return out

    for gi, mo in enumerate(months):
        idx = np.nonzero(mkey == mo)[0]
        m_lo = mo.astype("datetime64[D]").astype(np.int64)
        m_hi = (mo + 1).astype("datetime64[D]").astype(np.int64) - 1
        a, b = np.searchsorted(fd, m_lo - W), np.searchsorted(fd, m_hi, side="right")
        if b <= a:
            res[idx] = [0, 0, 0, NEAR_MAX_KM]
            continue
        tree = cKDTree(fxyz[a:b])
        tdays = fd[a:b]
        for s in range(0, len(idx), chunk):
            ii = idx[s:s + chunk]
            cnt = np.column_stack([tree.query_ball_point(sx[ii], r, return_length=True) for r in rads])
            # over-count 1: fires on/after the reference day (same month)
            cnt = cnt - edge_count(m_lo, m_hi, ii, lambda d, r: d >= r)
            # over-count 2: fires older than ref - W (they are in the tree because the month starts earlier)
            cnt = cnt - edge_count(m_lo - W, m_hi - W, ii, lambda d, r: d < r - W)
            res[ii, :3] = cnt
            dd, jj = tree.query(sx[ii], k=64, distance_upper_bound=chord(NEAR_MAX_KM))
            valid = np.isfinite(dd)
            jj2 = np.where(valid, jj, 0)
            r_ = ref[ii][:, None]
            dv = valid & (tdays[jj2] < r_) & (tdays[jj2] >= r_ - W)
            near = 2 * EARTH_KM * np.arcsin(np.clip(np.where(dv, dd, np.inf).min(axis=1) / 2, 0, 1))
            res[ii, 3] = np.where(np.isfinite(near), near, NEAR_MAX_KM)
        if gi % 12 == 0:
            log("  history %s  (%d of %d samples, %.1f min)"
                % (mo, int(np.isfinite(res[:, 0]).sum()), len(samples), (time.time() - t0) / 60))
    h = pd.DataFrame(res, columns=["hist_n1km", "hist_n5km", "hist_n10km", "hist_near_km"])
    h.insert(0, "sample_id", samples.sample_id.to_numpy())
    first = day_int(pd.Series([pd.Timestamp("1992-01-01")]))[0]
    h["hist_window_years"] = np.round((ref - np.maximum(ref - W, first)) / 365.25, 2)
    return h


def load_fod_all(root):
    fod = root / "fod" / "FPA_FOD_20221014.sqlite"
    with sqlite3.connect(fod) as con:
        df = pd.read_sql_query("SELECT FOD_ID, LATITUDE, LONGITUDE, DISCOVERY_DATE, STATE "
                               "FROM Fires", con)
    d = df.DISCOVERY_DATE
    df["date"] = (pd.to_datetime(d - 2440587.5, unit="D") if pd.api.types.is_numeric_dtype(d)
                  else pd.to_datetime(d, format="%m/%d/%Y")).dt.normalize()
    df = df.rename(columns={"LATITUDE": "latitude", "LONGITUDE": "longitude", "STATE": "state"})
    return df.dropna(subset=["latitude", "longitude", "date"])


# ------------------------------------------------------------------ step
def step_samples(root):
    out = root / "samples"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pw, pn, ph = out / "conus_where.parquet", out / "conus_when.parquet", out / "conus_history.parquet"
    fires, blocks = load_inputs(root)
    fod = load_fod_all(root)
    fod_conus = fod[fod.state.isin(CONUS)]
    if not pw.exists():
        fw = fires[fires.is_wui_at_fire == 1].reset_index(drop=True)
        if len(fw) < 1000:
            raise RuntimeError("only %d WUI fires - the WUI export looks wrong" % len(fw))
        log("samples: %d WUI fires 2001-2020 (%d outside every block)"
            % (len(fw), int(fires.block_id.isna().sum())))
        where = build_where(fw, blocks, rng)
        where.to_parquet(pw, index=False)
    where = pd.read_parquet(pw)
    if not pn.exists():
        fd = fod_conus[fod_conus.date.dt.year.between(2000, 2021)]
        when = build_when(where, fd)
        when.to_parquet(pn, index=False)
    when = pd.read_parquet(pn)
    if not ph.exists():
        # history for every where-row; when-controls share their fire's (same place, same ref date)
        h = rolling_history(where, fod_conus)
        h.to_parquet(ph, index=False)
    h = pd.read_parquet(ph)
    p1 = HERE / "inputs" / "phase1_samples.csv"
    if p1.exists() and not (out / "phase1_samples.parquet").exists():
        c = pd.read_csv(p1, parse_dates=["date"])
        c.to_parquet(out / "phase1_samples.parquet", index=False)
        log("samples: Phase 1 California samples kept for the 4 km vs 9 km comparison (%d rows)" % len(c))
    summ = {
        "where_rows": int(len(where)), "where_fires": int(where.label.sum()),
        "when_rows": int(len(when)), "when_controls": int((when.label == 0).sum()),
        "by_split": where.groupby("split").label.agg(["size", "sum"]).to_dict(),
        "fires_by_state": where[where.label == 1].state.value_counts().to_dict(),
        "fires_by_year": where[where.label == 1].date.dt.year.value_counts().sort_index().to_dict(),
        "history_rows": int(len(h)),
        "hist_n10km_median_fire": float(h.merge(where[["sample_id", "label"]]).query("label==1").hist_n10km.median()),
        "hist_n10km_median_nofire": float(h.merge(where[["sample_id", "label"]]).query("label==0").hist_n10km.median()),
    }
    summ = json.loads(json.dumps(summ, default=str))
    (out / "sample_summary.json").write_text(json.dumps(summ, indent=1))
    (LOGS / "sample_summary.json").write_text(json.dumps(summ, indent=1))
    log("samples: " + json.dumps({k: v for k, v in summ.items() if not isinstance(v, dict)}))


STEPS = [("samples", step_samples, ["wui_export"])]
