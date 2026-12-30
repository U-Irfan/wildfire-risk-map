"""Phase 2 daily risk grid: every 4 km gridMET cell with WUI housing, every day.

grid_cells   WUI cells (>= 0.5 km2 of Intermix/Interface blocks in the 2000 or
             2010 map) with area-weighted block attributes per map decade, the
             fire history at 1 January of each year 2001-2020 (fires of the 10
             years before; nothing from the year itself), and the WUI-fire
             cell-days (positives).
grid_train   unconditional training table: every WUI-fire cell-day 2001-2019 plus
             NEG random cell-days per positive (same year, any day, any WUI
             cell); gridMET summaries from the SAME code as the point samples;
             ERC/BI percentiles per cell (2001-2018 climatology).
grid_model   LightGBM (inner fit 2001-2017, early stop on 2018, refit 2001-2018);
             baselines: climatology (cell fire rate x regional season curve, from
             2001-2018) and ERC percentile.  Probabilities corrected to the true
             base rate (prior correction for the negative subsampling).
grid_2019    the full 2019 daily grid (all WUI cells x 365 days, about 40 M
             cell-days): predictions, evaluation against every 2019 WUI fire
             (AUPRC, AUROC, share of fires in the top 1/5/10/20 % of cell-days),
             and weekly maps for the app.  2020 stays locked.
"""
import json
import time

import numpy as np
import pandas as pd

from p2_common import ELEV_FILE, GRIDMET_VARS, LOGS, Waiting, log
from p2_features import NDAYS, GridYear, cell_index, grid_of, var_summaries, _rowwise_interp
from p2_samples import CONUS, day_int, rolling_history, load_fod_all

NEG = 5
WUI_MIN_KM2 = 0.5
SEED = 0
DECADES = {2000: 2001, 2010: 2011, 2020: 2019}                 # map -> vegetation year


def dec_of(year):
    y = np.asarray(year)
    return np.where(y <= 2009, 2000, np.where(y <= 2019, 2010, 2020))


# ------------------------------------------------------------------ cells
def step_grid_cells(root):
    out = root / "grid"
    out.mkdir(parents=True, exist_ok=True)
    bpath = root / "blocks" / "blocks_west.csv.gz"
    if not bpath.exists():
        raise Waiting("WUI export not done")
    if not (root / "gridmet" / "erc_2019.nc").exists():
        raise Waiting("gridMET not downloaded")
    lat_g, lon_g = grid_of(root)
    nlon = len(lon_g)
    cols = ["state", "lat", "lon", "area_km2"]
    for d, v in DECADES.items():
        cols += ["huden_%d" % d, "wui_flag_%d" % d, "veg_%d" % v]
    hdr = pd.read_csv(bpath, nrows=0).columns
    cols = [c for c in cols if c in hdr]
    agg = []
    t0 = time.time()
    for ch in pd.read_csv(bpath, usecols=cols, chunksize=2_000_000):
        ch = ch[ch.state.isin(CONUS)]
        iy, ix = cell_index(lat_g, lon_g, ch.lat.to_numpy(), ch.lon.to_numpy())
        g = pd.DataFrame({"cell": iy.astype(np.int64) * nlon + ix, "area": ch.area_km2.fillna(0)})
        g["state"] = ch.state.to_numpy()
        for d, v in DECADES.items():
            if "huden_%d" % d not in ch:
                continue
            a = ch.area_km2.fillna(0).to_numpy()
            wui = ch["wui_flag_%d" % d].fillna(0).to_numpy() > 0
            g["hu_%d" % d] = ch["huden_%d" % d].fillna(0).to_numpy() * a
            g["wui_km2_%d" % d] = np.where(wui, a, 0)
            g["intermix_km2_%d" % d] = np.where(ch["wui_flag_%d" % d].fillna(0).to_numpy() == 1, a, 0)
            if "veg_%d" % v in ch:
                g["vega_%d" % d] = ch["veg_%d" % v].fillna(0).to_numpy() * a
        agg.append(g)
        log("  grid cells: %d blocks read (%.1f min)" % (sum(len(x) for x in agg), (time.time() - t0) / 60))
    g = pd.concat(agg, ignore_index=True)
    st = g.groupby("cell").state.agg(lambda x: x.value_counts().index[0])
    num = g.drop(columns="state").groupby("cell").sum()
    num["state"] = st
    keep = (num.get("wui_km2_2000", 0) >= WUI_MIN_KM2) | (num.get("wui_km2_2010", 0) >= WUI_MIN_KM2)
    c = num[keep].reset_index()
    c["iy"], c["ix"] = c.cell // nlon, c.cell % nlon
    from p2_features import valid_mask
    land = valid_mask(root)[c.iy, c.ix]
    if (~land).any():
        log("  grid cells: %d WUI cells without gridMET data (coast/water) dropped" % int((~land).sum()))
    c = c[land].reset_index(drop=True)
    c["lat"], c["lon"] = lat_g[c.iy], lon_g[c.ix]
    for d in DECADES:
        if "hu_%d" % d in c:
            c["huden_%d" % d] = c["hu_%d" % d] / c.area.clip(lower=1e-6)
            c["veg_pct_%d" % d] = c.get("vega_%d" % d, np.nan) / c.area.clip(lower=1e-6)
            c["intermix_share_%d" % d] = c["intermix_km2_%d" % d] / c["wui_km2_%d" % d].clip(lower=1e-6)
    ep = root / "gridmet" / ELEV_FILE
    if ep.exists():
        from p2_features import elevation_at
        c["elev_m"] = elevation_at(ep, c.lat.to_numpy(), c.lon.to_numpy())
    if len(c) < 1000:
        raise RuntimeError("only %d WUI cells - the blocks table looks wrong" % len(c))
    c.to_parquet(out / "cells.parquet", index=False)
    log("  grid cells: %d WUI cells of 4 km (%.1f min)" % (len(c), (time.time() - t0) / 60))
    # fire history per cell at 1 January of each year
    fod = load_fod_all(root)
    fod = fod[fod.state.isin(CONUS)]
    rows = []
    for y in range(2001, 2021):
        rows.append(pd.DataFrame({"sample_id": c.cell.to_numpy() * 100 + (y - 2000),
                                  "lat": c.lat.to_numpy(), "lon": c.lon.to_numpy(),
                                  "hist_ref_date": pd.Timestamp("%d-01-01" % y)}))
    hs = pd.concat(rows, ignore_index=True)
    h = rolling_history(hs, fod)
    h["cell"], h["year"] = h.sample_id // 100, h.sample_id % 100 + 2000
    h.drop(columns="sample_id").to_parquet(out / "cell_history.parquet", index=False)
    # positives: WUI-fire cell-days
    f = pd.read_csv(root / "blocks" / "fires_in_wui_west.csv",
                    usecols=["fod_id", "latitude", "longitude", "discovery_date", "state",
                             "is_wui_at_fire", "fire_size"])
    f = f[(f.is_wui_at_fire == 1) & f.state.isin(CONUS)]
    f["date"] = pd.to_datetime(f.discovery_date).dt.normalize()
    f = f[f.date.dt.year.between(2001, 2020)]
    iy, ix = cell_index(lat_g, lon_g, f.latitude.to_numpy(), f.longitude.to_numpy())
    f["cell"] = iy.astype(np.int64) * nlon + ix
    inset = f.cell.isin(c.cell)
    f = f[inset]
    pos = f.groupby(["cell", "date"]).agg(n_fires=("fod_id", "size"), acres=("fire_size", "sum")).reset_index()
    pos.to_parquet(out / "positives.parquet", index=False)
    f[["fod_id", "latitude", "longitude", "date", "fire_size", "cell"]].to_parquet(out / "wui_fires.parquet",
                                                                               index=False)
    log("  grid positives: %d WUI fires in WUI cells (%.1f%% of WUI fires), %d fire cell-days"
        % (len(f), 100 * inset.mean(), len(pos)))


# ------------------------------------------------------------------ shared feature builders
def cell_static(cells, year):
    d = dec_of(year)
    out = pd.DataFrame(index=cells.index)
    for dd in np.unique(d):
        m = d == dd
        sub = cells[m]
        prev = dd - 10
        out.loc[m, "log_huden"] = np.log1p(sub["huden_%d" % dd].fillna(0))
        out.loc[m, "huden_growth"] = (np.log1p(sub["huden_%d" % dd].fillna(0)) -
                                      np.log1p(sub["huden_%d" % prev].fillna(0)) if "huden_%d" % prev in sub
                                      else np.nan)
        out.loc[m, "veg_pct"] = sub["veg_pct_%d" % dd]
        out.loc[m, "wui_km2"] = sub["wui_km2_%d" % dd]
        out.loc[m, "intermix_share"] = sub["intermix_share_%d" % dd]
    if "elev_m" in cells:
        out["elev_m"] = cells["elev_m"].astype(float)
    out["lat"], out["lon"] = cells.lat, cells.lon
    return out


def _quantiles_for_cells(root, cells_arr, var, years=(2001, 2018), chunk=20000):
    lat_g, lon_g = grid_of(root)
    nlon = len(lon_g)
    q = np.full((len(cells_arr), 101), np.nan, np.float32)
    for c0 in range(0, len(cells_arr), chunk):
        cc = cells_arr[c0:c0 + chunk]
        cy, cx = cc // nlon, cc % nlon
        cols = []
        for y in range(years[0], years[1] + 1):
            g = GridYear(root / "gridmet" / ("%s_%d.nc" % (var, y)))
            cols.append(g.take(np.arange(len(g.days))[:, None], cy[None, :], cx[None, :]))
            del g
        q[c0:c0 + len(cc)] = np.nanpercentile(np.concatenate(cols, 0), np.arange(101), axis=0).T
    return q


# ------------------------------------------------------------------ training table
def step_grid_train(root):
    out = root / "grid"
    if not (out / "positives.parquet").exists():
        raise Waiting("grid cells not built")
    cells = pd.read_parquet(out / "cells.parquet")
    pos = pd.read_parquet(out / "positives.parquet")
    pos = pos[pos.date.dt.year <= 2019]
    rng = np.random.default_rng(SEED)
    rows = [pos.assign(label=1)[["cell", "date", "label", "n_fires"]]]
    pkey = set(zip(pos.cell.to_numpy(), day_int(pos.date)))
    for y, py in pos.groupby(pos.date.dt.year):
        n = NEG * len(py)
        ndays = 366 if y % 4 == 0 else 365
        cc = rng.choice(cells.cell.to_numpy(), n)
        dd = np.datetime64("%d-01-01" % y) + rng.integers(0, ndays, n).astype("timedelta64[D]")
        ok = np.array([(a, b) not in pkey for a, b in zip(cc, dd.astype(np.int64))])
        rows.append(pd.DataFrame({"cell": cc[ok], "date": pd.to_datetime(dd[ok]), "label": 0, "n_fires": 0}))
    T = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    T["year"] = T.date.dt.year
    log("  grid train: %d rows (%d fire cell-days, %d random cell-days)"
        % (len(T), int(T.label.sum()), int((T.label == 0).sum())))
    # population totals for the prior correction
    n_cell_days = {int(y): int(len(cells) * (366 if y % 4 == 0 else 365)) for y in range(2001, 2020)}
    pos_by_year = pos.groupby(pos.date.dt.year).size().to_dict()
    # gridMET summaries (identical code to the point samples)
    lat_g, lon_g = grid_of(root)
    nlon = len(lon_g)
    iy, ix = (T.cell // nlon).to_numpy(), (T.cell % nlon).to_numpy()
    d_end = T.date.values.astype("datetime64[D]")
    years = T.year.to_numpy()
    off = np.arange(-(NDAYS - 1), 1)
    feats = {}
    t0 = time.time()
    for var in GRIDMET_VARS:
        win = np.full((len(T), NDAYS), np.nan, np.float32)
        prev = None
        for y in range(2001, 2020):
            sel = np.nonzero(years == y)[0]
            if not len(sel):
                prev = None
                continue
            cur = GridYear(root / "gridmet" / ("%s_%d.nc" % (var, y)))
            prev = prev or GridYear(root / "gridmet" / ("%s_%d.nc" % (var, y - 1)))
            days = np.concatenate([prev.days, cur.days])
            dd = d_end[sel][:, None] + off[None, :]
            p = np.clip(np.searchsorted(days, dd), 0, len(days) - 1)
            hit = days[p] == dd
            npv = len(prev.days)
            for src, m in ((prev, p < npv), (cur, p >= npv)):
                mm = m & hit
                if mm.any():
                    r, c = np.nonzero(mm)
                    win[sel[r], c] = src.take(p[r, c] - (0 if src is prev else npv), iy[sel][r], ix[sel][r])
            prev = cur
        if var in ("tmmx", "tmmn"):
            win -= 273.15
        feats.update(var_summaries(var, win))
        del win
        log("    grid train %s (%.1f min)" % (var, (time.time() - t0) / 60))
    F = pd.DataFrame(feats)
    # fire danger percentiles (per-cell climatology 2001-2018)
    ci = pd.Series(np.arange(len(cells)), index=cells.cell).loc[T.cell].to_numpy()
    for var in ("erc", "bi"):
        qp = out / ("cells_%s_quantiles.npy" % var)
        if not qp.exists():
            np.save(qp, _quantiles_for_cells(root, cells.cell.to_numpy(), var))
        q = np.load(qp)
        F["%s_pct_d1" % var] = _rowwise_interp(F["%s_d1" % var].to_numpy(), q[ci], np.arange(101.0))
        log("    grid train %s percentiles (%.1f min)" % (var, (time.time() - t0) / 60))
    cidx = cells.set_index("cell").loc[T.cell]
    S = cell_static(cidx.reset_index(drop=True), years)
    h = pd.read_parquet(out / "cell_history.parquet")
    H = T[["cell", "year"]].merge(h, on=["cell", "year"], how="left").drop(columns=["cell", "year"])
    doy = T.date.dt.dayofyear.to_numpy()
    T = pd.concat([T, F, S.reset_index(drop=True), H.reset_index(drop=True)], axis=1)
    T["doy_sin"], T["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    T["state"] = cidx.state.to_numpy()
    T.to_parquet(out / "train.parquet", index=False)
    (out / "train_meta.json").write_text(json.dumps({"n_cell_days": n_cell_days,
                                                     "pos_by_year": {int(k): int(v) for k, v in pos_by_year.items()},
                                                     "neg_per_pos": NEG, "n_cells": int(len(cells))}))
    log("  grid train table: %d x %d (%.1f min)" % (T.shape[0], T.shape[1], (time.time() - t0) / 60))


def grid_feature_cols(cols):
    from p2_models import feature_sets
    fs = feature_sets(cols)
    st = [c for c in ("log_huden", "huden_growth", "veg_pct", "wui_km2", "intermix_share", "elev_m",
                      "lat", "lon", "doy_sin", "doy_cos") if c in cols]
    return fs["weather"] + st + fs["history"], fs


# ------------------------------------------------------------------ model
def season_curve(T, cells):
    """Climatology baseline pieces from 2001-2018: fire cell-days per cell (smoothed)
    and a regional day-of-year curve (+-15 days)."""
    from p2_models import REGION
    tr = T[(T.year <= 2018) & (T.label == 1)]
    rate = tr.groupby("cell").size().reindex(cells.cell, fill_value=0).to_numpy() + 0.5
    reg = cells.state.map(REGION).fillna("Other").to_numpy()
    doy = tr.date.dt.dayofyear.clip(upper=365).to_numpy() - 1
    treg = pd.Series(reg, index=cells.cell).loc[tr.cell].to_numpy()
    curves = {}
    for r in np.unique(reg):
        h = np.bincount(doy[treg == r], minlength=365).astype(float) + 0.5
        k = np.ones(31) / 31
        h = np.convolve(np.concatenate([h[-15:], h, h[:15]]), k, "valid")
        curves[r] = h / h.mean()
    return pd.Series(rate, index=cells.cell), pd.Series(reg, index=cells.cell), curves


def clim_score(clim, cell_ids, doys):
    """rate[cell] * curve[region(cell)][doy] (vectorised; broadcast cell_ids x doys)."""
    names = sorted(clim["curves"])
    C = np.stack([clim["curves"][n] for n in names])            # [R, 365]
    code = pd.Series(np.arange(len(names)), index=names)
    cid = np.asarray(cell_ids)
    flat = cid.ravel()
    rc = code.loc[clim["reg"].loc[flat].to_numpy()].to_numpy().reshape(cid.shape)
    rate = clim["rate"].loc[flat].to_numpy().reshape(cid.shape)
    d = np.clip(np.asarray(doys), 1, 365) - 1
    return rate * C[rc, d]


def step_grid_model(root):
    import lightgbm as lgb
    from p2_models import ap_auc, fit_lgbm
    out = root / "grid"
    if not (out / "train.parquet").exists():
        raise Waiting("grid training table not built")
    T = pd.read_parquet(out / "train.parquet")
    cells = pd.read_parquet(out / "cells.parquet")
    cols, fs = grid_feature_cols(T.columns)
    tr_in, va_in, tr, ev = (T[T.year <= 2017], T[T.year == 2018], T[T.year <= 2018], T[T.year == 2019])
    m, best, params = fit_lgbm(tr_in[cols], tr_in.label.to_numpy(), va_in[cols], va_in.label.to_numpy(),
                               refit_X=tr[cols], refit_y=tr.label.to_numpy())
    m.save_model(str(out / "grid_lgbm.txt"))
    rate, reg, curves = season_curve(T, cells)
    climd = {"rate": rate, "reg": reg, "curves": curves}
    y = ev.label.to_numpy()
    sc = {"lightgbm": m.predict(ev[cols]),
          "baseline_climatology": clim_score(climd, ev.cell.to_numpy(), ev.date.dt.dayofyear.to_numpy()),
          "baseline_erc_pct_d1": ev.erc_pct_d1.fillna(50).to_numpy()}
    gain = pd.Series(m.feature_importance("gain"), index=cols).sort_values(ascending=False)
    res = {"case_control_2019": {k: dict(zip(("auprc", "auroc"), np.round(ap_auc(y, v), 4))) for k, v in sc.items()},
           "chance": round(float(y.mean()), 4), "best_iter": int(best), "features": cols,
           "importance": (gain / gain.sum()).round(5).head(30).to_dict()}
    (out / "grid_model.json").write_text(json.dumps(res, indent=1))
    pd.to_pickle(climd, out / "climatology.pkl")
    log("  grid model (case-control 2019): %s" % res["case_control_2019"])


# ------------------------------------------------------------------ full 2019 grid
def step_grid_2019(root, chunk_days=8):
    import lightgbm as lgb
    out = root / "grid"
    if not (out / "grid_lgbm.txt").exists():
        raise Waiting("grid model not trained")
    cells = pd.read_parquet(out / "cells.parquet")
    meta = json.loads((out / "train_meta.json").read_text())
    model = lgb.Booster(model_file=str(out / "grid_lgbm.txt"))
    cols = model.feature_name()
    clim = pd.read_pickle(out / "climatology.pkl")
    nC = len(cells)
    iy, ix = cells.iy.to_numpy(), cells.ix.to_numpy()
    # cell time series 2018-11-01 .. 2019-12-31 for each variable (float16, ~1 GB total)
    t0 = time.time()
    series = {}
    for var in GRIDMET_VARS:
        a = GridYear(root / "gridmet" / ("%s_2018.nc" % var))
        b = GridYear(root / "gridmet" / ("%s_2019.nc" % var))
        k0 = len(a.days) - 61
        sa = a.take(np.arange(k0, len(a.days))[:, None], iy[None, :], ix[None, :])
        sb = b.take(np.arange(len(b.days))[:, None], iy[None, :], ix[None, :])
        s = np.concatenate([sa, sb], 0)
        if var in ("tmmx", "tmmn"):
            s -= 273.15
        series[var] = s.astype(np.float16)
        days = np.concatenate([a.days[k0:], b.days])
        del a, b
    log("  grid 2019: series loaded for %d cells (%.1f min)" % (nC, (time.time() - t0) / 60))
    d19 = np.nonzero(days >= np.datetime64("2019-01-01"))[0]
    # ERC / BI percentiles per cell (same 2001-2018 climatology)
    qd = {}
    for var in ("erc", "bi"):
        qp = out / ("cells_%s_quantiles.npy" % var)
        if not qp.exists():
            np.save(qp, _quantiles_for_cells(root, cells.cell.to_numpy(), var))
        qd[var] = np.load(qp)
    h = pd.read_parquet(out / "cell_history.parquet")
    h19 = h[h.year == 2019].set_index("cell").loc[cells.cell].reset_index(drop=True)
    S = cell_static(cells, np.full(nC, 2019))
    pi = (sum(meta["pos_by_year"].get(str(y), 0) for y in range(2001, 2019)) /
          sum(meta["n_cell_days"][str(y)] for y in range(2001, 2019)))
    corr = (pi / (1 - pi)) / (1.0 / meta["neg_per_pos"])
    risk = np.zeros((len(d19), nC), np.float32)
    ercp = np.zeros((len(d19), nC), np.float16)
    climv = np.zeros((len(d19), nC), np.float32)
    for c0 in range(0, len(d19), chunk_days):
        dsel = d19[c0:c0 + chunk_days]
        feats = {}
        for var in GRIDMET_VARS:
            s = series[var]
            win = np.stack([s[d - 60:d + 1] for d in dsel], 0).astype(np.float32)     # [k, 61, nC]
            win = win.transpose(0, 2, 1).reshape(-1, NDAYS)                             # [k*nC, 61]
            feats.update(var_summaries(var, win))
        F = pd.DataFrame(feats)
        k = len(dsel)
        for c in S.columns:
            F[c] = np.tile(S[c].to_numpy(), k)
        for c in h19.columns:
            if c.startswith("hist_"):
                F[c] = np.tile(h19[c].to_numpy(), k)
        doy = np.repeat(pd.DatetimeIndex(days[dsel]).dayofyear.to_numpy(), nC)
        F["doy_sin"], F["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        p = model.predict(F[cols].to_numpy(np.float32))
        odds = p / (1 - p) * corr
        risk[c0:c0 + k] = (odds / (1 + odds)).reshape(k, nC)
        ercp[c0:c0 + k] = _rowwise_interp(F["erc_d1"].to_numpy(), np.tile(qd["erc"], (k, 1)),
                                          np.arange(101.0)).reshape(k, nC)
        dd = pd.DatetimeIndex(days[dsel]).dayofyear.to_numpy()
        climv[c0:c0 + k] = clim_score(clim, cells.cell.to_numpy()[None, :], dd[:, None])
        if (c0 // chunk_days) % 5 == 0:
            log("  grid 2019: %d/%d days (%.1f min)" % (c0 + k, len(d19), (time.time() - t0) / 60))
    np.save(out / "risk_2019.npy", risk)
    np.save(out / "ercpct_2019.npy", ercp)
    np.save(out / "clim_2019.npy", climv)
    evaluate_grid(root, cells, days[d19], risk, ercp, climv)


def evaluate_grid(root, cells, days, risk, ercp, climv):
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = root / "grid"
    pos = pd.read_parquet(out / "positives.parquet")
    pos = pos[pos.date.dt.year == 2019]
    ci = pd.Series(np.arange(len(cells)), index=cells.cell)
    di = pd.Series(np.arange(len(days)), index=pd.DatetimeIndex(days))
    y = np.zeros(risk.shape, np.int8)
    y[di.loc[pos.date].to_numpy(), ci.loc[pos.cell].to_numpy()] = 1
    nf = np.zeros(risk.shape, np.int16)
    nf[di.loc[pos.date].to_numpy(), ci.loc[pos.cell].to_numpy()] = pos.n_fires.to_numpy()
    yv, fv = y.ravel(), nf.ravel().astype(float)
    res = {"cell_days": int(yv.size), "fire_cell_days": int(yv.sum()), "fires": int(fv.sum()),
           "base_rate": float(yv.mean()), "models": {}}
    rng = np.random.default_rng(0)
    sub = np.concatenate([np.nonzero(yv)[0], rng.choice(yv.size, min(yv.size, 5_000_000), replace=False)])
    sub = np.unique(sub)
    w = np.where(yv[sub] == 1, 1.0, (yv.size - yv.sum()) / max((yv[sub] == 0).sum(), 1))
    for name, sc in (("lightgbm", risk), ("baseline_erc_pct_d1", ercp.astype(np.float32)),
                     ("baseline_climatology", climv), ("random", rng.random(risk.shape, np.float32))):
        s = sc.ravel()
        order = np.lexsort((rng.random(len(sub)), -s[sub]))       # ties broken at random
        cw = np.cumsum(w[order])
        cf = np.cumsum((fv[sub] * (yv[sub] == 1))[order])
        cap = {}
        for q in (0.01, 0.05, 0.10, 0.20):
            k = np.searchsorted(cw, q * yv.size)
            cap["top%d%%" % int(q * 100)] = round(float(cf[min(k, len(cf) - 1)] / fv.sum()), 4)
        res["models"][name] = {"auprc": round(float(average_precision_score(yv[sub], s[sub], sample_weight=w)), 5),
                               "auroc": round(float(roc_auc_score(yv[sub], s[sub], sample_weight=w)), 4),
                               "fires_captured": cap}
    # monthly share of fires in the top 10 % of each day's cells (lightgbm vs erc)
    (out / "grid_2019_eval.json").write_text(json.dumps(res, indent=1))
    (LOGS / "grid_2019_eval.json").write_text(json.dumps(res, indent=1))
    log("  grid 2019 evaluation: " + json.dumps(res["models"]))
    export_app(root, cells, days, risk, ercp)


def export_app(root, cells, days, risk, ercp):
    """Weekly maps for the app: mean daily risk per cell (log scale, uint8) and mean
    ERC percentile, plus the 2019 WUI fires."""
    out = LOGS / "out"
    out.mkdir(exist_ok=True)
    wk = (np.arange(len(days)) // 7).clip(max=51)
    nW = int(wk.max()) + 1
    mean_r = np.stack([risk[wk == w].mean(0) for w in range(nW)])
    mean_e = np.stack([ercp[wk == w].astype(np.float32).mean(0) for w in range(nW)])
    lo, hi = np.log10(1e-6), np.log10(1e-1)
    q = np.clip((np.log10(np.clip(mean_r, 1e-6, 1e-1)) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    np.save(out / "app_risk_weekly_u8.npy", q)
    np.save(out / "app_erc_weekly_u8.npy", np.clip(mean_e * 2.55, 0, 255).astype(np.uint8))
    cells[["cell", "iy", "ix", "lat", "lon", "state", "wui_km2_2010", "huden_2010"]].to_parquet(
        out / "app_cells.parquet", index=False)
    f = pd.read_parquet(root / "grid" / "wui_fires.parquet")
    f[f.date.dt.year == 2019].to_parquet(out / "app_fires_2019.parquet", index=False)
    (out / "app_meta.json").write_text(json.dumps({"week_start": str(days[0]), "weeks": nW,
                                                    "risk_log10_range": [lo, hi]}))
    log("  app export: %d weeks x %d cells" % (nW, len(cells)))


STEPS = [("grid_cells", step_grid_cells, ["wui_export", "gridmet"]),
         ("grid_train", step_grid_train, ["grid_cells"]),
         ("grid_model", step_grid_model, ["grid_train"]),
         ("grid_2019", step_grid_2019, ["grid_model"])]
