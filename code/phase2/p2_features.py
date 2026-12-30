"""Phase 2 steps "features" and "fire_danger": gridMET inputs at every sample.

features     for every row of conus_where + conus_when: the 4 km gridMET cell it
             falls in, and the 61 days D-60 .. D (D = sample date) of 13 daily
             variables -> <root>/features/seq.npy  float16 [n, 61, 13] (memmap)
             plus index.parquet (sample_id, row, cell).  Values are physical
             units after scale/offset; missing = NaN.
fire_danger  operational baseline: per gridMET cell, percentiles of ERC and BI
             over 2001-2018 (training years only), then each sample's ERC/BI
             percentile on day D-1 and D -> fire_danger.parquet.  US agencies
             issue fire-danger ratings from exactly these percentiles.
tabular      summary features for the tree models -> tabular.parquet
             (day D-1 values, means over the 3/7/14/30/60 days before D, 7-day
             max/min, rain sums, days since rain, same-day D values kept apart).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from p2_common import ELEV_FILE, GRIDMET_VARS, LOGS, Waiting, log

NDAYS = 61                     # D-60 .. D  (index 60 = day D, 59 = D-1)
CLIM_YEARS = (2001, 2018)


# ------------------------------------------------------------------ gridMET io
class GridYear:
    """One gridMET variable-year read raw into memory, with scale/offset/fill."""

    def __init__(self, path):
        import netCDF4
        with netCDF4.Dataset(path) as ds:
            name = [k for k, v in ds.variables.items() if v.ndim == 3][0]
            v = ds.variables[name]
            v.set_auto_maskandscale(False)
            self.dims = v.dimensions
            self.raw = np.asarray(v[:])
            if str(getattr(v, "_Unsigned", "false")).lower() == "true" and self.raw.dtype.kind == "i":
                self.raw = self.raw.view(self.raw.dtype.str.replace("i", "u"))
            self.scale = float(getattr(v, "scale_factor", 1.0))
            self.offset = float(getattr(v, "add_offset", 0.0))
            fill = getattr(v, "_FillValue", getattr(v, "missing_value", None))
            self.fill = None if fill is None else np.asarray(fill).astype(self.raw.dtype, casting="unsafe")
            tname = self.dims[0]
            t = ds.variables[tname]
            self.days = (netCDF4.num2date(t[:], t.units, only_use_cftime_datetimes=False,
                                          only_use_python_datetimes=True))
            self.days = np.array([np.datetime64(d.strftime("%Y-%m-%d"), "D") for d in self.days])
            self.lat = np.asarray(ds.variables[self.dims[1]][:], float)
            self.lon = np.asarray(ds.variables[self.dims[2]][:], float)
        self.name = name

    def take(self, day_idx, iy, ix):
        """Values at (day_idx, iy, ix) (broadcast) in physical units, NaN where missing."""
        r = self.raw[day_idx, iy, ix]
        out = r.astype(np.float32) * self.scale + self.offset
        if self.fill is not None:
            out[r == self.fill] = np.nan
        return out


def grid_of(root):
    g = GridYear(root / "gridmet" / "erc_2019.nc")
    return g.lat, g.lon


def valid_mask(root):
    """Land cells (gridMET has data) from the first day of tmmx 2019."""
    g = GridYear(root / "gridmet" / "tmmx_2019.nc")
    v = np.isfinite(g.take(0, slice(None), slice(None)))
    return v


def snap_to_land(iy, ix, valid, max_r=3):
    """Move points whose nearest cell is ocean/no-data to the nearest valid cell
    within max_r cells (coastal fires); others unchanged."""
    iy, ix = iy.copy(), ix.copy()
    bad = ~valid[iy, ix]
    H, W = valid.shape
    for r in range(1, max_r + 1):
        if not bad.any():
            break
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if max(abs(dy), abs(dx)) != r or not bad.any():
                    continue
                y2, x2 = np.clip(iy + dy, 0, H - 1), np.clip(ix + dx, 0, W - 1)
                hit = bad & valid[y2, x2]
                iy[hit], ix[hit] = y2[hit], x2[hit]
                bad &= ~hit
    return iy, ix, int(bad.sum())


def cell_index(lat_grid, lon_grid, lat, lon):
    """Nearest gridMET cell (regular grid, either lat order)."""
    def nearest(axis, v):
        asc = axis[1] > axis[0]
        a = axis if asc else axis[::-1]
        i = np.clip(np.searchsorted(a, v), 1, len(a) - 1)
        i = np.where(np.abs(v - a[i - 1]) <= np.abs(a[i] - v), i - 1, i)
        return i if asc else len(a) - 1 - i
    return nearest(lat_grid, np.asarray(lat, float)), nearest(lon_grid, np.asarray(lon, float))


def elevation_at(path, lat, lon):
    """Elevation from metdata_elevationdata.nc by its OWN lat/lon axes."""
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        name = [k for k, v in ds.variables.items() if v.ndim >= 2][0]
        v = ds.variables[name]
        e = np.squeeze(np.asarray(v[:], float))
        dims = [d for d in v.dimensions if ds.dimensions[d].size > 1]
        la = np.asarray(ds.variables[[d for d in dims if "lat" in d.lower()][0]][:], float)
        lo = np.asarray(ds.variables[[d for d in dims if "lon" in d.lower()][0]][:], float)
    if e.shape != (len(la), len(lo)):
        e = e.T
    iy, ix = cell_index(la, lo, lat, lon)
    return e[iy, ix]


def all_samples(root):
    sdir = root / "samples"
    w = sdir / "conus_where.parquet"
    n = sdir / "conus_when.parquet"
    if not (w.exists() and n.exists()):
        raise Waiting("samples not built yet")
    cols = ["sample_id", "lat", "lon", "date", "label", "split", "pair_id"]
    a = pd.read_parquet(w, columns=cols)
    b = pd.read_parquet(n, columns=cols)
    b = b[b.date >= pd.Timestamp("2001-01-01")]
    b = b[~b.sample_id.isin(a.sample_id)]          # when-fire rows are where-fire rows
    parts = [a, b]
    p1 = sdir / "phase1_samples.parquet"          # California Phase 1 samples (4 km vs 9 km test)
    if p1.exists():
        c = pd.read_parquet(p1, columns=cols)
        parts.append(c[~c.sample_id.isin(a.sample_id) & ~c.sample_id.isin(b.sample_id)])
    s = pd.concat(parts, ignore_index=True)
    # random row order: any contiguous block of the sequence file is a random sample
    return s.sample(frac=1, random_state=0).reset_index(drop=True)


def gridmet_ready(root, years, vars_):
    v = root / "gridmet" / "verified.json"
    ok = json.loads(v.read_text()) if v.exists() else {}
    miss = ["%s_%d.nc" % (x, y) for y in years for x in vars_ if "%s_%d.nc" % (x, y) not in ok]
    return miss


# ------------------------------------------------------------------ features
def step_features(root):
    out = root / "features"
    out.mkdir(parents=True, exist_ok=True)
    miss = gridmet_ready(root, range(2000, 2022), GRIDMET_VARS)
    if miss:
        raise Waiting("gridMET still downloading (%d files missing, e.g. %s)" % (len(miss), miss[0]))
    s = all_samples(root)
    lat_g, lon_g = grid_of(root)
    iy, ix = cell_index(lat_g, lon_g, s.lat.to_numpy(), s.lon.to_numpy())
    n_ocean = int((~valid_mask(root)[iy, ix]).sum())
    iy, ix, n_left = snap_to_land(iy, ix, valid_mask(root))
    log("  features: %d samples snapped from no-data (coastal) cells, %d still without data" % (n_ocean - n_left, n_left))
    old = out / "index.parquet"
    if old.exists():
        o = pd.read_parquet(old, columns=["sample_id"])
        if len(o) != len(s) or not (o.sample_id.to_numpy() == s.sample_id.to_numpy()).all():
            log("  features: samples changed since the last run - old features removed")
            for f in ("seq.npy", "seq_done.json", "tabular.parquet", "fire_danger.parquet"):
                (out / f).unlink(missing_ok=True)
            for f in out.glob("seq_*.npy"):
                f.unlink()
    idx = pd.DataFrame({"sample_id": s.sample_id.to_numpy(), "row": np.arange(len(s)),
                        "iy": iy.astype(np.int32), "ix": ix.astype(np.int32)})
    idx["cell"] = idx.iy * len(lon_g) + idx.ix
    idx.to_parquet(out / "index.parquet", index=False)
    n = len(s)
    seq_path = out / "seq.npy"
    done_path = out / "seq_done.json"
    done = json.loads(done_path.read_text()) if done_path.exists() else []
    d_end = s.date.values.astype("datetime64[D]")
    years = d_end.astype("datetime64[Y]").astype(int) + 1970
    off = np.arange(-(NDAYS - 1), 1)
    t0 = time.time()
    if not seq_path.exists():
        for vi, var in enumerate(GRIDMET_VARS):
            vpath = out / ("seq_%s.npy" % var)
            if var in done and vpath.exists():
                continue
            arr = np.full((n, NDAYS), np.nan, np.float16)          # held in RAM (~0.5 GB)
            prev = None
            for y in range(2001, 2022):
                sel = np.nonzero(years == y)[0]
                if len(sel) == 0:
                    prev = None
                    continue
                cur = GridYear(root / "gridmet" / ("%s_%d.nc" % (var, y)))
                if prev is None:
                    prev = GridYear(root / "gridmet" / ("%s_%d.nc" % (var, y - 1)))
                days = np.concatenate([prev.days, cur.days])
                dd = d_end[sel][:, None] + off[None, :]            # [k, 61]
                pos = np.clip(np.searchsorted(days, dd), 0, len(days) - 1)
                hit = days[pos] == dd
                np_ = len(prev.days)
                vals = np.full(dd.shape, np.nan, np.float32)
                for src, m in ((prev, pos < np_), (cur, pos >= np_)):
                    mm = m & hit
                    if mm.any():
                        r, c = np.nonzero(mm)
                        p = pos[r, c] - (0 if src is prev else np_)
                        vals[r, c] = src.take(p, iy[sel][r], ix[sel][r])
                if var in ("tmmx", "tmmn"):
                    vals = vals - 273.15                           # K -> deg C (float16 precision)
                arr[sel] = vals.astype(np.float16)
                prev = cur
            np.save(vpath, arr)
            del arr, prev, cur
            done.append(var)
            done_path.write_text(json.dumps(done))
            log("  features %s done (%d/%d vars, %.1f min)"
                % (var, len(done), len(GRIDMET_VARS), (time.time() - t0) / 60))
        # assemble [n, 61, 13] front to back
        tmp = out / "seq_tmp.npy"
        seq = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                        shape=(n, NDAYS, len(GRIDMET_VARS)))
        vm = [np.load(out / ("seq_%s.npy" % v), mmap_mode="r") for v in GRIDMET_VARS]
        for a0 in range(0, n, 250000):
            seq[a0:a0 + 250000] = np.stack([m[a0:a0 + 250000] for m in vm], axis=2)
        seq.flush()
        del seq, vm
        tmp.replace(seq_path)
        for v in GRIDMET_VARS:
            (out / ("seq_%s.npy" % v)).unlink(missing_ok=True)
        log("  seq.npy assembled: %d x %d x %d" % (n, NDAYS, len(GRIDMET_VARS)))
    _tabular(root, s, idx)


def var_summaries(var, win):
    """Summary features of one variable from its windows win [k, 61] (D-60 .. D).
    Used for the sample points AND the daily grid, so both get identical inputs."""
    f = {}
    past = win[:, :NDAYS - 1]                                    # D-60 .. D-1
    if var == "th":
        ang = np.radians(win[:, NDAYS - 2])
        f["th_sin_d1"], f["th_cos_d1"] = np.sin(ang), np.cos(ang)
        return f
    f[var + "_d1"] = win[:, NDAYS - 2]
    f[var + "_d0"] = win[:, NDAYS - 1]                           # same day (forecast-type input)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for w in (3, 7, 14, 30, 60):
                f["%s_m%d" % (var, w)] = np.nanmean(past[:, -w:], axis=1)
            f[var + "_max7"] = np.nanmax(past[:, -7:], axis=1)
            f[var + "_min7"] = np.nanmin(past[:, -7:], axis=1)
    if var == "pr":
        for w in (7, 30, 60):
            f["pr_sum%d" % w] = np.nansum(past[:, -w:], axis=1)
        wet = past >= 2.5                                          # wet day: >= 2.5 mm
        first = np.argmax(wet[:, ::-1], axis=1)                    # 0 = D-1 was wet
        f["days_since_rain"] = np.where(wet.any(axis=1), first + 1, NDAYS).astype(np.float32)
        f["rain_days30"] = wet[:, -30:].sum(axis=1).astype(np.float32)
    return {k: np.asarray(v, np.float32) for k, v in f.items()}


def _tabular(root, s, idx):
    """Summary features from seq.npy (chunked)."""
    out = root / "features"
    seq = np.load(out / "seq.npy", mmap_mode="r")
    parts = []
    for a in range(0, len(s), 200000):
        x = np.asarray(seq[a:a + 200000], np.float32)          # [k, 61, 13]
        f = {}
        for i, v in enumerate(GRIDMET_VARS):
            f.update(var_summaries(v, x[:, :, i]))
        parts.append(pd.DataFrame(f))
    tab = pd.concat(parts, ignore_index=True)
    tab.insert(0, "sample_id", s.sample_id.to_numpy())
    # elevation
    ep = root / "gridmet" / ELEV_FILE
    if ep.exists():
        try:
            import netCDF4
            tab["elev_m"] = elevation_at(ep, s.lat.to_numpy(), s.lon.to_numpy())
        except Exception as ex:
            log("  elevation not used: %r" % ex)
    tab.to_parquet(out / "tabular.parquet", index=False)
    log("  tabular: %d rows x %d features" % tab.shape)


# ------------------------------------------------------------------ fire danger
def step_fire_danger(root, chunk_cells=20000):
    out = root / "features"
    idx_p = out / "index.parquet"
    if not (out / "tabular.parquet").exists():
        raise Waiting("features not done")
    idx = pd.read_parquet(idx_p)
    s = all_samples(root)
    seq = np.load(out / "seq.npy", mmap_mode="r")
    cells = np.unique(idx.cell.to_numpy())
    lat_g, lon_g = grid_of(root)
    nlon = len(lon_g)
    res = {}
    qs = np.linspace(0, 100, 101)
    t0 = time.time()
    for var in ("erc", "bi"):
        qtab = np.full((len(cells), 101), np.nan, np.float32)
        for c0 in range(0, len(cells), chunk_cells):
            cc = cells[c0:c0 + chunk_cells]
            cy, cx = cc // nlon, cc % nlon
            cols = []
            for y in range(CLIM_YEARS[0], CLIM_YEARS[1] + 1):
                g = GridYear(root / "gridmet" / ("%s_%d.nc" % (var, y)))
                cols.append(g.take(np.arange(len(g.days))[:, None], cy[None, :], cx[None, :]))
                del g
            arr = np.concatenate(cols, axis=0)                      # [days, cells]
            qtab[c0:c0 + len(cc)] = np.nanpercentile(arr, qs, axis=0).T
            log("  fire danger %s cells %d/%d (%.1f min)"
                % (var, min(c0 + chunk_cells, len(cells)), len(cells), (time.time() - t0) / 60))
        np.save(out / ("%s_quantiles.npy" % var), qtab)
        # percentile of each sample's D-1 and D value within its cell's climatology
        vi = GRIDMET_VARS.index(var)
        ci = np.searchsorted(cells, idx.cell.to_numpy())
        for lag, name in ((2, "d1"), (1, "d0")):
            v = np.asarray(seq[:, NDAYS - lag, vi], np.float32)
            q = qtab[ci]
            res["%s_pct_%s" % (var, name)] = _rowwise_interp(v, q, qs)
    fd = pd.DataFrame(res)
    fd.insert(0, "sample_id", idx.sample_id.to_numpy())
    fd.to_parquet(out / "fire_danger.parquet", index=False)
    log("  fire danger percentiles written for %d samples" % len(fd))


def _rowwise_interp(v, q, qs):
    """Percentile of v[i] within the sorted quantile row q[i] (vectorised)."""
    k = (q <= v[:, None]).sum(axis=1)                 # number of quantiles <= v
    k = np.clip(k, 1, q.shape[1] - 1)
    lo, hi = q[np.arange(len(v)), k - 1], q[np.arange(len(v)), k]
    frac = np.where(hi > lo, (v - lo) / np.where(hi > lo, hi - lo, 1), 0.5)
    out = qs[k - 1] + np.clip(frac, 0, 1) * (qs[k] - qs[k - 1])
    out[~np.isfinite(v)] = np.nan
    return out.astype(np.float32)


STEPS = [("features", step_features, ["samples", "gridmet"]),
         ("fire_danger", step_fire_danger, ["features"])]
