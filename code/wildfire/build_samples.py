"""Build new sample files (CA 2001-2011, season-long 2019 map cells, western
states) with the SAME rules as the original pipeline's prepare_dataset.py, plus
rolling-window fire-history and block inputs for them.

Rules reused from prepare_dataset.py (make_samples, weight="matched"):
  * fires = FPA FOD (6th ed.) records, any size (MIN_FIRE_ACRES = 0), one row per
    FOD_ID, whose point lies in an Intermix or Interface block of the SILVIS WUI map
  * 2 no-fire samples per fire (NEG_PER_POS), drawn in the SAME YEAR within
    +-30 days of the fire (NEG_SEASON_DAYS); a draw whose day falls in another
    year is thrown away and a new place AND day are drawn
  * no-fire PLACE: from WUI blocks in the fire's housing-density band. Bands =
    10 bins cut at the 10..90 % quantiles of the housing density of the blocks the
    fires fall in; within a band a point is drawn uniformly over the band's block
    area (rejection sampling in lon/lat, as the original)
  * a no-fire draw is rejected if any WUI fire (the input fires) lies in the same
    0.1 degree box, keyed by round(lat, 1), round(lon, 1), within +-3 days
  * rows shuffled with random_state=0, rng = default_rng(0)
  * split by year: <= 2018 train, 2019 val, 2020 test
Same-place controls (samples_xover.csv; no code for them survives, so the rule was
recovered from the file and reproduces all 35,461 of its controls exactly): the
fire's own point 7 days before and 7 days after; dropped if any California FOD
fire (all fires, any year, not only WUI) lies in the same 0.1 degree box keyed by
floor(lat / 0.1), floor(lon / 0.1) within +-3 days of the control's date. A control keeps its fire's split (also across a
New Year) and its fire's pair_id.

WUI map decade (explicit): a fire in year Y uses the latest SILVIS map at or
before Y: 2001-2009 -> 2000 map (WUICLASS2000, HUDEN2000, VEG2001PC,
WUIFLAG2000), 2010-2019 -> 2010 map (WUICLASS2010, HUDEN2010, VEG2011PC,
WUIFLAG2010). The fire must be in an Intermix/Interface block of THAT map, its
no-fire places come from that map's WUI blocks, and the density bands are cut
separately for each decade (housing densities of different censuses are not
pooled). (The existing 2012-2020 samples used the 2010 map for every year.)

Sample-id ranges (existing files use 0-74,567, 1,000,000+ map, 3,000,000+ xover,
5,000,000+ mapmonth):
  10,000,000+  new_samples_ca0111.csv        (fires and their no-fire samples)
  20,000,000+  new_samples_ca0111xover.csv   (controls; its fire rows keep their 10M ids)
  30,000,000+  new_samples_season2019.csv    (map cell-days; the weekly file is a subset
                                              with the SAME ids)
  40,000,000+  new_samples_west.csv          (10 western states, from export_blocks.py)
  50,000,000+  new_samples_westxover.csv

Rolling fire history (history_rolling.csv): for a sample dated D, all California
FOD fires (any size or cause, WUI or not, as history.py) discovered in
[D - 10 years, D) -- the sample day itself is excluded. Counts within 1, 5 and
10 km (haversine, inclusive) and the distance to the nearest such fire. FOD
starts on 1992-01-01, so windows of samples dated before 2002-01-01 are
truncated (a 2001-07-01 sample sees 1992-01-01 .. 2001-06-30, 9.5 years);
window_years records the length actually covered.
Same-place controls (the d-7 / d+7 rows of the *xover files) take the history
of their pair's FIRE row, i.e. the window ends the day before the case fire's
date: D_ref = case date (hist_ref_date). Without this a d+7 control counts its
own case fire (7 days earlier, 0 m away) as a past fire: a direct label leak
(review finding F5; before v4 every d+7 control had a past fire < 1 m).
Computing at the case date was chosen over "own date minus the own fire"
because it also drops every other fire of the week between the case and the
d+7 control (those cluster around the case in space and time and would leak
it too), and because it makes history identical within a same-place pair, as
a place attribute should be in a case-crossover comparison: only weather
then differs between a fire and its own controls. See case_reference_dates.

Run (from code/):
  python -m wildfire.build_samples ca0111      -> data/new/new_samples_ca0111.csv, ..xover.csv
  python -m wildfire.build_samples season2019  -> data/new/new_samples_season2019(_weekly).csv
  python -m wildfire.build_samples blocks      -> data/new/block_features_new.csv
  python -m wildfire.build_samples history     -> data/new/history_rolling.csv
  python -m wildfire.build_samples checks      -> shortcut checks on the new samples
  python -m wildfire.build_samples west --blocks-west blocks_west.csv.gz \
         --fires-west fires_in_wui_west.csv    -> new_samples_west.csv, ..westxover.csv,
                                                  block_features_west.csv,
                                                  history_rolling_west.csv (needs the FOD sqlite)
Each step skips outputs that already exist (delete a file to rebuild it).
"""
import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ constants
NEG_PER_POS = 2
MIN_FIRE_ACRES = 0.0
SEED = 0
NEG_SEASON_DAYS = 30
BURN_DAYS = 3
XOVER_DAYS = 7
N_BINS = 10
VAL_YEAR, TEST_YEAR = 2019, 2020
EARTH_KM = 6371.0088
HIST_YEARS = 10
HIST_RADII = (1, 5, 10)
FOD_FIRST_DAY = "1992-01-01"
CELL_MAX_KM = 6.0
SEASON = ("2019-06-01", "2019-11-30")
SKIP_MONTH = 10                      # October 2019 already pulled (samples_mapmonth)
ID_BASE = {"ca0111": 10_000_000, "ca0111xover": 20_000_000, "season2019": 30_000_000,
           "west": 40_000_000, "westxover": 50_000_000}
MAP_YEARS = (1990, 2000, 2010, 2020)
# SILVIS field names per map decade (CA geodatabase)
CA_FIELDS = {2000: dict(cls="WUICLASS2000", huden="HUDEN2000", veg="VEG2001PC", flag="WUIFLAG2000"),
             2010: dict(cls="WUICLASS2010", huden="HUDEN2010", veg="VEG2011PC", flag="WUIFLAG2010"),
             2020: dict(cls="WUICLASS2020", huden="HUDEN2020", veg="VEG2019PC", flag="WUIFLAG2020")}
VEG_YEAR = {1990: 1992, 2000: 2001, 2010: 2011, 2020: 2019}       # vegetation year paired with a map
WEST_STATES = ["WA", "OR", "NV", "ID", "MT", "WY", "UT", "CO", "AZ", "NM"]
COLS = ["sample_id", "lat", "lon", "date", "fire_acres", "label", "split", "pair_id"]


def _paths():
    work = Path(os.environ.get("WILDFIRE_WORK", Path.home() / "wildfire_work"))
    data = work / "data"
    fod = Path(os.environ.get("WILDFIRE_FOD", work / "fod" / "Data" / "FPA_FOD_20221014.sqlite"))
    gdb = Path(os.environ.get("WILDFIRE_WUI", work / "wui" / "CA_wui_block_1990_2020_change_v4.gdb"))
    return work, data, data / "new", fod, gdb


def log(msg, logfile=None):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if logfile:
        with open(logfile, "a") as f:
            f.write(line + "\n")


def decade_for(year, years=MAP_YEARS):
    """Latest WUI map at or before `year` (same rule as export_blocks.py)."""
    prior = [y for y in years if y <= year]
    return max(prior) if prior else min(years)


def split_of(year):
    year = np.asarray(year)
    return np.where(year == TEST_YEAR, "test", np.where(year == VAL_YEAR, "val", "train"))


# ------------------------------------------------------------------ FOD
def load_fod(path, states=("CA",), years=None, cols_extra=()):
    """FPA FOD fires as in prepare_dataset.load_fod (6th ed. text dates m/d/Y),
    for the given states and years; columns FOD_ID, lat, lon, date, fire_acres, state."""
    st = ",".join(f"'{s}'" for s in states)
    q = (f"SELECT FOD_ID, FIRE_YEAR, DISCOVERY_DATE, STATE, LATITUDE, LONGITUDE, FIRE_SIZE"
         f"{''.join(', ' + c for c in cols_extra)} FROM Fires WHERE STATE IN ({st})")
    if years:
        q += f" AND FIRE_YEAR BETWEEN {int(years[0])} AND {int(years[1])}"
    with sqlite3.connect(path) as con:
        df = pd.read_sql_query(q, con)
    d = df["DISCOVERY_DATE"]
    if pd.api.types.is_numeric_dtype(d):
        d = pd.to_datetime(d - 2440587.5, unit="D")
    else:
        d = pd.to_datetime(d, format="%m/%d/%Y")
    df["date"] = pd.to_datetime(d).dt.normalize()
    if years:
        df = df[df["date"].dt.year.between(*years)]
    out = df.rename(columns={"LATITUDE": "lat", "LONGITUDE": "lon", "FIRE_SIZE": "fire_acres",
                             "STATE": "state"})
    out = out[["FOD_ID", "lat", "lon", "date", "fire_acres", "state"] + list(cols_extra)]
    return out.dropna(subset=["lat", "lon", "date"]).drop_duplicates("FOD_ID").reset_index(drop=True)


# ------------------------------------------------------------------ places
def random_wui_points(wui, n, rng):
    """n random points spread evenly over the AREA of `wui` (lon/lat rejection
    sampling) -- prepare_dataset.random_wui_points with weight=None."""
    import geopandas as gpd
    x0, y0, x1, y1 = wui.total_bounds
    got = []
    while sum(len(g) for g in got) < n:
        m = max(2000, 3 * n)
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(rng.uniform(x0, x1, m), rng.uniform(y0, y1, m)),
                               crs=4326)
        hit = gpd.sjoin(pts, wui[["geometry"]], how="inner", predicate="within")
        got.append(hit[~hit.index.duplicated()].geometry)
    g = pd.concat(got).iloc[:n]
    return np.column_stack([g.y.to_numpy(), g.x.to_numpy()])


class PolygonPlaces:
    """No-fire places from block polygons (CA geodatabase): uniform over the
    area of the band's blocks, exactly as the original."""

    def __init__(self, wui, dens_col):
        self.wui = wui
        self.dens = wui[dens_col].fillna(0).to_numpy(float)

    def draw(self, mask, n, rng):
        return random_wui_points(self.wui[mask], n, rng)


class CentroidPlaces:
    """No-fire places when only a block TABLE is available (blocks_west.csv.gz has
    centroids, no polygons): a block of the band is picked with probability
    proportional to its area (= uniform over the band's area at block resolution)
    and the sample is put at the block centroid."""

    def __init__(self, blocks, dens_col):
        self.blocks = blocks.reset_index(drop=True)
        self.dens = self.blocks[dens_col].fillna(0).to_numpy(float)
        self.last_idx = None

    def draw(self, mask, n, rng):
        idx = np.nonzero(mask)[0]
        p = self.blocks["area_km2"].to_numpy(float)[idx].clip(min=0)
        p = p / p.sum() if p.sum() > 0 else None
        pick = rng.choice(idx, size=n, p=p)
        b = self.blocks.iloc[pick]
        out = np.column_stack([b.lat.to_numpy(float), b.lon.to_numpy(float), pick.astype(float)])
        return out


def burn_set_round(lat, lon, dates, days=BURN_DAYS):
    """(round(lat,1), round(lon,1), day) for every fire and every day within +-days
    (prepare_dataset.make_samples)."""
    s = set()
    for la, lo, d in zip(np.round(lat, 1), np.round(lon, 1), pd.to_datetime(dates)):
        for off in range(-days, days + 1):
            s.add((la, lo, d + pd.Timedelta(days=off)))
    return s


def box_floor(v):
    """0.1-degree box index as in samples_xover.csv: floor(v / 0.1), float error
    included (39.8 / 0.1 = 397.99999999999994 -> 397). floor(v * 10) puts such
    values in the next box and does not reproduce the file."""
    return np.floor(np.asarray(v, float) / 0.1)


def burn_set_floor(lat, lon, dates, days=BURN_DAYS):
    """(floor box, day) keys as recovered from samples_xover.csv; day as int days."""
    d = pd.to_datetime(pd.Series(dates)).values.astype("datetime64[D]").astype(np.int64)
    s = set()
    for la, lo, di in zip(box_floor(lat), box_floor(lon), d):
        for off in range(-days, days + 1):
            s.add((la, lo, int(di) + off))
    return s


def match_negatives(pos, fire_dens, places, burning, rng, log_fn=print):
    """No-fire rows for `pos` (FOD_ID, date) with housing-density matching:
    prepare_dataset.make_samples, weight='matched', loop kept as in the original.
    Returns rows (lat, lon, date, fire_acres, label, pair_id[, block_index])."""
    edges = np.quantile(fire_dens, np.linspace(0.1, 0.9, 9))
    fire_bin = np.digitize(fire_dens, edges)
    block_bin = np.digitize(places.dens, edges)
    pools = {b: [] for b in range(N_BINS)}
    t0 = time.time()

    def draw(b):
        if not pools[b]:
            need = 4 * NEG_PER_POS * int((fire_bin == b).sum()) + 100
            mask = block_bin == b
            if not mask.any():
                raise SystemExit(f"density band {b} has no WUI blocks")
            pools[b] = list(places.draw(mask, need, rng))
            log_fn(f"    band {b}: drew {need} places from {int(mask.sum())} blocks "
                   f"({time.time() - t0:.0f} s)")
        return pools[b].pop()

    rows = []
    for j, (fid, d) in enumerate(zip(pos.FOD_ID, pos.date)):
        got = 0
        while got < NEG_PER_POS:
            pt = draw(fire_bin[j])
            lat, lon = pt[0], pt[1]
            day = d + pd.Timedelta(days=int(rng.integers(-NEG_SEASON_DAYS, NEG_SEASON_DAYS + 1)))
            if day.year != d.year or (round(lat, 1), round(lon, 1), day) in burning:
                continue
            rows.append((lat, lon, day, 0.0, 0, fid) + ((int(pt[2]),) if len(pt) > 2 else ()))
            got += 1
    return rows, edges


def assemble(pos, neg, id_base):
    """Shuffle fires + no-fire rows (random_state=SEED), ids from id_base,
    split by year; extra columns (decade, block index) are kept after COLS."""
    s = pd.concat([pos, neg], ignore_index=True)
    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["split"] = split_of(s.date.dt.year)
    s.insert(0, "sample_id", id_base + np.arange(len(s), dtype=np.int64))
    return s


def make_xover(samples, all_fires, id_base):
    """Same-place controls for every fire row of `samples` (rule recovered from
    samples_xover.csv, see module doc). Returns fire rows + controls."""
    fires = samples[samples.label == 1].sort_values("sample_id").reset_index(drop=True)
    burn = burn_set_floor(all_fires.lat.values, all_fires.lon.values, all_fires.date.values)
    rows = []
    for off in (-XOVER_DAYS, XOVER_DAYS):
        c = fires.copy()
        c["date"] = c.date + pd.Timedelta(days=off)
        c["_off"] = off
        rows.append(c)
    c = pd.concat(rows, ignore_index=True).sort_values(["sample_id", "_off"]).reset_index(drop=True)
    di = c.date.values.astype("datetime64[D]").astype(np.int64)
    keep = np.array([(la, lo, int(d)) not in burn
                     for la, lo, d in zip(box_floor(c.lat), box_floor(c.lon), di)])
    c = c[keep].reset_index(drop=True)
    c["label"] = 0
    c["fire_acres"] = 0.0
    c["sample_id"] = id_base + np.arange(len(c), dtype=np.int64)
    out = pd.concat([fires, c.drop(columns="_off")], ignore_index=True)
    out = out.sort_values(["date", "sample_id"], kind="stable").reset_index(drop=True)
    return out, int((~keep).sum())


# ------------------------------------------------------------------ CA blocks
def load_ca_blocks(gdb, decades=(2000, 2010)):
    import pyogrio
    cols = ["BLK20"] + [CA_FIELDS[d][k] for d in decades for k in ("cls", "huden", "veg", "flag")]
    g = pyogrio.read_dataframe(gdb, columns=cols)
    if g.crs is None or g.crs.to_epsg() != 5070:
        g = g.to_crs(5070)
    g["blk_area_km2"] = g.geometry.area / 1e6
    return g


def wui_of(blocks5070, decade):
    f = CA_FIELDS[decade]
    keep = blocks5070[f["cls"]].astype(str).str.contains("Intermix|Interface", case=False)
    return blocks5070.loc[keep, ["geometry", f["huden"]]].to_crs(4326).reset_index(drop=True)


def fires_in_wui(fires, wui):
    import geopandas as gpd
    pts = gpd.GeoDataFrame(fires, geometry=gpd.points_from_xy(fires.lon, fires.lat), crs=4326)
    hit = gpd.sjoin(pts, wui, how="inner", predicate="within")
    return fires.loc[fires.index.isin(hit.index)].reset_index(drop=True)


def fire_density(fires, wui, col):
    import geopandas as gpd
    fp = gpd.GeoDataFrame(fires, geometry=gpd.points_from_xy(fires.lon, fires.lat), crs=4326)
    hit = gpd.sjoin(fp, wui[[col, "geometry"]], predicate="within", how="left")
    return hit[~hit.index.duplicated()][col].fillna(0).to_numpy()


def block_join(samples, blocks5070, decade_of_year=decade_for):
    """Block inputs per sample (blocks.py, but with the 2000 map for 2001-2009):
    point in polygon in EPSG:5070, fields of the decade matching the sample year."""
    import geopandas as gpd
    u = samples[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
    pts = gpd.GeoDataFrame(u, geometry=gpd.points_from_xy(u.lon, u.lat), crs=4326).to_crs(5070)
    fields = sorted({c for d in CA_FIELDS for c in CA_FIELDS[d].values() if c in blocks5070.columns})
    j = gpd.sjoin(pts, blocks5070[fields + ["BLK20", "blk_area_km2", "geometry"]], how="left",
                  predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    u = pd.concat([u, pd.DataFrame(j.drop(columns=["geometry", "lat", "lon", "index_right"],
                                          errors="ignore").values,
                                   columns=[c for c in j.columns if c not in
                                            ("geometry", "lat", "lon", "index_right")])], axis=1)
    m = samples[["sample_id", "lat", "lon", "date"]].merge(u, on=["lat", "lon"], how="left")
    dec = pd.to_datetime(m.date).dt.year.map(decade_of_year)
    out = pd.DataFrame({"sample_id": m.sample_id.values, "wui_decade": dec.values})
    for col in ("blk_huden", "blk_veg_pc", "_flag"):
        out[col] = np.nan
    for d, f in CA_FIELDS.items():
        sel = (dec == d).to_numpy()
        if not sel.any():
            continue
        if f["huden"] not in m:
            raise SystemExit(f"fields of the {d} map were not loaded")
        out.loc[sel, "blk_huden"] = pd.to_numeric(m.loc[sel, f["huden"]]).values
        out.loc[sel, "blk_veg_pc"] = pd.to_numeric(m.loc[sel, f["veg"]]).values
        out.loc[sel, "_flag"] = pd.to_numeric(m.loc[sel, f["flag"]]).values
    out["blk_area_km2"] = pd.to_numeric(m.blk_area_km2).values
    out["blk_intermix"] = np.where(out._flag.isna(), np.nan, (out._flag == 1).astype(float))
    out["blk_interface"] = np.where(out._flag.isna(), np.nan, (out._flag == 2).astype(float))
    out["blk_id"] = m.BLK20.values
    return out[["sample_id", "blk_huden", "blk_area_km2", "blk_veg_pc", "blk_intermix", "blk_interface",
                "blk_id", "wui_decade"]]


# ------------------------------------------------------------------ CA 2001-2011
def build_ca(fod_path, gdb, out_dir, years=(2001, 2011), logfile=None, existing_wui=None):
    """Fires in the decade's WUI map + matched no-fire samples + same-place
    controls. Writes new_samples_ca0111.csv, new_samples_ca0111xover.csv and
    fires_wui_ca0111.csv (the fire list, with its map decade)."""
    p_s = out_dir / "new_samples_ca0111.csv"
    p_x = out_dir / "new_samples_ca0111xover.csv"
    p_f = out_dir / "fires_wui_ca0111.csv"
    L = lambda m: log(m, logfile)  # noqa: E731
    if p_s.exists() and p_x.exists():
        L(f"{p_s.name} and {p_x.name} exist: skipped")
        return
    rng = np.random.default_rng(SEED)
    ca = load_fod(fod_path, ("CA",), years)
    ca = ca[ca.fire_acres >= MIN_FIRE_ACRES].reset_index(drop=True)
    ca["decade"] = ca.date.dt.year.map(decade_for)
    L(f"CA FOD fires {years[0]}-{years[1]}: {len(ca)}; map decades {ca.decade.value_counts().to_dict()}")
    blocks = load_ca_blocks(gdb, sorted(ca.decade.unique()))
    L(f"{len(blocks)} SILVIS blocks read")
    fires_parts, wuis, dens = [], {}, {}
    for dec in sorted(ca.decade.unique()):
        wui = wui_of(blocks, dec)
        sub = ca[ca.decade == dec].reset_index(drop=True)
        inside = fires_in_wui(sub, wui)
        L(f"  {dec} map: {len(wui)} WUI blocks; {len(inside)} of {len(sub)} fires in the WUI")
        fires_parts.append(inside)
        wuis[dec] = wui
    fires = pd.concat(fires_parts, ignore_index=True)
    fires.to_csv(p_f, index=False, date_format="%Y-%m-%d")
    # no-fire draws are blocked by every WUI fire: the new ones and, at the
    # 2011/2012 boundary, the existing 2012-2020 WUI fires
    bl = fires[["lat", "lon", "date"]]
    if existing_wui is not None:
        bl = pd.concat([bl, existing_wui[["lat", "lon", "date"]]], ignore_index=True)
    burning = burn_set_round(bl.lat.values, bl.lon.values, bl.date.values)
    pos_all, neg_all = [], []
    for dec in sorted(wuis):
        col = CA_FIELDS[dec]["huden"]
        pos = fires[fires.decade == dec].reset_index(drop=True)
        fd = fire_density(pos, wuis[dec], col)
        places = PolygonPlaces(wuis[dec], col)
        L(f"  {dec} map: drawing {NEG_PER_POS * len(pos)} no-fire samples for {len(pos)} fires")
        rows, edges = match_negatives(pos, fd, places, burning, rng, L)
        L(f"  {dec} map density band edges (housing units/km2): {np.round(edges, 2).tolist()}")
        neg = pd.DataFrame(rows, columns=["lat", "lon", "date", "fire_acres", "label", "pair_id"])
        neg["decade"] = dec
        pos_all.append(pos.assign(label=1, pair_id=pos.FOD_ID)[["lat", "lon", "date", "fire_acres", "label",
                                                               "pair_id", "decade"]])
        neg_all.append(neg)
    s = assemble(pd.concat(pos_all, ignore_index=True), pd.concat(neg_all, ignore_index=True),
                 ID_BASE["ca0111"])
    s[COLS].to_csv(p_s, index=False, date_format="%Y-%m-%d")
    L(f"-> {p_s.name}: {len(s)} rows ({int(s.label.sum())} fires)")
    allca = load_fod(fod_path, ("CA",), None)
    x, dropped = make_xover(s[COLS], allca, ID_BASE["ca0111xover"])
    x[COLS].to_csv(p_x, index=False, date_format="%Y-%m-%d")
    L(f"-> {p_x.name}: {len(x)} rows ({int(x.label.sum())} fires, {int((x.label == 0).sum())} controls; "
      f"{dropped} controls dropped for a nearby fire)")


# ------------------------------------------------------------------ season 2019
def assign_cells(cells, fires, max_km=CELL_MAX_KM):
    """Nearest map cell (haversine) for each fire; fires farther than max_km get -1."""
    from sklearn.neighbors import BallTree
    tree = BallTree(np.radians(cells[["lat", "lon"]].values), metric="haversine")
    d, idx = tree.query(np.radians(fires[["lat", "lon"]].values), k=1)
    f = fires.copy()
    f["cell_km"] = d[:, 0] * EARTH_KM
    f["cell"] = np.where(f.cell_km <= max_km, idx[:, 0], -1)
    return f


def build_season(mapmonth, fires_wui, out_dir, logfile=None):
    L = lambda m: log(m, logfile)  # noqa: E731
    p = out_dir / "new_samples_season2019.csv"
    pw = out_dir / "new_samples_season2019_weekly.csv"
    pf = out_dir / "season2019_fires.csv"
    m = pd.read_csv(mapmonth)
    cells = m.drop_duplicates(["lat", "lon"])[["lat", "lon"]].reset_index(drop=True)
    cells["cell"] = np.arange(len(cells))
    f = pd.read_csv(fires_wui, parse_dates=["date"])
    f = assign_cells(cells, f)
    # reproduce the October 2019 count used in E10
    o = f[(f.date >= "2019-10-01") & (f.date <= "2019-10-31")]
    L(f"October 2019 check: {len(o)} WUI fires, {int((o.cell < 0).sum())} beyond {CELL_MAX_KM} km, "
      f"{o[o.cell >= 0].groupby(['cell', 'date']).ngroups} fire cell-days (E10: 335 fires, 326 cell-days); "
      f"max fire-cell distance {o.cell_km.max():.2f} km")
    if p.exists() and pw.exists():
        L("season2019 files exist: skipped")
        return
    days = pd.date_range(*SEASON, freq="D")
    days = days[days.month != SKIP_MONTH]
    grid = pd.DataFrame({"date": np.repeat(days.values, len(cells)),
                         "cell": np.tile(cells.cell.values, len(days))})
    grid = grid.merge(cells, on="cell", how="left")
    sf = f[(f.date >= SEASON[0]) & (f.date <= SEASON[1]) & (f.date.dt.month != SKIP_MONTH)]
    L(f"season fires Jun-Nov 2019 without Oct: {len(sf)}; {int((sf.cell < 0).sum())} farther than "
      f"{CELL_MAX_KM} km from every cell (not counted)")
    sf = sf[sf.cell >= 0]
    sf[["FOD_ID", "lat", "lon", "date", "fire_acres", "cause", "cell", "cell_km"]].to_csv(
        pf, index=False, date_format="%Y-%m-%d")
    agg = sf.groupby(["cell", "date"]).agg(n=("FOD_ID", "size"), acres=("fire_acres", "sum")).reset_index()
    grid = grid.merge(agg, on=["cell", "date"], how="left")
    grid["label"] = (grid.n.fillna(0) > 0).astype(int)
    grid["fire_acres"] = grid.acres.fillna(0.0)
    grid["sample_id"] = ID_BASE["season2019"] + np.arange(len(grid), dtype=np.int64)
    grid["pair_id"] = grid.sample_id
    grid["split"] = "val"
    grid[COLS].to_csv(p, index=False, date_format="%Y-%m-%d")
    L(f"-> {p.name}: {len(grid)} cell-days ({len(cells)} cells x {len(days)} days), "
      f"{int(grid.label.sum())} fire cell-days from {int(agg.n.sum())} fires")
    wk = grid[((grid.date - pd.Timestamp(SEASON[0])).dt.days % 7) == 0]
    wk[COLS].to_csv(pw, index=False, date_format="%Y-%m-%d")
    L(f"-> {pw.name}: {len(wk)} cell-days ({wk.date.nunique()} days, every 7th day from 1 June), "
      f"{int(wk.label.sum())} fire cell-days")


# ------------------------------------------------------------------ rolling history
def case_reference_dates(samples, tol_deg=1e-9):
    """Reference date for the rolling fire history of each row: the row's own
    date, except for same-place controls (label 0, same pair_id and the same
    point as their pair's fire row), which get their case fire's date.
    Returns a datetime64 Series aligned to samples (F5 fix, see module doc)."""
    s = samples[["lat", "lon", "date", "label", "pair_id"]].copy()
    s["date"] = pd.to_datetime(s.date)
    f = s[s.label == 1].drop_duplicates("pair_id").set_index("pair_id")
    ref = s.date.copy()
    ctl = (s.label == 0) & s.pair_id.isin(f.index)
    if ctl.any():
        fp = f.reindex(s.loc[ctl, "pair_id"])
        same = ((np.abs(fp.lat.to_numpy() - s.loc[ctl, "lat"].to_numpy()) <= tol_deg) &
                (np.abs(fp.lon.to_numpy() - s.loc[ctl, "lon"].to_numpy()) <= tol_deg))
        idx = s.index[ctl][same]
        ref.loc[idx] = fp.date.to_numpy()[same]
    return ref


def rolling_history(samples, fires, years=HIST_YEARS, radii=HIST_RADII, first_day=FOD_FIRST_DAY,
                    chunk=2000, log_fn=None):
    """Fires discovered in [date - years, date) around each sample: counts within
    each radius (km, inclusive) and distance to the nearest one (km).
    samples: sample_id, lat, lon, date (+ optional hist_ref_date: the date the
    window ends at, e.g. the case date for same-place controls, see
    case_reference_dates); fires: lat, lon, date."""
    from sklearn.neighbors import BallTree
    s = samples[["sample_id", "lat", "lon", "date"]].copy()
    s["date"] = pd.to_datetime(samples["hist_ref_date"] if "hist_ref_date" in samples else s.date)
    ud = pd.Series(pd.to_datetime(s.date.unique()))
    lo = pd.Series([d - pd.DateOffset(years=years) for d in ud], index=ud)
    s["lo"] = s.date.map(lo)
    di = s.date.values.astype("datetime64[D]").astype(np.int64)
    li = s.lo.values.astype("datetime64[D]").astype(np.int64)
    f0 = np.datetime64(first_day, "D").astype(np.int64)
    s["window_years"] = (di - np.maximum(li, f0)) / 365.25
    fd = pd.to_datetime(fires.date).values.astype("datetime64[D]").astype(np.int64)
    fll = np.radians(fires[["lat", "lon"]].to_numpy(float))
    order = np.argsort(fd, kind="stable")
    fd, fll = fd[order], fll[order]
    tree = BallTree(fll, metric="haversine")
    rmax = max(radii)
    # group samples by location
    key = pd.MultiIndex.from_arrays([s.lat.values, s.lon.values])
    codes, uniq = pd.factorize(key)
    n_loc = len(uniq)
    locs = np.radians(np.column_stack([uniq.get_level_values(0), uniq.get_level_values(1)]))
    by_loc = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[by_loc], np.arange(n_loc + 1))
    counts = {r: np.zeros(len(s), np.int64) for r in radii}
    near = np.full(len(s), np.inf)
    fallback = []
    t0 = time.time()
    for c0 in range(0, n_loc, chunk):
        c1 = min(n_loc, c0 + chunk)
        ind, dist = tree.query_radius(locs[c0:c1], r=rmax / EARTH_KM, return_distance=True)
        for k in range(c1 - c0):
            rows = by_loc[starts[c0 + k]:starts[c0 + k + 1]]
            ii = np.sort(ind[k])                      # fire indices are in date order
            dd = dist[k][np.argsort(ind[k])] * EARTH_KM
            fdate = fd[ii]
            a = np.searchsorted(fdate, li[rows], "left")
            b = np.searchsorted(fdate, di[rows], "left")
            for r in radii:
                cs = np.concatenate([[0], np.cumsum(dd <= r)])
                counts[r][rows] = cs[b] - cs[a]
            if len(dd):
                ext = np.concatenate([dd, [np.inf]])
                idx = np.column_stack([a, b]).ravel()
                mins = np.minimum.reduceat(ext, idx)[::2]
                mins[a >= b] = np.inf
                near[rows] = mins
            if np.isinf(near[rows]).any():
                fallback.append(c0 + k)
        if log_fn and (c1 == n_loc or (c0 // chunk) % 20 == 0):
            log_fn(f"    history: {c1}/{n_loc} locations ({time.time() - t0:.0f} s)")
    # nearest fire beyond the largest radius: exact distance to every fire
    for loc in fallback:
        rows = by_loc[starts[loc]:starts[loc + 1]]
        la, lo_ = locs[loc]
        h = (np.sin((fll[:, 0] - la) / 2) ** 2 +
             np.cos(la) * np.cos(fll[:, 0]) * np.sin((fll[:, 1] - lo_) / 2) ** 2)
        dd = 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
        a = np.searchsorted(fd, li[rows], "left")
        b = np.searchsorted(fd, di[rows], "left")
        ext = np.concatenate([dd, [np.inf]])
        mins = np.minimum.reduceat(ext, np.column_stack([a, b]).ravel())[::2]
        mins[a >= b] = np.inf
        near[rows] = np.where(np.isinf(near[rows]), mins, near[rows])
    out = pd.DataFrame({"sample_id": s.sample_id.values})
    for r in radii:
        out[f"hist_n_{r}km"] = counts[r]
    out["hist_nearest_km"] = np.where(np.isinf(near), np.nan, near)
    out["window_years"] = s.window_years.round(3).values
    out.attrs["n_fallback_locations"] = len(fallback)
    return out


def history_columns(h):
    """Same names and transforms as history_features.csv (log1p)."""
    out = pd.DataFrame({"sample_id": h.sample_id.values})
    out["past_fires_1km"] = np.log1p(h.hist_n_1km)
    out["past_fires_5km"] = np.log1p(h.hist_n_5km)
    out["past_fires_10km"] = np.log1p(h.hist_n_10km)
    out["nearest_past_fire_km"] = np.log1p(h.hist_nearest_km)
    for c in ("hist_n_1km", "hist_n_5km", "hist_n_10km", "hist_nearest_km", "window_years"):
        out[c] = h[c].values
    return out


# ------------------------------------------------------------------ western states
def load_west(blocks_path, fires_path, states=WEST_STATES, years=(2001, 2020)):
    """Read export_blocks.py outputs. Returns (blocks, wui_fires, all_fires)."""
    b = pd.read_csv(blocks_path, dtype={"block_id": str}, low_memory=False)
    b = b[b.state.isin(states)].reset_index(drop=True)
    f = pd.read_csv(fires_path, dtype={"block_id": str}, low_memory=False)
    f = f[f.state.isin(states)]
    f["date"] = pd.to_datetime(f.discovery_date.astype(str).str[:10], format="%Y-%m-%d")
    f = f[f.date.dt.year.between(*years) & (f.fire_size >= MIN_FIRE_ACRES)]
    f = f.dropna(subset=["latitude", "longitude", "date"]).drop_duplicates("fod_id")
    f = f.rename(columns={"fod_id": "FOD_ID", "latitude": "lat", "longitude": "lon", "fire_size": "fire_acres"})
    if "wui_decade" not in f:
        f["wui_decade"] = f.date.dt.year.map(decade_for)
    allf = f.reset_index(drop=True)
    w = allf[pd.to_numeric(allf.is_wui_at_fire, errors="coerce") == 1].reset_index(drop=True)
    w["decade"] = w.wui_decade.astype(int)
    return b, w, allf


def west_block_cols(df, decade, prefix=""):
    vy = VEG_YEAR[decade]
    flag = pd.to_numeric(df.get(f"{prefix}wui_flag_{decade}"), errors="coerce")
    return pd.DataFrame({
        "blk_huden": pd.to_numeric(df.get(f"{prefix}huden_{decade}"), errors="coerce").values,
        "blk_area_km2": pd.to_numeric(df["block_area_km2" if prefix == "" and "block_area_km2" in df
                                         else "area_km2"], errors="coerce").values,
        "blk_veg_pc": pd.to_numeric(df.get(f"veg_{vy}"), errors="coerce").values,
        "blk_intermix": np.where(flag.isna(), np.nan, (flag == 1).astype(float)),
        "blk_interface": np.where(flag.isna(), np.nan, (flag == 2).astype(float)),
        "blk_id": df["block_id"].values, "wui_decade": decade})


def build_west(blocks_path, fires_path, out_dir, states=WEST_STATES, years=(2001, 2020), logfile=None,
               tag="west"):
    """Same rules as build_ca, from the block TABLE (centroid places)."""
    L = lambda m: log(m, logfile)  # noqa: E731
    p_s = out_dir / f"new_samples_{tag}.csv"
    p_x = out_dir / f"new_samples_{tag}xover.csv"
    p_b = out_dir / f"block_features_{tag}.csv"
    if p_s.exists() and p_x.exists() and p_b.exists():
        L(f"{tag} files exist: skipped")
        return
    rng = np.random.default_rng(SEED)
    blocks, fires, allf = load_west(blocks_path, fires_path, states, years)
    L(f"{tag}: {len(blocks)} blocks, {len(allf)} fires {years[0]}-{years[1]}, {len(fires)} in the WUI at fire "
      f"time; decades {fires.decade.value_counts().sort_index().to_dict()}")
    burning = burn_set_round(fires.lat.values, fires.lon.values, fires.date.values)
    pos_all, neg_all, blk_neg = [], [], []
    for dec in sorted(fires.decade.unique()):
        wb = blocks[pd.to_numeric(blocks[f"is_wui_{dec}"], errors="coerce") == 1].reset_index(drop=True)
        pos = fires[fires.decade == dec].reset_index(drop=True)
        fd = pd.to_numeric(pos[f"huden_{dec}"], errors="coerce").fillna(0).to_numpy()
        places = CentroidPlaces(wb, f"huden_{dec}")
        L(f"  {dec} map: {len(wb)} WUI blocks; {len(pos)} fires")
        rows, edges = match_negatives(pos, fd, places, burning, rng, L)
        neg = pd.DataFrame([r[:6] for r in rows], columns=["lat", "lon", "date", "fire_acres", "label", "pair_id"])
        neg["decade"] = dec
        neg["_blk"] = [r[6] for r in rows]
        bn = west_block_cols(wb.iloc[neg._blk.values].reset_index(drop=True), dec)
        neg = pd.concat([neg, bn.drop(columns="wui_decade")], axis=1)
        p = pos.assign(label=1, pair_id=pos.FOD_ID)[["lat", "lon", "date", "fire_acres", "label", "pair_id",
                                                     "decade"]]
        p = pd.concat([p, west_block_cols(pos, dec).drop(columns="wui_decade")], axis=1)
        pos_all.append(p)
        neg_all.append(neg.drop(columns="_blk"))
    s = assemble(pd.concat(pos_all, ignore_index=True), pd.concat(neg_all, ignore_index=True), ID_BASE[tag])
    s[COLS].to_csv(p_s, index=False, date_format="%Y-%m-%d")
    bcols = ["blk_huden", "blk_area_km2", "blk_veg_pc", "blk_intermix", "blk_interface", "blk_id"]
    bf = s[["sample_id"] + bcols].assign(wui_decade=s.decade.values)
    x, dropped = make_xover(s[COLS], allf, ID_BASE[tag + "xover"])
    # controls sit at their fire's point: same block, same decade
    ctrl = x[x.label == 0][["sample_id", "pair_id"]].merge(
        bf.merge(s[["sample_id", "pair_id", "label"]], on="sample_id").query("label == 1")
        .drop(columns=["sample_id", "label"]), on="pair_id", how="left").drop(columns="pair_id")
    pd.concat([bf, ctrl], ignore_index=True).to_csv(p_b, index=False)
    x[COLS].to_csv(p_x, index=False, date_format="%Y-%m-%d")
    L(f"-> {p_s.name}: {len(s)} rows ({int(s.label.sum())} fires); {p_x.name}: {len(x)} rows "
      f"({dropped} controls dropped); {p_b.name}")


# ------------------------------------------------------------------ checks
def shortcut_checks(samples, blocks, log_fn=print):
    """Original shortcut_checks idea, on train-only samples: medians of block
    housing density / area for fire vs no-fire, and day-of-year balance
    (median day, and a logistic regression on sin/cos day of year, AUROC by
    leave-one-year-out; 0.5 = no seasonal shortcut)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    s = samples.merge(blocks[["sample_id", "blk_huden", "blk_area_km2"]], on="sample_id", how="left")
    s["date"] = pd.to_datetime(s.date)
    med = s.groupby("label")[["blk_huden", "blk_area_km2"]].median()
    med.index = ["no-fire" if i == 0 else "fire" for i in med.index]
    doy = s.date.dt.dayofyear
    dmed = doy.groupby(s.label).median()
    ang = doy.to_numpy() * 2 * np.pi / 365.25
    X = np.column_stack([np.sin(ang), np.cos(ang)])
    y = s.label.to_numpy()
    yr = s.date.dt.year.to_numpy()
    p = np.zeros(len(s))
    for Y in np.unique(yr):
        te = yr == Y
        m = LogisticRegression(max_iter=1000).fit(X[~te], y[~te])
        p[te] = m.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y, p)
    # pairwise: day difference no-fire - fire within a pair
    fire_day = s[s.label == 1].set_index("pair_id").date
    neg = s[s.label == 0]
    diff = (neg.date.values - fire_day.reindex(neg.pair_id).values).astype("timedelta64[D]").astype(int)
    res = {"median_huden": med.blk_huden.to_dict(), "median_block_km2": med.blk_area_km2.to_dict(),
           "median_doy": {"no-fire" if k == 0 else "fire": float(v) for k, v in dmed.items()},
           "calendar_LR_AUROC_leave_year_out": float(auc),
           "pair_day_diff_mean": float(diff.mean()), "pair_day_diff_abs_median": float(np.median(np.abs(diff))),
           "inside_block_share": float(s.blk_huden.notna().mean())}
    log_fn(f"    {res}")
    return res


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["ca0111", "season2019", "blocks", "history", "checks", "west"])
    ap.add_argument("--blocks-west")
    ap.add_argument("--fires-west")
    ap.add_argument("--states", default=",".join(WEST_STATES))
    ap.add_argument("--tag", default="west")
    ap.add_argument("--out-dir")
    ap.add_argument("--fod", help="west: FPA FOD sqlite for the fire history (default: WILDFIRE_FOD)")
    a = ap.parse_args(argv)
    work, data, new, fod, gdb = _paths()
    out = Path(a.out_dir) if a.out_dir else new
    out.mkdir(parents=True, exist_ok=True)
    logfile = work / "build_samples.log"
    L = lambda m: log(m, logfile)  # noqa: E731
    if a.step == "ca0111":
        ex = pd.read_csv(data / "fires_wui.csv", parse_dates=["date"])
        build_ca(fod, gdb, out, logfile=logfile, existing_wui=ex)
    elif a.step == "season2019":
        build_season(data / "samples_mapmonth.csv", data / "fires_wui.csv", out, logfile)
    elif a.step == "blocks":
        p = out / "block_features_new.csv"
        if p.exists():
            L(f"{p.name} exists: skipped")
            return
        files = ["new_samples_ca0111.csv", "new_samples_ca0111xover.csv", "new_samples_season2019.csv"]
        s = pd.concat([pd.read_csv(out / f, usecols=["sample_id", "lat", "lon", "date"]) for f in files])
        s = s.drop_duplicates("sample_id")
        decs = sorted({decade_for(y) for y in pd.to_datetime(s.date).dt.year.unique()})
        blocks = load_ca_blocks(gdb, decs)
        b = block_join(s, blocks)
        b.to_csv(p, index=False)
        L(f"-> {p.name}: {len(b)} rows, {b.blk_huden.notna().mean():.4%} inside a block; decades "
          f"{b.wui_decade.value_counts().sort_index().to_dict()}")
    elif a.step == "history":
        p = out / "history_rolling.csv"
        if p.exists():
            L(f"{p.name} exists: skipped")
            return
        fires = load_fod(fod, ("CA",), None)
        L(f"rolling history from {len(fires)} CA FOD fires {fires.date.min():%Y-%m-%d}..{fires.date.max():%Y-%m-%d}")
        parts = []
        files = [(data, "samples_all.csv"), (data, "samples_xover.csv"), (data, "samples_mapmonth.csv"),
                 (out, "new_samples_ca0111.csv"), (out, "new_samples_ca0111xover.csv"),
                 (out, "new_samples_season2019.csv")]
        for d, f in files:
            cp = out / f"_history_rolling_{Path(f).stem}.csv"
            if not cp.exists():
                s = pd.read_csv(d / f, usecols=["sample_id", "lat", "lon", "date", "label", "pair_id"])
                s = s.drop_duplicates("sample_id").reset_index(drop=True)
                s["hist_ref_date"] = case_reference_dates(s)
                n_ref = int((s.hist_ref_date != pd.to_datetime(s.date)).sum())
                L(f"  {f}: {n_ref} same-place controls use their case fire's date")
                h = rolling_history(s, fires, log_fn=L)
                history_columns(h).to_csv(cp, index=False)
                L(f"  {f}: {len(h)} rows, nearest beyond 10 km at {h.attrs['n_fallback_locations']} locations, "
                  f"window < 10 y for {(h.window_years < 9.999).sum()} rows -> {cp.name}")
            parts.append(pd.read_csv(cp))
        h = pd.concat(parts).drop_duplicates("sample_id")
        h.to_csv(p, index=False)
        L(f"-> {p.name}: {len(h)} rows")
    elif a.step == "checks":
        b = pd.read_csv(out / "block_features_new.csv")
        res = {}
        for f in ["new_samples_ca0111.csv", "new_samples_ca0111xover.csv"]:
            s = pd.read_csv(out / f)
            L(f"shortcut checks {f}")
            res[f] = shortcut_checks(s, b, L)
        import json
        (out / "shortcut_checks_new.json").write_text(json.dumps(res, indent=1))
    elif a.step == "west":
        if not (a.blocks_west and a.fires_west):
            raise SystemExit("west needs --blocks-west and --fires-west (outputs of export_blocks.py)")
        states = a.states.split(",")
        build_west(Path(a.blocks_west), Path(a.fires_west), out, states, logfile=logfile, tag=a.tag)
        p = out / f"history_rolling_{a.tag}.csv"
        if not p.exists():
            # history from every FOD fire in the 11 western states (CA included:
            # fires across a state border count too)
            fires = load_fod(a.fod or fod, sorted(set(states) | {"CA"} | set(WEST_STATES)), None)
            parts = []
            for f in (f"new_samples_{a.tag}.csv", f"new_samples_{a.tag}xover.csv"):
                s = pd.read_csv(out / f, usecols=["sample_id", "lat", "lon", "date", "label", "pair_id"])
                s = s.reset_index(drop=True)
                s["hist_ref_date"] = case_reference_dates(s)
                parts.append(history_columns(rolling_history(s, fires, log_fn=L)))
            pd.concat(parts).drop_duplicates("sample_id").to_csv(p, index=False)
            L(f"-> {p.name}")


if __name__ == "__main__":
    sys.exit(main())
