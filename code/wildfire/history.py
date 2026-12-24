"""Fire-history inputs from FPA FOD (Short 2022), using 1992-2011 fires only.

Every sample is dated 2012 or later, so fires from 1992-2011 can never
include the sample's own fire or any later one (no leakage).

For each sample point: number of past fires within 1, 5 and 10 km and the
distance in km to the nearest past fire (BallTree, haversine metric).

build_extra() then writes data/history_features.csv, the per-sample extra
inputs used by the models, in the original pipeline's columns and
transforms: housing_density = log1p(housing units/km2), block_area =
log1p(block km2), vegetation_pc (%), past_fires_1km/5km/10km = log1p(count),
nearest_past_fire_km = log1p(km), plus wui_intermix / wui_interface (0/1,
optional). Rows the original pipeline's history_features.csv covers
(samples_all) are taken from it unchanged; every other sample (same-place
controls, map cells) uses the rebuilt history and block join (blocks.py).
The original file used the 2010 SILVIS map for every year, so the 2020
samples_all rows (test year) carry 2010-map block values, not the
HUDEN2020 / VEG2019PC values blocks.py would give them; only 2020 rows
outside samples_all get the 2020 map. The 2020 test keeps the original
values (results/test_protocol.json).

Run:  python -m wildfire.blocks && python -m wildfire.history
"""
import sqlite3

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from .config import CACHE, DATA, FOD_SQLITE, HISTORY

EARTH_KM = 6371.0088
HIST_START, HIST_END = 1992, 2011


def load_fod(columns=("FOD_ID", "LATITUDE", "LONGITUDE", "DISCOVERY_DATE",
                      "FIRE_YEAR", "FIRE_SIZE", "NWCG_CAUSE_CLASSIFICATION",
                      "NWCG_GENERAL_CAUSE"), where="STATE='CA'"):
    con = sqlite3.connect(FOD_SQLITE)
    df = pd.read_sql(f"SELECT {', '.join(columns)} FROM Fires WHERE {where}", con)
    con.close()
    if "DISCOVERY_DATE" in df:
        df["DISCOVERY_DATE"] = pd.to_datetime(df["DISCOVERY_DATE"], format="%m/%d/%Y")
    return df


def history_features(lat, lon, past):
    """lat/lon arrays of sample points; past = DataFrame of past fires."""
    tree = BallTree(np.radians(past[["LATITUDE", "LONGITUDE"]].values),
                    metric="haversine")
    pts = np.radians(np.c_[lat, lon])
    out = {}
    for km, name in [(1, "hist_n_1km"), (5, "hist_n_5km"), (10, "hist_n_10km")]:
        out[name] = tree.query_radius(pts, r=km / EARTH_KM, count_only=True)
    d, _ = tree.query(pts, k=1)
    out["hist_nearest_km"] = d[:, 0] * EARTH_KM
    return pd.DataFrame(out)


def build(samples_file, out_file):
    s = pd.read_csv(DATA / samples_file)
    fod = load_fod(columns=("LATITUDE", "LONGITUDE", "FIRE_YEAR"),
                   where=f"STATE='CA' AND FIRE_YEAR BETWEEN {HIST_START} AND {HIST_END}")
    h = history_features(s.lat.values, s.lon.values, fod)
    h.insert(0, "sample_id", s.sample_id.values)
    h.to_csv(out_file, index=False)
    print(f"{samples_file}: {len(h)} rows from {len(fod)} past CA fires -> {out_file}")
    return h


def history_path(task):
    return CACHE / f"history_{task}.csv"


def load_history(task, samples_file):
    p = history_path(task)
    if not p.exists():
        build(samples_file, p)
    return pd.read_csv(p)


def build_extra():
    from .blocks import BLOCK_COLS  # noqa: F401
    from .config import BLOCK_FILE, EXTRA_FILE, ORIGINAL_EXTRA, TASK_FILES
    blk = pd.read_csv(BLOCK_FILE).set_index("sample_id")
    tasks = dict(TASK_FILES)
    if (DATA / "samples_mapmonth.csv").exists():
        tasks["mapmonth"] = ("samples_mapmonth.csv", None)
    parts = []
    for task, (sf, _) in tasks.items():
        h = load_history(task, sf).set_index("sample_id")
        b = blk.reindex(h.index)
        e = pd.DataFrame({
            "housing_density": np.log1p(b.blk_huden), "block_area": np.log1p(b.blk_area_km2),
            "vegetation_pc": b.blk_veg_pc,
            "past_fires_1km": np.log1p(h.hist_n_1km), "past_fires_5km": np.log1p(h.hist_n_5km),
            "past_fires_10km": np.log1p(h.hist_n_10km), "nearest_past_fire_km": np.log1p(h.hist_nearest_km),
            "wui_intermix": b.blk_intermix, "wui_interface": b.blk_interface}, index=h.index)
        e["source"] = "rebuilt"
        parts.append(e)
    e = pd.concat(parts)
    e = e[~e.index.duplicated()]
    if ORIGINAL_EXTRA.exists():
        o = pd.read_csv(ORIGINAL_EXTRA).set_index("sample_id")
        both = e.index.intersection(o.index)
        cols = [c for c in o.columns]
        e.loc[both, cols] = o.loc[both, cols].values
        e.loc[both, "source"] = "original"
        print(f"{len(both)} rows from the original history_features.csv, {len(e) - len(both)} rebuilt")
    e.index.name = "sample_id"
    e.reset_index().to_csv(EXTRA_FILE, index=False)
    print(f"-> {EXTRA_FILE} ({len(e)} rows)")
    return e


if __name__ == "__main__":
    from .config import TASK_FILES
    for task, (sf, _) in TASK_FILES.items():
        build(sf, history_path(task))
    if (DATA / "samples_mapmonth.csv").exists():
        build("samples_mapmonth.csv", history_path("mapmonth"))
    else:
        print("samples_mapmonth.csv not present: map-month history skipped")
    build_extra()
