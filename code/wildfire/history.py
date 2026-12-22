"""Fire-history inputs from FPA FOD (Short 2022), using 1992-2011 fires only.

Every sample is dated 2012 or later, so fires from 1992-2011 can never
include the sample's own fire or any later one (no leakage).

For each sample point: number of past fires within 1, 5 and 10 km and the
distance in km to the nearest past fire (BallTree, haversine metric).

Run:  python -m wildfire.history   (writes cache/history_<task>.csv)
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


if __name__ == "__main__":
    from .config import TASK_FILES
    for task, (sf, _) in TASK_FILES.items():
        build(sf, history_path(task))
    if (DATA / "samples_mapmonth.csv").exists():
        build("samples_mapmonth.csv", history_path("mapmonth"))
    else:
        print("samples_mapmonth.csv not present: map-month history skipped")
