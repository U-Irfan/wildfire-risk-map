"""Offline tests for wildfire/build_samples.py on small synthetic cases.

Run from code/:  python -m pytest -q tests/test_build_samples.py
"""
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pc_run"))
from wildfire import build_samples as B  # noqa: E402

gpd = pytest.importorskip("geopandas")
from shapely.geometry import box  # noqa: E402


# ---------------------------------------------------------------- helpers
def squares(n=6, size=0.05, lon0=-120.0, lat0=37.0):
    """n x n square blocks (lon/lat), housing density rising with i + j."""
    rows, geoms = [], []
    for i in range(n):
        for j in range(n):
            geoms.append(box(lon0 + i * size, lat0 + j * size, lon0 + (i + 1) * size, lat0 + (j + 1) * size))
            rows.append({"HUDEN2010": float(1 + 10 * (i + j)), "i": i, "j": j})
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=4326)


def synthetic_fires(wui, n=60, seed=1, year=2015):
    rng = np.random.default_rng(seed)
    pts = B.random_wui_points(wui, n, rng)
    dates = pd.to_datetime(f"{year}-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    return pd.DataFrame({"FOD_ID": np.arange(1, n + 1), "lat": pts[:, 0], "lon": pts[:, 1],
                         "date": dates, "fire_acres": 1.0})


# ---------------------------------------------------------------- matching
def test_matched_negatives_follow_original_rules():
    wui = squares()
    fires = synthetic_fires(wui)
    dens = B.fire_density(fires, wui, "HUDEN2010")
    burning = B.burn_set_round(fires.lat.values, fires.lon.values, fires.date.values)
    rows, edges = B.match_negatives(fires, dens, B.PolygonPlaces(wui, "HUDEN2010"), burning,
                                    np.random.default_rng(0), log_fn=lambda m: None)
    neg = pd.DataFrame(rows, columns=["lat", "lon", "date", "fire_acres", "label", "pair_id"])
    assert len(neg) == 2 * len(fires)
    assert (neg.groupby("pair_id").size() == 2).all()
    f = fires.set_index("FOD_ID").loc[neg.pair_id]
    gap = (neg.date.values - f.date.values).astype("timedelta64[D]").astype(int)
    assert np.abs(gap).max() <= 30
    assert (neg.date.dt.year.values == f.date.dt.year.values).all()
    for la, lo, d in zip(neg.lat, neg.lon, neg.date):
        assert (round(la, 1), round(lo, 1), d) not in burning
    nd = B.fire_density(neg, wui, "HUDEN2010")
    assert (np.digitize(nd, edges) == np.digitize(dens, edges)[neg.pair_id.values - 1]).all()


def test_assemble_ids_and_splits():
    pos = pd.DataFrame({"lat": [1.0, 2.0, 3.0], "lon": [1.0, 2.0, 3.0],
                        "date": pd.to_datetime(["2018-05-01", "2019-05-01", "2020-05-01"]),
                        "fire_acres": 1.0, "label": 1, "pair_id": [7, 8, 9]})
    s = B.assemble(pos, pos.iloc[:0], 10_000_000)
    assert s.sample_id.min() == 10_000_000 and s.sample_id.is_unique
    assert dict(zip(s.date.dt.year, s.split)) == {2018: "train", 2019: "val", 2020: "test"}


def test_decade_rule():
    assert [B.decade_for(y) for y in (2001, 2009, 2010, 2011, 2019, 2020)] == [2000, 2000, 2010, 2010,
                                                                               2010, 2020]


# ---------------------------------------------------------------- same-place controls
def test_xover_rule():
    fires = pd.DataFrame({"sample_id": [10, 11, 12], "lat": [39.75, 36.25, 35.0], "lon": [-120.0, -119.3, -118.0],
                          "date": pd.to_datetime(["2005-06-10", "2005-12-28", "2008-03-01"]),
                          "fire_acres": 2.0, "label": 1, "split": "train", "pair_id": [100, 101, 102]})
    other = pd.DataFrame({"lat": [39.78, 36.31, 35.05], "lon": [-119.95, -119.25, -117.95],
                          # blocks fire 100's -7 control (same floor box, 2 days off),
                          # NOT fire 101's controls (other box: floor(36.31/0.1)=363 vs 362),
                          # blocks fire 102's +7 control (3 days off)
                          "date": pd.to_datetime(["2005-06-01", "2006-01-04", "2008-03-11"])})
    allf = pd.concat([fires[["lat", "lon", "date"]], other], ignore_index=True)
    x, dropped = B.make_xover(fires, allf, 20_000_000)
    c = x[x.label == 0]
    got = {(p, (d - fires.set_index("pair_id").date[p]).days) for p, d in zip(c.pair_id, c.date)}
    assert got == {(100, 7), (101, -7), (101, 7), (102, -7)}
    assert dropped == 2
    assert c.sample_id.min() == 20_000_000 and x.sample_id.is_unique
    assert (c.split == "train").all()                    # keeps the fire's split across New Year
    assert (x[x.label == 1].sample_id.sort_values().values == [10, 11, 12]).all()
    # box key is floor(v / 0.1), float quirks included: 39.8 / 0.1 = 397.99999999999994 -> box 397
    # (floor(39.8 * 10) would give 398); this is what reproduces samples_xover.csv exactly
    assert B.box_floor([39.8])[0] == 397 and B.box_floor([39.85])[0] == 398


# ---------------------------------------------------------------- rolling history
def km_to_dlat(km):
    return km / B.EARTH_KM * 180 / np.pi


def test_rolling_history_window_counts_and_nearest():
    lat0, lon0 = 37.0, -120.0
    D = pd.Timestamp("2008-07-01")
    fires = pd.DataFrame({
        "lat": lat0 + km_to_dlat(np.array([0.5, 3.0, 8.0, 0.2, 0.3, 4.0, 30.0])),
        "lon": lon0,
        "date": pd.to_datetime(["2008-06-30",   # in window, 0.5 km
                                "1999-01-01",   # in window, 3 km
                                "1998-07-01",   # exactly D - 10 y: in window, 8 km
                                "2008-07-01",   # the sample day itself: excluded
                                "1998-06-30",   # one day too old: excluded
                                "2009-01-01",   # future: excluded
                                "2005-01-01"])})  # in window but beyond 10 km
    s = pd.DataFrame({"sample_id": [1, 2, 3], "lat": [lat0, lat0, lat0 + km_to_dlat(60)],
                      "lon": [lon0, lon0, lon0], "date": [D, pd.Timestamp("1993-03-01"), D]})
    h = B.rolling_history(s, fires).set_index("sample_id")
    assert (h.loc[1, ["hist_n_1km", "hist_n_5km", "hist_n_10km"]].tolist()) == [1, 2, 3]
    assert abs(h.loc[1, "hist_nearest_km"] - 0.5) < 1e-3
    assert abs(h.loc[1, "window_years"] - 10.0) < 0.01
    # 1993 sample: no fire before it -> counts 0, nearest NaN, window truncated to FOD start
    assert h.loc[2, "hist_n_10km"] == 0 and np.isnan(h.loc[2, "hist_nearest_km"])
    assert abs(h.loc[2, "window_years"] - (pd.Timestamp("1993-03-01") - pd.Timestamp("1992-01-01")).days
               / 365.25) < 1e-3
    # sample 60 km north: nothing within 10 km, nearest (fallback search) = the 30 km fire
    assert h.loc[3, "hist_n_10km"] == 0 and abs(h.loc[3, "hist_nearest_km"] - 30.0) < 1e-2
    t = B.history_columns(h.reset_index())
    assert np.isclose(t.set_index("sample_id").loc[1, "past_fires_5km"], np.log1p(2))


def test_rolling_history_same_place_controls_do_not_see_their_own_fire():
    """F5 regression: a d+7 same-place control must not count its own case fire
    (7 days earlier, 0 m away) as a past fire. Controls take the history at the
    case date, so a fire and its own controls share one history."""
    lat0, lon0 = 37.0, -120.0
    case = pd.DataFrame({"sample_id": [10, 11], "lat": [lat0, lat0 + 0.5], "lon": [lon0, lon0],
                         "date": pd.to_datetime(["2008-07-01", "2008-08-15"]), "fire_acres": 1.0,
                         "label": 1, "split": "train", "pair_id": [100, 101]})
    older = pd.DataFrame({"lat": [lat0 + km_to_dlat(2.0)], "lon": [lon0],
                          "date": pd.to_datetime(["2003-01-01"])})          # 2 km from case 10
    week = pd.DataFrame({"lat": [lat0 + km_to_dlat(0.3)], "lon": [lon0],
                         "date": pd.to_datetime(["2008-07-04"])})           # between case and d+7
    allf = pd.concat([case[["lat", "lon", "date"]], older, week], ignore_index=True)
    # make_xover with only the case fires as blockers (the 'week' fire would drop
    # the d+7 control; here we want the control kept to test the history)
    x, _ = B.make_xover(case, case[["lat", "lon", "date"]], 20_000_000)
    ref = B.case_reference_dates(x)
    fire_date = x.pair_id.map(case.set_index("pair_id").date)
    assert (ref.values == fire_date.values).all()          # every row's window ends at its case date
    h = B.rolling_history(x.assign(hist_ref_date=ref), allf).set_index("sample_id")
    x = x.set_index("sample_id")
    for pid in (100, 101):
        rows = x.index[x.pair_id == pid]
        sub = h.loc[rows, ["hist_n_1km", "hist_n_5km", "hist_n_10km", "hist_nearest_km"]]
        assert len(rows) == 3
        assert (sub.nunique(dropna=False) == 1).all()       # identical within the pair
    near = h.loc[x.index[x.pair_id == 100], "hist_nearest_km"]
    assert np.allclose(near, 2.0, atol=1e-3)               # the 2003 fire, not the case (0 m) or week fire
    assert (h.loc[x.index[x.pair_id == 100], "hist_n_1km"] == 0).all()
    # the old behaviour (own date) would leak: d+7 control sees its case fire at 0 m
    old = B.rolling_history(x.reset_index(), allf).set_index("sample_id")
    d7 = x.index[(x.pair_id == 100) & (x.label == 0) & (x.date > pd.Timestamp("2008-07-01"))]
    assert old.loc[d7, "hist_nearest_km"].iloc[0] < 1e-6
    # samples_all-style rows (no-fire PLACES elsewhere) keep their own date
    s = pd.DataFrame({"lat": [lat0, lat0 + 1.0], "lon": [lon0, lon0 + 1.0],
                      "date": pd.to_datetime(["2008-07-01", "2008-07-20"]), "label": [1, 0], "pair_id": [7, 7]})
    assert (B.case_reference_dates(s).values == s.date.values).all()


# ---------------------------------------------------------------- season cells
def test_assign_cells_cap():
    cells = pd.DataFrame({"lat": [37.0, 38.0], "lon": [-120.0, -120.0]})
    fires = pd.DataFrame({"lat": [37.0 + km_to_dlat(2), 38.0 + km_to_dlat(7)], "lon": [-120.0, -120.0]})
    f = B.assign_cells(cells, fires, max_km=6)
    assert f.cell.tolist() == [0, -1]


# ---------------------------------------------------------------- western-states input path
def test_west_from_export_blocks_format(tmp_path):
    """export_blocks.py on a synthetic block layer + FOD, then build_west on its outputs."""
    eb = pytest.importorskip("export_blocks")
    from pyproj import Transformer
    import test_export_blocks as teb
    tmp = str(tmp_path)
    p = os.path.join(tmp, "wui_blocks.gpkg")
    teb.make_blocks("v4").to_crs(4326).to_file(p, layer="blocks", driver="GPKG")
    # many fires on NV blocks that are WUI in their decade, 2005-2020
    tri = Transformer.from_crs(5070, 4326, always_xy=True)
    x0, y0 = teb.site_origin("NV")
    rng = np.random.default_rng(3)
    recs, fid = [], 1
    while len(recs) < 240:
        i, j = rng.integers(0, teb.N, 2)
        year = int(rng.integers(2005, 2021))
        dec = B.decade_for(year)
        if teb.wui_code(i, j, dec) not in (1, 2):
            continue
        lon, lat = tri.transform(x0 + (i + rng.uniform(0.1, 0.9)) * teb.SIDE,
                                 y0 + (j + rng.uniform(0.1, 0.9)) * teb.SIDE)
        recs.append((fid, fid, lat, lon, "%d/%d/%d" % (rng.integers(1, 13), rng.integers(1, 29), year), year,
                     0.5, "NV", "Natural", "Natural", "x"))
        fid += 1
    con = sqlite3.connect(os.path.join(tmp, "fod.sqlite"))
    con.execute("CREATE TABLE Fires (OBJECTID INTEGER, FOD_ID int, LATITUDE float, LONGITUDE float, "
                "DISCOVERY_DATE text, FIRE_YEAR int, FIRE_SIZE float, STATE text, NWCG_GENERAL_CAUSE text, "
                "NWCG_CAUSE_CLASSIFICATION text, OTHER text)")
    con.executemany("INSERT INTO Fires VALUES (?,?,?,?,?,?,?,?,?,?,?)", recs)
    con.commit()
    con.close()
    out = os.path.join(tmp, "out")
    assert eb.main(["--wui", p, "--fod", os.path.join(tmp, "fod.sqlite"), "--out-dir", out,
                    "--states", "NV"]) == 0
    nd = tmp_path / "new"
    nd.mkdir()
    B.build_west(Path(out) / "blocks_west.csv.gz", Path(out) / "fires_in_wui_west.csv", nd, ["NV"])
    s = pd.read_csv(nd / "new_samples_west.csv", parse_dates=["date"])
    x = pd.read_csv(nd / "new_samples_westxover.csv", parse_dates=["date"])
    b = pd.read_csv(nd / "block_features_west.csv", dtype={"blk_id": str})
    assert list(s.columns) == B.COLS
    assert s.label.sum() == 240 and len(s) == 720
    assert s.sample_id.min() == 40_000_000 and s.sample_id.is_unique
    assert set(s.split) == {"train", "val", "test"}
    assert (s[s.date.dt.year == 2019].split == "val").all()
    neg, pos = s[s.label == 0], s[s.label == 1].set_index("pair_id")
    assert ((neg.date.values - pos.date.loc[neg.pair_id].values).astype("timedelta64[D]").astype(int)
            .__abs__().max()) <= 30
    assert (neg.date.dt.year.values == pos.date.loc[neg.pair_id].dt.year.values).all()
    # every sample has its block's inputs, from the decade matching its year
    assert set(b.sample_id) == set(s.sample_id) | set(x.sample_id)
    assert b.blk_huden.notna().all() and b.blk_area_km2.round(6).eq(4.0).all()
    bb = b.set_index("sample_id")
    blocks = pd.read_csv(Path(out) / "blocks_west.csv.gz", dtype={"block_id": str}).set_index("block_id")
    for sid, d in zip(s.sample_id, s.date):
        r = bb.loc[sid]
        dec = B.decade_for(d.year)
        assert r.wui_decade == dec
        assert blocks.loc[r.blk_id, f"is_wui_{dec}"] == 1            # place is WUI in its decade
        assert r.blk_huden == blocks.loc[r.blk_id, f"huden_{dec}"]
    # no-fire place is in the same density band as its fire (bands are per decade)
    s["dec"] = s.date.dt.year.map(B.decade_for)
    s = s.merge(b[["sample_id", "blk_huden"]], on="sample_id")
    for dec, g in s.groupby("dec"):
        f = g[g.label == 1].set_index("pair_id")
        edges = np.quantile(f.blk_huden, np.linspace(0.1, 0.9, 9))
        n = g[g.label == 0]
        assert (np.digitize(n.blk_huden, edges) == np.digitize(f.blk_huden.loc[n.pair_id], edges)).all()
    assert x.sample_id[x.label == 0].min() == 50_000_000
    assert set(x[x.label == 1].sample_id) == set(pos.sample_id)
