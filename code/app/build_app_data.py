"""Build the data for the web app (index.html, v2) and inline it into the page.

Reads (all from $WILDFIRE_WORK):
  results/map_oct2019_predictions_rf.csv.gz   random forest map model (E17b)
  results/map_oct2019_predictions.csv.gz      LightGBM, the 2019 sample-level winner (E16/E17)
  results/map_oct2019_shap_top5_rf.csv.gz     top-5 input groups per cell-day, RF (E19); if it is not
                                              there yet, the finished chunks in cache/shap_rf/ are used
  results/map_oct2019_shap_top5.csv.gz        top-5 input groups per cell-day, LightGBM (E18)
  results/map_oct2019.json                    map metrics and risk-level rates (E17, E17b)
  cache/raw_mapmonth.pkl (wildfire.data.load_map)  raw inputs of the October 2019 cell-days
  data/fires_wui.csv                          fire starts (rings), assigned to the nearest cell as in E10
  the first app (git history of index.html)   ranks of the three prototype models, if the cells match

Optional extra days (weekly 2019 season, June-November without October):
  results/map_season2019_weekly_predictions_{rf,lgb}.csv.gz   same layout as the October files;
  written by `--score-season` from data/extra/features60_[new_]season2019_weekly.csv,
  static_[new_]season2019_weekly.csv and data/new/new_samples_season2019_weekly.csv
  when those exist. Their weather comes from the features60 file; LightGBM explanations are
  added (pred_contrib is fast); RF explanations only if a matching shap file exists.

Encoding (short keys, base64 typed arrays, row = day index * n_cells + cell):
  rank  uint8 0-99 per-day rank         p     uint16, log10(p) mapped from [-6, 0] to 0..65535
  g     uint8 x5 group ids (255 = none) c     int16 x5 contributions / scale
  wx    uint8 / uint16 weather per cell-day (255 / 65535 = no data)
  fc    uint8 observed fire starts per cell-day

python code/app/build_app_data.py [--html index.html] [--score-season]
  -> results/app_data_v2.json; with --html, code/app/page.html (the page without data) is
     written to that path with the data inlined
"""
import argparse
import base64
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "experiments"))

from wildfire.calibration import prior_correct  # noqa: E402
from wildfire.config import CACHE, DATA, ERA5, RESULTS  # noqa: E402

REPO = CODE.parent
OUT = RESULTS / "app_data_v2.json"
V1_CACHE = CACHE / "app_v1_ranks.json"
V1_COMMIT = "dc9a633"
GROUPS = ["fire history", "WUI block", "temperature", "humidity", "rain", "wind", "soil moisture", "vegetation",
          "terrain", "population"]
LEVELS = [("Low", 0.0, 0.5), ("Moderate", 0.5, 1.5), ("High", 1.5, 3.0), ("Very high", 3.0, np.inf)]
LEVEL_KEYS = ["Low (<0.5x)", "Moderate (0.5-1.5x)", "High (1.5-3x)", "Very high (>=3x)"]
P_LO, P_HI = -6.0, 0.0
EXTRA = DATA / "extra"


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def enc_p(p):
    q = np.round((np.log10(np.clip(p, 10 ** P_LO, 1.0)) - P_LO) / (P_HI - P_LO) * 65535)
    return q.astype(np.uint16)


def dec_p(q):
    return 10 ** (q.astype(np.float64) / 65535 * (P_HI - P_LO) + P_LO)


def level_idx(p, pi):
    r = np.asarray(p) / pi
    return np.select([r < 0.5, r < 1.5, r < 3.0], [0, 1, 2], 3).astype(np.uint8)


def enc_p_safe(p, pi):
    """Quantised p whose decoded value keeps the same risk level as p (nudges
    the rare rows that a rounding step would move across a level boundary)."""
    q = enc_p(p)
    want = level_idx(p, pi)
    for _ in range(3):
        bad = np.where(level_idx(dec_p(q), pi) != want)[0]
        if not len(bad):
            break
        up = level_idx(dec_p(q[bad]), pi) < want[bad]
        q[bad] = np.where(up, q[bad] + 1, q[bad] - 1)
    assert (level_idx(dec_p(q), pi) == want).all()
    return q


# ------------------------------------------------------------------ inputs
def load_preds(f):
    d = pd.read_csv(f)
    return d.sort_values(["date", "cell"]).reset_index(drop=True)


def cells_of(pr):
    c = pr.drop_duplicates("cell").sort_values("cell")
    assert (c.cell.values == np.arange(len(c))).all()
    return c[["cell", "lat", "lon"]].reset_index(drop=True)


def shap_table(f, order_ids, partial_dir=None, groups_all=None):
    """(g uint8 (N,5), c float (N,5)) aligned to order_ids; rows without an
    explanation get group 255."""
    N = len(order_ids)
    g = np.full((N, 5), 255, np.uint8)
    c = np.zeros((N, 5), np.float64)
    if f.exists():
        s = pd.read_csv(f)
    elif partial_dir is not None and partial_dir.exists():
        s = partial_rf_shap(partial_dir)
        if s is None:
            return g, c, 0, None
    else:
        return g, c, 0, None
    bcol = "base_value" if "base_value" in s else "base_logodds"
    base = float(s[bcol].iloc[0]) if len(s) else None
    pos = pd.Series(np.arange(N), index=order_ids)
    s = s[s.sample_id.isin(pos.index)]
    idx = pos.loc[s.sample_id].values
    for r in range(5):
        g[idx, r] = s[f"group{r + 1}"].map({k: i for i, k in enumerate(GROUPS)}).values.astype(np.uint8)
        c[idx, r] = s[f"contrib{r + 1}"].values
    return g, c, len(s), base


def partial_rf_shap(d):
    """Top-5 table from the finished E19 chunks (while E19 is still running)."""
    from e18_map_shap import group_of
    from e19_map_shap_rf import CHUNK, arrays
    files = sorted(d.glob("chunk_*.npz"))
    files = [f for f in files if ".tmp" not in f.name]
    if not files:
        return None
    _, M = arrays()
    groups = sorted(set(group_of(x) for x in M.flat_cols))
    rows = []
    for f in files:
        st = int(f.stem.split("_")[1])
        G = np.load(f)["G"]
        sid = M.meta.sample_id.values[st:st + len(G)]
        order = np.argsort(-np.abs(G), 1)[:, :5]
        df = pd.DataFrame({"sample_id": sid, "base_value": float(np.load(f)["base"])})
        for r in range(5):
            df[f"group{r + 1}"] = np.array(groups)[order[:, r]]
            df[f"contrib{r + 1}"] = G[np.arange(len(G)), order[:, r]]
        rows.append(df)
    print(f"RF explanations: {len(files)} finished chunks (partial)", flush=True)
    return pd.concat(rows)


def weather(frame):
    """Per cell-day weather summary from the 10 days before (ERA5-Land, raw units)."""
    d9 = lambda b: frame[f"{b}_d9"].to_numpy(float)  # noqa: E731  day before
    tx = d9("temperature_2m_max") - 273.15
    td = d9("dewpoint_temperature_2m") - 273.15
    rh = 100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * tx / (243.04 + tx))  # at the day's max temp
    rain = np.stack([frame[f"total_precipitation_sum_d{i}"].to_numpy(float) for i in range(10)], 1) * 1000
    rn = rain.sum(1)
    rn[~np.isfinite(rain).all(1)] = np.nan
    dry = (rain < 1.0).sum(1).astype(float)
    dry[~np.isfinite(rain).all(1)] = np.nan
    ws = np.hypot(d9("u_component_of_wind_10m"), d9("v_component_of_wind_10m"))
    sm = d9("volumetric_soil_water_layer_1") * 100

    def u8(x, off=0.0, mul=1.0, hi=254):
        o = np.full(len(x), 255, np.uint8)
        ok = np.isfinite(x)
        o[ok] = np.clip(np.round((x[ok] + off) * mul), 0, hi).astype(np.uint8)
        return o
    rn16 = np.full(len(rn), 65535, np.uint16)
    ok = np.isfinite(rn)
    rn16[ok] = np.clip(np.round(rn[ok] * 10), 0, 65534).astype(np.uint16)
    return {"tx": u8(tx, 60), "rh": u8(np.clip(rh, 0, 100)), "rn": rn16, "dr": u8(dry),
            "ws": u8(ws, 0, 10), "sm": u8(sm, 0, 2)}


def statics(frame_day, cells):
    """Per-cell fixed inputs (the same on every day), back-transformed to real units."""
    f = frame_day.set_index("cell").reindex(cells.cell)
    e = lambda c: np.expm1(f[c].to_numpy(float))  # noqa: E731  stored as log1p
    wui = np.where(f.wui_interface.values > 0.5, 2, np.where(f.wui_intermix.values > 0.5, 1, 0))
    return {"hd": np.round(e("housing_density"), 1).tolist(),          # housing units per km2 (SILVIS block)
            "ar": np.round(e("block_area"), 2).tolist(),               # block area km2
            "veg": np.round(f.vegetation_pc.values).astype(int).tolist(),  # wildland vegetation % of block
            "wui": wui.astype(int).tolist(),                           # 1 intermix, 2 interface
            "el": np.round(f.elevation.values).astype(int).tolist(),
            "sl": np.round(f.slope.values, 1).tolist(),
            "pop": np.round(f.population_density.values).astype(int).tolist(),
            "f1": np.round(e("past_fires_1km")).astype(int).tolist(),
            "f5": np.round(e("past_fires_5km")).astype(int).tolist(),
            "f10": np.round(e("past_fires_10km")).astype(int).tolist(),
            "nr": np.round(e("nearest_past_fire_km"), 2).tolist()}


def fire_points(cells, days):
    from sklearn.neighbors import BallTree
    f = pd.read_csv(DATA / "fires_wui.csv", parse_dates=["date"])
    extra = DATA / "new" / "season2019_fires.csv"
    if extra.exists():
        f = pd.concat([f, pd.read_csv(extra, parse_dates=["date"])[f.columns]]).drop_duplicates("FOD_ID")
    ds = f.date.dt.strftime("%Y-%m-%d")
    f = f[ds.isin(days)].copy()
    tree = BallTree(np.radians(cells[["lat", "lon"]].values), metric="haversine")
    d, idx = tree.query(np.radians(f[["lat", "lon"]].values), k=1)
    f["cell"] = idx[:, 0]
    f["km"] = d[:, 0] * 6371.0088
    f = f[f.km <= 6.0]   # E10 rule: nearest cell, all October 2019 WUI fires are within 5.76 km
    di = {d_: i for i, d_ in enumerate(days)}
    return [[di[x.date.strftime("%Y-%m-%d")], round(x.lat, 4), round(x.lon, 4), round(float(x.fire_acres), 2),
             int(x.cell)] for x in f.sort_values("date").itertuples()]


def v1_ranks(cells, n_days):
    """Ranks of the three prototype models (first app), re-ordered to the new
    cells (matched by coordinates). None if they cannot be matched exactly."""
    if not V1_CACHE.exists():
        try:
            s = subprocess.run(["git", "-C", str(REPO), "show", f"{V1_COMMIT}:index.html"], capture_output=True,
                               text=True, check=True).stdout
        except Exception as e:  # noqa: BLE001
            print("no v1 page:", e)
            return None
        j = json.loads(re.search(r'<script type="application/json" id="appdata">(.*?)</script>', s, re.S).group(1))
        V1_CACHE.write_text(json.dumps({"lat": j["lat"], "lon": j["lon"], "days": j["days"], "risk": j["risk"]}))
    j = json.loads(V1_CACHE.read_text())
    from sklearn.neighbors import BallTree
    tree = BallTree(np.radians(np.c_[j["lat"], j["lon"]]), metric="haversine")
    d, idx = tree.query(np.radians(cells[["lat", "lon"]].values), k=1)
    km = d[:, 0] * 6371.0088
    if km.max() > 0.05 or len(set(idx[:, 0])) != len(cells) or len(j["days"]) != n_days:
        print(f"v1 cells do not match (max {km.max():.3f} km); prototype models dropped")
        return None
    out = {}
    for k in ("both", "hist", "cond"):
        r = np.asarray(j["risk"][k], np.int16)[:, idx[:, 0]]   # (days, cells), -1 = missing
        out[k] = r
    return out


def metrics_block(mo):
    c = mo["capture"]
    return {"auroc": round(mo["AUROC_cellday"], 4), "auprc": round(mo["AUPRC_cellday"], 5),
            "chance": round(mo["chance"], 5), "t10": round(c["top10_per_day"], 4), "t20": round(c["top20_per_day"], 4),
            "exp": round(mo["expected_fires"], 1), "obs": mo["observed_fire_celldays"], "obsf": mo["observed_fires"]}


def levels_block(mo):
    return [{"name": n, "lo": lo, "hi": (None if not np.isfinite(hi) else hi),
             "x": round(mo["levels"][k]["observed_rate_vs_average"], 2),
             "share": round(mo["levels"][k]["share_celldays"], 4),
             "nf": mo["levels"][k]["observed_fire_celldays"]} for (n, lo, hi), k in zip(LEVELS, LEVEL_KEYS)]


def top_end(pr, thr=0.02):
    """Calibration check at the top end (October rows): mean prior-corrected
    estimate vs observed fire share among cell-days with an estimate >= thr."""
    o = pr[pr.date.str.startswith("2019-10")]
    s = o[o.p_fire >= thr]
    return {"thr": thr, "n": int(len(s)), "pred": round(float(s.p_fire.mean()), 4) if len(s) else None,
            "obs": round(float(s.fire.mean()), 4) if len(s) else None,
            "avg19": round(float(o.fire.mean()), 6)}


def model_block(pr, pi, g, c, unit, base, n_expl):
    sc = float(np.abs(c).max()) / 32767 if np.abs(c).max() > 0 else 1.0
    ci = np.round(c / sc).astype(np.int16)
    abs1 = np.abs(c[:, 0][g[:, 0] != 255])
    return {"rank": b64(pr.day_rank.values.astype(np.uint8)), "p": b64(enc_p_safe(pr.p_fire.values, pi)),
            "g": b64(g), "c": b64(ci), "cs": sc, "cu": unit, "base": base, "nexpl": int(n_expl),
            "cmax": float(np.quantile(abs1, 0.99)) if len(abs1) else 1.0}


# ------------------------------------------------------------------ optional: weekly 2019 season
def season_files():
    for pre in ("new_", ""):
        f60 = EXTRA / f"features60_{pre}season2019_weekly.csv"
        if f60.exists():
            return f60, EXTRA / f"static_{pre}season2019_weekly.csv"
    return None, None


def score_season(samples=None, f60=None, fst=None, prefix="map_season2019_weekly"):
    """Score the weekly 2019 season cell-days with the saved map models (same
    inputs, training statistics and trees as October). Writes
    results/map_season2019_weekly_predictions_{rf,lgb}.csv.gz and LightGBM
    top-5 explanations. Needs the features60 (and static) pull for
    new_samples_season2019_weekly.csv."""
    if f60 is None:
        f60, fst = season_files()
    if f60 is None:
        print("no weekly season features yet (data/extra/features60_*season2019_weekly.csv): skipped")
        return False
    samples = samples or DATA / "new" / "new_samples_season2019_weekly.csv"
    import joblib
    import lightgbm as lgb
    from wildfire import longhist
    from wildfire.data import load_map
    from e17_map_oct2019 import day_rank, level_of, map_arrays
    from e18_map_shap import group_of
    from e19_map_shap_rf import CFG as RF_CFG
    pi = json.loads((RESULTS / "map_oct2019.json").read_text())["pi"]
    s = pd.read_csv(samples)
    mm = load_map()
    cells = mm.drop_duplicates(["lat", "lon"])[["lat", "lon"]].reset_index(drop=True)
    cells["cell"] = np.arange(len(cells))
    s = s.merge(cells, on=["lat", "lon"], how="left", validate="m:1")
    per_cell = mm.drop_duplicates(["lat", "lon"]).merge(cells, on=["lat", "lon"])
    keep = ["cell", "elevation", "slope", "aspect", "aspect_sin", "aspect_cos", "population_density", "landcover",
            "housing_density", "block_area", "vegetation_pc", "past_fires_1km", "past_fires_5km", "past_fires_10km",
            "nearest_past_fire_km", "wui_intermix", "wui_interface", "NDVI", "EVI"]
    fr = s.merge(per_cell[keep], on="cell", how="left")
    if fst is not None and Path(fst).exists():   # date-specific NDVI / EVI (MOD13A1) and the static inputs of the pull
        st = pd.read_csv(fst).set_index("sample_id")
        for col in ("NDVI", "EVI", "elevation", "slope", "population_density"):
            if col in st:
                fr[col] = st[col].reindex(fr.sample_id).values
        if "aspect" in st:
            fr["aspect"] = st["aspect"].reindex(fr.sample_id).values
            a = np.deg2rad(fr.aspect.to_numpy(float))
            fr["aspect_sin"], fr["aspect_cos"] = np.sin(a), np.cos(a)
    else:
        print("WARNING: no static file for the weekly season; NDVI/EVI are the cell's October 1 values")
    fr["date"] = pd.to_datetime(fr.date)
    fr["year"] = fr.date.dt.year
    fr["pair_year"] = fr.year
    fr = fr.sort_values(["date", "cell"]).reset_index(drop=True)   # app row order: (day, cell)
    h = pd.read_csv(f60).set_index("sample_id").reindex(fr.sample_id)
    cols60 = [f"{b}_d{i}" for i in range(longhist.N60) for b in ERA5]
    X = h[cols60].to_numpy(np.float32).reshape(len(fr), longhist.N60, len(ERA5))
    zeros = np.zeros((len(fr), len(ERA5)), np.float32)
    orig_frame, orig_long = longhist._frame, longhist.load_long
    longhist._frame = lambda k: fr if k == "season_weekly" else orig_frame(k)
    longhist.load_long = lambda k: (X, zeros, zeros) if k == "season_weekly" else orig_long(k)

    def arrays_for(c):
        from wildfire.data import fixed_inputs
        A, _ = map_arrays(c, "where_hist")
        rep = "summary" if c["inputs"]["weather_representation"] == "summary" else "seq"
        S = longhist.build("season_weekly", None, c["history_length_days"], c["channels"], rep, fixed_inputs(True),
                           stats=A.stats)
        S.flat_cols = A.flat_cols
        return S
    lab = s.set_index("sample_id").reindex(fr.sample_id)
    base = pd.DataFrame({"sample_id": fr.sample_id.values, "cell": fr.cell.values, "lat": fr.lat.round(5).values,
                         "lon": fr.lon.round(5).values, "date": fr.date.dt.strftime("%Y-%m-%d").values,
                         "fire": lab.label.values.astype(int)})
    sfp = DATA / "new" / "season2019_fires.csv"
    nf = pd.read_csv(sfp).groupby(["cell", "date"]).size() if sfp.exists() else pd.Series(dtype=int)
    base["n_fires"] = [int(nf.get((c_, d_), 0)) for c_, d_ in zip(base.cell, base.date)]
    m = base.assign(date=pd.to_datetime(base.date))
    S = arrays_for(RF_CFG)
    rf = joblib.load(CACHE / "map_rf_where_hist.joblib")
    p = rf.predict_proba(S.flat)[:, 1]
    pc = prior_correct(p, pi)
    base.assign(score=np.round(p, 6), p_fire=np.round(pc, 7), risk_level=level_of(pc / pi),
                day_rank=day_rank(m, p)).to_csv(RESULTS / f"{prefix}_predictions_rf.csv.gz",
                                                index=False, compression="gzip")
    c = json.loads((RESULTS / "model_choice.json").read_text())["where_hist"]
    S = arrays_for(c)
    bst = lgb.Booster(model_file=str(CACHE / "map_lgb_where_hist.txt"))
    p = bst.predict(S.flat)
    pc = prior_correct(p, pi)
    base.assign(score=np.round(p, 6), p_fire=np.round(pc, 7), risk_level=level_of(pc / pi),
                day_rank=day_rank(m, p)).to_csv(RESULTS / f"{prefix}_predictions_lgb.csv.gz",
                                                index=False, compression="gzip")
    cb = bst.predict(S.flat, pred_contrib=True)
    groups = sorted(set(group_of(x) for x in S.flat_cols))
    gi = np.array([groups.index(group_of(x)) for x in S.flat_cols])
    G = np.stack([cb[:, :-1][:, gi == j].sum(1) for j in range(len(groups))], 1)
    order = np.argsort(-np.abs(G), 1)[:, :5]
    df = pd.DataFrame({"sample_id": base.sample_id, "date": base.date, "base_logodds": np.round(cb[:, -1], 4),
                       "logodds": np.round(cb.sum(1), 4)})
    for r in range(5):
        df[f"group{r + 1}"] = np.array(groups)[order[:, r]]
        df[f"contrib{r + 1}"] = np.round(G[np.arange(len(G)), order[:, r]], 4)
    df.to_csv(RESULTS / f"{prefix}_shap_top5.csv.gz", index=False, compression="gzip")
    longhist._frame, longhist.load_long = orig_frame, orig_long
    print(f"season weekly scored: {len(base)} cell-days, {base.date.nunique()} days")
    return True


def selftest_season():
    """The season path, fed with the October 2019 inputs (samples_mapmonth, features60_mapmonth and the
    static columns of features_mapmonth), must reproduce the October predictions of both map models."""
    tmp = CACHE / "selftest_static_mapmonth.csv"
    if not tmp.exists():
        pd.read_csv(DATA / "features_mapmonth.csv", usecols=["sample_id", "NDVI", "EVI", "elevation", "slope", "aspect",
                                                             "population_density"]).to_csv(tmp, index=False)
    score_season(DATA / "samples_mapmonth.csv", EXTRA / "features60_mapmonth.csv", tmp, prefix="selftest_oct")
    for a, b in (("rf", "map_oct2019_predictions_rf"), ("lgb", "map_oct2019_predictions")):
        x = load_preds(RESULTS / f"selftest_oct_predictions_{a}.csv.gz")
        y = load_preds(RESULTS / f"{b}.csv.gz")
        assert (x.sample_id.values == y.sample_id.values).all()
        d = float(np.abs(x.score.values - y.score.values).max())
        r = int((x.day_rank.values != y.day_rank.values).sum())
        print(f"self-test {a}: max |score diff| {d:.2e}, rank differences {r}")
        assert d < 1e-5 and r == 0, "season scorer does not reproduce October"
    print("season scorer self-test passed")


def season_weather(pr):
    f60, _ = season_files()
    h = pd.read_csv(f60, usecols=["sample_id"] + [f"{b}_d{i}" for i in range(50, 60) for b in ERA5])
    h = h.set_index("sample_id").reindex(pr.sample_id)
    h.columns = [re.sub(r"_d(\d+)$", lambda m_: f"_d{int(m_.group(1)) - 50}", c) for c in h.columns]
    return h.reset_index(drop=True)


# ------------------------------------------------------------------ main
def build(include_season=True):
    from wildfire.data import load_map
    jm = json.loads((RESULTS / "map_oct2019.json").read_text())
    pi = jm["pi"]
    rf = load_preds(RESULTS / "map_oct2019_predictions_rf.csv.gz")
    lg = load_preds(RESULTS / "map_oct2019_predictions.csv.gz")
    assert (rf.sample_id.values == lg.sample_id.values).all() and (rf.fire.values == lg.fire.values).all()
    cells = cells_of(rf)
    n = len(cells)
    mm = load_map()
    mm["date_s"] = mm.date.dt.strftime("%Y-%m-%d")
    raw = mm.set_index("sample_id").reindex(rf.sample_id).reset_index()
    raw["cell"] = rf.cell.values
    wx_parts = [weather(raw)]
    st = statics(raw[raw.date_s == rf.date.iloc[0]], cells)
    days = sorted(rf.date.unique())
    parts_rf, parts_lg = [rf], [lg]
    g_rf, c_rf, n_rf, base_rf = shap_table(RESULTS / "map_oct2019_shap_top5_rf.csv.gz", rf.sample_id.values,
                                  partial_dir=CACHE / "shap_rf")
    g_lg, c_lg, n_lg, base_lg = shap_table(RESULTS / "map_oct2019_shap_top5.csv.gz", lg.sample_id.values)
    gs_rf, cs_rf, gs_lg, cs_lg = [g_rf], [c_rf], [g_lg], [c_lg]
    season = None
    fs = RESULTS / "map_season2019_weekly_predictions_rf.csv.gz"
    if include_season and fs.exists() and season_files()[0] is not None:
        srf = load_preds(fs)
        slg = load_preds(RESULTS / "map_season2019_weekly_predictions_lgb.csv.gz")
        assert (srf.sample_id.values == slg.sample_id.values).all()
        # every season day must hold all n cells in the same order
        assert len(srf) % n == 0 and (srf.cell.values.reshape(-1, n) == np.arange(n)).all()
        wx_parts.append(weather(season_weather(srf)))
        a, b_, k1, _ = shap_table(RESULTS / "map_season2019_weekly_shap_top5_rf.csv.gz", srf.sample_id.values)
        gs_rf.append(a); cs_rf.append(b_)
        a, b_, k2, _ = shap_table(RESULTS / "map_season2019_weekly_shap_top5.csv.gz", slg.sample_id.values)
        gs_lg.append(a); cs_lg.append(b_)
        n_rf += k1; n_lg += k2
        parts_rf.append(srf); parts_lg.append(slg)
        season = sorted(srf.date.unique())
        days = days + season
    # rows ordered by (day, cell) with October first, then season days (the app sorts days by date)
    RF, LG = pd.concat(parts_rf, ignore_index=True), pd.concat(parts_lg, ignore_index=True)
    wx = {k: np.concatenate([w[k] for w in wx_parts]) for k in wx_parts[0]}
    G_rf, C_rf = np.vstack(gs_rf), np.vstack(cs_rf)
    G_lg, C_lg = np.vstack(gs_lg), np.vstack(cs_lg)
    nd = len(days)
    assert len(RF) == nd * n
    fc = np.clip(RF.n_fires.values, 0, 255).astype(np.uint8)
    # per-day weather summary over all cells (for the day card)
    wxd = []
    for d in range(nd):
        sl = slice(d * n, (d + 1) * n)
        def mean_of(k, off=0.0, div=1.0, miss=255):
            v = wx[k][sl].astype(float)
            v = v[wx[k][sl] != miss]
            return round(float(v.mean() / div - off), 1) if len(v) else None
        rn = wx["rn"][sl]
        wxd.append({"tx": mean_of("tx", 60), "rh": mean_of("rh"), "rn": mean_of("rn", 0, 10, 65535),
                    "ws": mean_of("ws", 0, 10), "sm": mean_of("sm", 0, 2),
                    "wet": round(float((rn[rn != 65535] >= 10).mean()), 3)})
    models = {
        "rf": {"name": "Random forest", "tag": "map model", "kind": "prob",
               "about": "Random forest (300 trees, depth 15) on 10-day weather summaries, fire history and WUI "
                        "block inputs. Chosen for the map because it ranks October 2019 cells best.",
               "met": {**metrics_block(jm["models"]["RF_best_v3"]), "top": top_end(rf)}, "lv": levels_block(jm["models"]["RF_best_v3"]),
               **model_block(RF, pi, G_rf, C_rf, "prob", base_rf, n_rf)},
        "lgb": {"name": "LightGBM", "tag": "sample-level winner", "kind": "prob",
                "about": "LightGBM on 30-day weather summaries, fire history and WUI block inputs. Best on the "
                         "matched 2019 samples (AUPRC 0.659), but ranks the real October 2019 map less well.",
                "met": {**metrics_block(jm["models"]["chosen"]), "top": top_end(lg)}, "lv": levels_block(jm["models"]["chosen"]),
                **model_block(LG, pi, G_lg, C_lg, "logodds", base_lg, n_lg)},
    }
    v1 = v1_ranks(cells, 31)
    if v1 is not None:
        # prototype ranks exist for October only; season days get 255 (no data)
        names = {"both": ("Prototype: combined", "first app"), "hist": ("Prototype: fire history", "first app"),
                 "cond": ("Prototype: conditions", "first app")}
        riskx = {"both": [0.54, 0.89, 1.85, 3.70], "hist": [0.54, 1.22, 1.45, 2.87], "cond": [0.73, 1.03, 1.06, 3.29]}
        for k, r in v1.items():
            full = np.full((nd, n), 255, np.uint8)
            full[:31] = np.where(r < 0, 255, r).astype(np.uint8)
            models["v1" + k] = {"name": names[k][0], "tag": names[k][1], "kind": "rank", "rank": b64(full.ravel()),
                                "about": "Random forest from the first prototype (10 days of raw weather). Ranks only: "
                                         "no probability or explanations.",
                                "lvr": [0, 50, 80, 95], "x": riskx[k]}
    out = {"v": 2, "n": n, "days": days, "oct": 31, "pi": pi, "groups": GROUPS,
           "cells": {"la": np.round(cells.lat.values, 4).tolist(), "lo": np.round(cells.lon.values, 4).tolist()},
           "st": st, "wx": {k: b64(v) for k, v in wx.items()}, "wxd": wxd, "fc": b64(fc),
           "fires": fire_points(cells, days), "m": models,
           "note": {"pi": "October 2012-2018 WUI fire starts per cell-day", "season_days": season or []}}
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB); days {nd}; RF explanations {n_rf}, "
          f"LightGBM explanations {n_lg}; models {list(models)}")
    return out


def inline(html_path, data_path=OUT, template=None):
    """Put the JSON into <script type="application/json" id="appdata"> of the
    page (template: the page source without data, code/app/page.html)."""
    h = Path(template or html_path).read_text()
    data = Path(data_path).read_text().replace("</", "<\\/")
    pat = re.compile(r'(<script type="application/json" id="appdata">)(.*?)(</script>)', re.S)
    assert pat.search(h), "no appdata block in the page"
    h = pat.sub(lambda m: m.group(1) + data + m.group(3), h, count=1)
    Path(html_path).write_text(h)
    print(f"inlined into {html_path} ({Path(html_path).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", help="page to inline the data into (index.html)")
    ap.add_argument("--template", default=str(Path(__file__).with_name("page.html")),
                    help="page source without data (default code/app/page.html)")
    ap.add_argument("--score-season", action="store_true", help="score the weekly 2019 season days if pulled")
    ap.add_argument("--no-season", action="store_true")
    ap.add_argument("--selftest-season", action="store_true",
                    help="run the season scorer on the October inputs and compare with the October predictions")
    a = ap.parse_args()
    if a.selftest_season:
        selftest_season()
        sys.exit(0)
    if a.score_season:
        score_season()
    build(include_season=not a.no_season)
    if a.html:
        inline(a.html, template=a.template)
