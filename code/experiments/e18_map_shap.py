"""E18: per-cell-day explanations for the web app (October 2019).

SHAP values (LightGBM's exact TreeSHAP, pred_contrib) of the chosen
where + history + block LightGBM map model (E17; if E16 did not choose
LightGBM, the best LightGBM configuration is trained the same way) for all
155,093 cell-days. Values are in log-odds of the model score; the prior
correction only adds the constant log(beta) to the log-odds, so the same
contributions explain the calibrated probability. Inputs are summed into
groups (fire history, WUI block, temperature, humidity, rain, wind, soil
moisture, vegetation, terrain, population; anomaly inputs, if used, form
one extra group) and the 5 groups with the largest absolute contribution
are kept per cell-day, with sign.

python experiments/e18_map_shap.py -> results/map_oct2019_shap_top5.csv.gz, results/map_oct2019_shap.json
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import CACHE, GROUPS, RESULTS  # noqa: E402
from wildfire.io import load_json, log_md, md_table, save_json, stamp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e15_significance_v3 import best_unit  # noqa: E402
from e17_map_oct2019 import fit_fixed, map_arrays  # noqa: E402

OUT = RESULTS / "map_oct2019_shap_top5.csv.gz"
WEATHER = {"temperature_2m_max": "temperature", "temperature_2m_min": "temperature",
           "dewpoint_temperature_2m": "humidity", "total_precipitation_sum": "rain", "rain": "rain",
           "u_component_of_wind_10m": "wind", "v_component_of_wind_10m": "wind",
           "volumetric_soil_water_layer_1": "soil moisture"}
FIXED_GROUP = {c: g for g, cols in GROUPS.items() for c in cols if g not in
               ("temperature", "humidity/dewpoint", "rain", "wind", "soil moisture")}


def group_of(col):
    if "_anom" in col or "_zanom" in col:
        return "anomalies"
    if col in FIXED_GROUP:
        return FIXED_GROUP[col]
    for k, g in WEATHER.items():
        if col.startswith(k):
            return g
    raise KeyError(col)


def main():
    import lightgbm as lgb
    c = load_json("model_choice")["where_hist"]
    if c["model"] != "LightGBM":
        k, r = best_unit("where_hist", "LightGBM")
        c = dict(c, model="LightGBM", config=r["config"], best_iteration=r["best_iteration"],
                 history_length_days=r["W"], channels=r["chans"],
                 inputs=dict(c["inputs"], weather_representation=r["rep"]))
        note = f"E16 chose {load_json('model_choice')['where_hist']['model']}; SHAP uses the best LightGBM ({k})"
    else:
        note = "E16 chose LightGBM; SHAP explains the E17 map model"
    A, M = map_arrays(c, "where_hist")
    f = CACHE / "map_lgb_where_hist.txt"
    if note.startswith("E16 chose LightGBM") and f.exists():
        booster = lgb.Booster(model_file=str(f))
    else:
        booster = fit_fixed(c, A).m.booster_
    cols = M.flat_cols
    groups = sorted(set(group_of(x) for x in cols))
    gi = np.array([groups.index(group_of(x)) for x in cols])
    X = M.flat
    n = len(X)
    G = np.zeros((n, len(groups)), np.float32)
    base = np.zeros(n, np.float32)
    raw = np.zeros(n, np.float32)
    for s in range(0, n, 10000):
        cb = booster.predict(X[s:s + 10000], pred_contrib=True)
        base[s:s + 10000] = cb[:, -1]
        raw[s:s + 10000] = cb.sum(1)
        for j in range(len(groups)):
            G[s:s + 10000, j] = cb[:, :-1][:, gi == j].sum(1)
        print(s, flush=True)
    # check: contributions add up to the model's log-odds
    lo = booster.predict(X[:2000], raw_score=True)
    err = float(np.abs(lo - raw[:2000]).max())
    order = np.argsort(-np.abs(G), 1)[:, :5]
    df = pd.DataFrame({"sample_id": M.meta.sample_id.values, "date": pd.to_datetime(M.meta.date).dt.strftime("%Y-%m-%d"),
                       "base_logodds": np.round(base, 4), "logodds": np.round(raw, 4)})
    for r in range(5):
        df[f"group{r + 1}"] = np.array(groups)[order[:, r]]
        df[f"contrib{r + 1}"] = np.round(G[np.arange(n), order[:, r]], 4)
    df.to_csv(OUT, index=False, compression="gzip")
    mean_abs = {g: float(np.abs(G[:, j]).mean()) for j, g in enumerate(groups)}
    top1 = pd.Series(df.group1).value_counts(normalize=True).to_dict()
    pos = {g: float((G[:, j] > 0).mean()) for j, g in enumerate(groups)}
    out = {"note": note, "model": {k: c[k] for k in ("model", "config", "best_iteration", "history_length_days",
                                                     "channels")},
           "groups": groups, "n_inputs": len(cols), "max_abs_additivity_error": err,
           "mean_abs_contribution": mean_abs, "share_top1": top1, "share_positive": pos,
           "columns": list(df.columns), "units": "log-odds of the raw (1 fire : 2 no-fire) score; "
                                                  "calibrated log-odds = raw log-odds + log(beta)"}
    save_json("map_oct2019_shap", out)
    rows = [{"group": g, "mean |SHAP|": mean_abs[g], "share of cell-days where top group": top1.get(g, 0.0),
             "share positive": pos[g]} for g in sorted(groups, key=lambda g: -mean_abs[g])]
    log_md(f"## E18 Per-cell-day SHAP explanations, October 2019 ({stamp()}) -> results/map_oct2019_shap_top5.csv.gz, "
           f"results/map_oct2019_shap.json\n\n{note}. {n} cell-days, {len(cols)} inputs in {len(groups)} groups; "
           f"additivity check max |sum - log-odds| = {err:.2e}.\n\n"
           + md_table(rows, ["group", "mean |SHAP|", "share of cell-days where top group", "share positive"]))


if __name__ == "__main__":
    main()
