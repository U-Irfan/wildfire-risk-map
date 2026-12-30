"""E23: same California Phase 1 samples, same model and protocol, two weather
sources: ERA5-Land 9 km (Earth Engine, 60-day summaries as in E14-E16) vs gridMET
4 km (Phase 2 pipeline, 60-day summaries up to day D-1, no fire-danger outputs),
and both together.  Variants: where, where_hist, when.  LightGBM with the E1 grid,
trees by early stopping on 2019 (Phase 1 protocol); paired cluster bootstrap.

    python -m experiments.e23_gridmet_vs_era5 <phase1_gridmet_features.parquet>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from wildfire.data import Arrays
from wildfire.evaluate import boot_auprc, ci, metrics
from wildfire.longrun import arrays
from wildfire.models import LGB_GRID, make

OUT = Path(__file__).resolve().parents[1] / "results" / "e23_gridmet_vs_era5.json"
FD = ("erc", "bi", "fm100", "fm1000")         # NFDRS outputs left out: weather only, like ERA5


def gm_cols(cols):
    keep = [c for c in cols if c != "sample_id" and not c.endswith("_d0") and "_pct_" not in c
            and not c.startswith(tuple(v + "_" for v in FD)) and c != "elev_m"]
    return keep


def with_weather(a, G, cols, era5_part, keep_era5):
    """Arrays whose summary block is gridMET (optionally plus ERA5)."""
    g = G.loc[a.meta.sample_id.to_numpy(), cols].to_numpy(np.float32)
    n_sum = era5_part
    fixed_only = a.fixed[:, n_sum:]
    parts = ([a.fixed[:, :n_sum]] if keep_era5 else []) + [g, fixed_only]
    names = ((a.fixed_cols[:n_sum] if keep_era5 else []) + cols + list(a.fixed_cols[n_sum:]))
    return Arrays(a.seq, np.hstack(parts), a.y, a.daily_vars, names, a.meta, a.stats)


def fit(tr, va):
    best = None
    for cfg in LGB_GRID:
        m = make("LightGBM", seed=0, **cfg).fit(tr, va)
        p = m.predict(va)
        ap = metrics(va.y, p)["AUPRC"]
        if best is None or ap > best[0]:
            best = (ap, cfg, p)
    return best


def main(path):
    G = pd.read_parquet(path).set_index("sample_id")
    cols = gm_cols(G.columns)
    res = {}
    for var in ("where", "where_hist", "when"):
        tr, va = arrays(var, 60, "raw", "summary")
        n_sum = len(tr.fixed_cols) - len([c for c in tr.fixed_cols if c in fixed_names(var)])
        miss = ~np.isin(np.concatenate([tr.meta.sample_id, va.meta.sample_id]), G.index)
        out = {"n_train": int(len(tr.y)), "n_val": int(len(va.y)), "missing_gridmet": int(miss.sum())}
        preds = {}
        ap, cfg, preds["ERA5-Land 9 km"] = fit(tr, va)
        for name, keep in (("gridMET 4 km", False), ("both", True)):
            t2, v2 = with_weather(tr, G, cols, n_sum, keep), with_weather(va, G, cols, n_sum, keep)
            _, _, preds[name] = fit(t2, v2)
        boots = boot_auprc(va.y, preds, va.meta.pair_id.to_numpy(), n_boot=2000)
        for k, p in preds.items():
            out[k] = {"AUPRC": round(metrics(va.y, p)["AUPRC"], 4), "ci": [round(x, 4) for x in ci(boots[k])]}
        d = np.asarray(boots["gridMET 4 km"]) - np.asarray(boots["ERA5-Land 9 km"])
        out["gridMET_minus_ERA5"] = {"diff": round(out["gridMET 4 km"]["AUPRC"] - out["ERA5-Land 9 km"]["AUPRC"], 4),
                                     "ci": [round(x, 4) for x in ci(d)], "p_better": round(float((d > 0).mean()), 3)}
        res[var] = out
        print(var, json.dumps(out))
    OUT.write_text(json.dumps(res, indent=1))


def fixed_names(var):
    from wildfire.data import VARIANTS, fixed_inputs
    return fixed_inputs(VARIANTS[var][1])


if __name__ == "__main__":
    main(sys.argv[1])
