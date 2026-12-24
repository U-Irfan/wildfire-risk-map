"""E15: significance of the E13/E14 results.

(a) per task and model: the best E13/E14 input configuration (seed 0,
    highest 2019 AUPRC) vs the previous best inputs (10 days of raw weather,
    same model, rebuilt from the new pull);
(b) per task: LSTM vs LightGBM, each at its own best configuration;
(c) like-for-like ensembles: LSTM seeds 0-2 (mean prediction) vs a 3-seed
    LightGBM ensemble (seeds 0-2 with 0.8 row / column subsampling so that
    seeds differ; tuned leaves / rate and early stopping as for seed 0),
    both at their best configuration; plus each ensemble vs its single
    seed-0 model.
Paired cluster bootstrap over pair_id, 2,000 resamples, 95% interval.

python experiments/e15_significance_v3.py [--report] [--models ...] -> results/seeds.json,
results/significance_v3.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import NAMES  # noqa: E402
from wildfire.evaluate import boot_auprc, ci, diff_summary, fast_ap  # noqa: E402
from wildfire.io import load_json, load_preds, log_md, md_table, save_json, stamp  # noqa: E402
from wildfire.longrun import ptag, run_units, ukey  # noqa: E402
from wildfire.preds import val_frame  # noqa: E402

VARS = ["where_hist", "where", "when"]
MODELS = ["LightGBM", "RF", "LSTM"]
SEEDS = [0, 1, 2]


def all_units(var):
    """Seed-0 units of E13 and E14 for a task: key -> result."""
    out = {}
    for name in ("history_length", "anomalies"):
        for k, r in load_json(name).get(var, {}).items():
            if isinstance(r, dict) and "AUPRC" in r and r.get("seed", 0) == 0:
                out[k] = r
    return out


def best_unit(var, model):
    u = {k: r for k, r in all_units(var).items() if r["model"] == model}
    k = max(u, key=lambda k: u[k]["AUPRC"])
    return k, u[k]


def seed_units():
    us = []
    for var in VARS:
        k, r = best_unit(var, "LSTM")
        for s in SEEDS[1:]:
            us.append(dict(var=var, model="LSTM", W=r["W"], chans=r["chans"], rep=r["rep"], seed=s))
        k, r = best_unit(var, "LightGBM")
        for s in SEEDS:
            us.append(dict(var=var, model="LightGBM", W=r["W"], chans=r["chans"], rep=r["rep"], seed=s, bag=True,
                           lgb_cfg=dict(r["config"])))
    return us


def get_pred(var, model, key, va):
    r = load_preds(var, model, tag=ptag(key))
    s = dict(zip(r[0], r[1]))
    return np.array([s[i] for i in va.sample_id])


def ensembles(var, va):
    """3-seed mean predictions at the best config: LSTM and LightGBM (bagged)."""
    out = {}
    kl, rl = best_unit(var, "LSTM")
    keys = [ukey("LSTM", rl["W"], rl["chans"], rl["rep"], s) for s in SEEDS]
    out["LSTM 3-seed mean"] = (np.mean([get_pred(var, "LSTM", k, va) for k in keys], 0), keys)
    kg, rg = best_unit(var, "LightGBM")
    keys = [ukey("LightGBM", rg["W"], rg["chans"], rg["rep"], s, bag=True) for s in SEEDS]
    out["LightGBM 3-seed ensemble"] = (np.mean([get_pred(var, "LightGBM", k, va) for k in keys], 0), keys)
    return out


def desc(r):
    ch = {"raw": "no anomalies", "anom": "anomalies only", "both": "raw + anomalies"}[r["chans"]]
    rep = "" if r["model"] == "LSTM" else f", {r['rep']}"
    return f"{r['W']} d, {ch}{rep}"


def main(only_report=False, models=None):
    if not only_report:
        us = [u for u in seed_units() if models is None or u["model"] in models]
        run_units("seeds", us, log=lambda s: print(s, flush=True))
        if models is not None:
            return  # report only after every model has run (--report)
    out, rows_a, rows_b, rows_c = {}, [], [], []
    for var in VARS:
        va = val_frame(var)
        y, g = va.label.values, va.pair_id.values
        P, info = {}, {}
        for model in MODELS:
            kb, rb = best_unit(var, model)
            k10 = ukey(model, 10, "raw", "raw")
            P[f"{model} best"] = get_pred(var, model, kb, va); info[f"{model} best"] = (kb, rb)
            P[f"{model} 10d raw"] = get_pred(var, model, k10, va)
        ens = ensembles(var, va)
        for name, (p, keys) in ens.items():
            P[name] = p
        B = boot_auprc(y, P, g)
        res = {"AUPRC": {k: fast_ap(y, p) for k, p in P.items()}, "AUPRC_ci95": {k: ci(b) for k, b in B.items()},
               "best": {m: {"key": info[f"{m} best"][0], "desc": desc(info[f"{m} best"][1])} for m in MODELS},
               "ensemble_members": {k: v[1] for k, v in ens.items()}, "diffs": {}}
        comps = [(f"{m} best", f"{m} 10d raw") for m in MODELS] + \
                [("LSTM best", "LightGBM best"), ("LSTM 3-seed mean", "LightGBM 3-seed ensemble"),
                 ("LSTM 3-seed mean", "LSTM best"), ("LightGBM 3-seed ensemble", "LightGBM best")]
        for a, b in comps:
            d = diff_summary(y, P[a], P[b], B[a], B[b])
            res["diffs"][f"{a} - {b}"] = d
            row = {"task": var, "comparison": f"{a} - {b}", "AUPRC first": res["AUPRC"][a],
                   "AUPRC second": res["AUPRC"][b], "diff": d["observed_diff"],
                   "95% CI": f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]", "share first better": d["share_a_better"],
                   "significant": "yes" if d["ci95"][0] > 0 or d["ci95"][1] < 0 else "no"}
            if a.endswith("best") and b.endswith("10d raw"):
                row["best config"] = res["best"][a.split()[0]]["desc"]
                rows_a.append(row)
            elif "3-seed" in a and "3-seed" in b:
                rows_c.append(row)
            elif "3-seed" in a:
                rows_c.append(row)
            else:
                rows_b.append(row)
        out[var] = res
        save_json("significance_v3", out)
        print(var, {k: round(v, 4) for k, v in res["AUPRC"].items()}, flush=True)
    cols = ["task", "comparison", "AUPRC first", "AUPRC second", "diff", "95% CI", "share first better", "significant"]
    fmt = {"diff": "+.4f", "share first better": ".3f"}
    log_md(f"## E15 Significance (v3) ({stamp()}) -> results/significance_v3.json, results/seeds.json\n\n"
           "Paired cluster bootstrap over pair_id, 2,000 resamples (same resamples for every comparison within a "
           "task), 95% interval. 'best' = highest seed-0 2019 AUPRC over the E13/E14 input sets for that model; "
           "'10d raw' = 10 days of raw weather from the new pull.\n\n(a) best inputs vs 10 days raw\n\n"
           + md_table(rows_a, cols[:2] + ["best config"] + cols[2:], fmt)
           + "\n\n(b) deep vs LightGBM, each at its best configuration (seed 0)\n\n" + md_table(rows_b, cols, fmt)
           + "\n\n(c) like-for-like 3-seed ensembles, and each ensemble vs its seed-0 model\n\n"
           + md_table(rows_c, cols, fmt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    main(a.report, a.models)
