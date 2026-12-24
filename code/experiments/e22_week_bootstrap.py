"""E22: key differences with a fire-week block bootstrap (review finding F10b).

The pair-level cluster bootstrap (E3 / E15) treats every fire with its
no-fire samples as independent. Fires cluster in time (busy weeks, fire
sieges), so a bootstrap that resamples whole ISO weeks of the fire date
(about 52 clusters in 2019) is the more cautious interval. For the October
2019 map the day bootstrap (E17b) is compared with a circular moving-block
bootstrap of 7-day blocks (31 days).

Differences (2019 validation; 2,000 resamples each; same resamples for both
models of a difference):
- where + history + block: LightGBM - RF (10 d raw, E0/E1), and the v4
  counterparts (E16 choice - best v4 RF; LSTM best - LightGBM best);
- where: LightGBM - RF (10 d raw);
- when: LSTM - RF (10 d raw), pooled AUPRC;
- map: best v4 RF - chosen LightGBM, top-20%/day capture and cell-day AUROC.

python experiments/e22_week_bootstrap.py -> results/week_bootstrap.json
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.evaluate import _members, fast_ap  # noqa: E402
from wildfire.io import load_json, load_preds, log_md, md_table, save_json, stamp  # noqa: E402
from wildfire.longrun import ptag  # noqa: E402
from wildfire.preds import val_frame  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
B = 2000


def pred(var, model, tag, va):
    r = load_preds(var, model, tag=tag)
    if r is None:
        return None
    s = dict(zip(r[0], r[1]))
    return np.array([s[i] for i in va.sample_id])


def boot(y, pa, pb, clusters, seed=0):
    mem = _members(clusters)
    rng = np.random.default_rng(seed)
    d = np.empty(B)
    for i in range(B):
        idx = np.concatenate([mem[j] for j in rng.integers(0, len(mem), len(mem))])
        d[i] = fast_ap(y[idx], pa[idx]) - fast_ap(y[idx], pb[idx])
    return [float(x) for x in np.percentile(d, [2.5, 97.5])], float((d > 0).mean()), len(mem)


def comparisons():
    from e15_significance_v3 import best_unit
    mc = load_json("model_choice")
    C = [("where_hist", "LightGBM - RF (10 d raw)", ("LightGBM", ""), ("RF", "")),
         ("where", "LightGBM - RF (10 d raw)", ("LightGBM", ""), ("RF", "")),
         ("when", "LSTM - RF (10 d raw)", ("LSTM", ""), ("RF", ""))]
    kr, _ = best_unit("where_hist", "RF")
    kg, _ = best_unit("where_hist", "LightGBM")
    kl, _ = best_unit("where_hist", "LSTM")
    c = mc["where_hist"]
    if c.get("unit_key"):
        C.append(("where_hist", "v4: E16 choice (LightGBM) - best v4 RF", (c["model"], ptag(c["unit_key"])),
                  ("RF", ptag(kr))))
    C.append(("where_hist", "v4: LSTM best - LightGBM best", ("LSTM", ptag(kl)), ("LightGBM", ptag(kg))))
    kw, _ = best_unit("when", "LSTM")
    kwr, _ = best_unit("when", "RF")
    C.append(("when", "v4: LSTM best - RF best", ("LSTM", ptag(kw)), ("RF", ptag(kwr))))
    return C


def map_block():
    """Best v4 RF - chosen LightGBM on the October 2019 map: day bootstrap vs
    7-day circular block bootstrap."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from e17_map_oct2019 import day_rank
    from e10_calibration import cell_fires
    m, cells, f = cell_fires()
    oct19 = f[(f.date >= "2019-10-01") & (f.date <= "2019-10-31")]
    obs = oct19.groupby(["cell", "date"]).size().rename("n_obs").reset_index()
    m = m.merge(obs, on=["cell", "date"], how="left")
    m["fire"] = (m.n_obs.fillna(0) > 0).astype(int)
    P = {}
    for k, t in (("RF", "v3_rf_best_where_hist"), ("LightGBM", "v3_chosen_where_hist")):
        z = load_preds("mapmonth", t)
        d = dict(zip(z[0], z[1]))
        P[k] = np.array([d[i] for i in m.sample_id])
    y = m.fire.values
    R = {k: day_rank(m, p) >= 80 for k, p in P.items()}
    days = np.sort(m.date.unique())
    by_day = [np.where(m.date.values == d)[0] for d in days]
    nd = len(days)
    obs_cap = R["RF"][y == 1].mean() - R["LightGBM"][y == 1].mean()
    obs_auc = roc_auc_score(y, P["RF"]) - roc_auc_score(y, P["LightGBM"])
    out = {}
    for scheme in ("day", "7-day block"):
        rng = np.random.default_rng(0)
        cap, auc = np.empty(B), np.empty(B)
        for b in range(B):
            if scheme == "day":
                pick = rng.integers(0, nd, nd)
            else:
                starts = rng.integers(0, nd, int(np.ceil(nd / 7)))
                pick = np.concatenate([(s + np.arange(7)) % nd for s in starts])[:nd]
            idx = np.concatenate([by_day[i] for i in pick])
            yb = y[idx]
            cap[b] = R["RF"][idx][yb == 1].mean() - R["LightGBM"][idx][yb == 1].mean()
            auc[b] = roc_auc_score(yb, P["RF"][idx]) - roc_auc_score(yb, P["LightGBM"][idx])
        out[scheme] = {"top20_capture_diff_ci95": [float(x) for x in np.percentile(cap, [2.5, 97.5])],
                       "AUROC_diff_ci95": [float(x) for x in np.percentile(auc, [2.5, 97.5])]}
    out["observed"] = {"top20_capture_diff": float(obs_cap), "AUROC_diff": float(obs_auc)}
    return out


def main():
    res = {"comparisons": {}, "map": None}
    rows = []
    for var, lab, (ma, ta), (mb, tb) in comparisons():
        va = val_frame(var)
        y = va.label.values
        pa, pb = pred(var, ma, ta, va), pred(var, mb, tb, va)
        if pa is None or pb is None:
            print("missing", var, lab, flush=True)
            continue
        fd = va[va.label == 1].set_index("pair_id").date
        week = pd.to_datetime(va.pair_id.map(fd)).dt.isocalendar().week.to_numpy()
        obs = fast_ap(y, pa) - fast_ap(y, pb)
        cp, sp, npair = boot(y, pa, pb, va.pair_id.values)
        cw, sw, nweek = boot(y, pa, pb, week)
        r = {"diff": float(obs), "ci95_pair": cp, "share_better_pair": sp, "ci95_week": cw, "share_better_week": sw,
             "n_pairs": npair, "n_weeks": nweek, "width_ratio_week_vs_pair": (cw[1] - cw[0]) / (cp[1] - cp[0])}
        res["comparisons"][f"{var} | {lab}"] = r
        sig = lambda c: "yes" if c[0] > 0 or c[1] < 0 else "no"  # noqa: E731
        rows.append({"task": var, "difference (AUPRC)": lab, "diff": obs,
                     "95% pairs": f"[{cp[0]:+.4f}, {cp[1]:+.4f}] ({sig(cp)})",
                     "95% fire weeks": f"[{cw[0]:+.4f}, {cw[1]:+.4f}] ({sig(cw)})",
                     "width ratio": r["width_ratio_week_vs_pair"]})
        print(var, lab, round(obs, 4), cp, cw, flush=True)
    res["map"] = mp = map_block()
    for met, k in (("top-20%/day capture", "top20_capture_diff"), ("cell-day AUROC", "AUROC_diff")):
        a, b = mp["day"][f"{k}_ci95"], mp["7-day block"][f"{k}_ci95"]
        rows.append({"task": "map Oct 2019", "difference (AUPRC)": f"map RF (10 d summary) - chosen LightGBM, {met}",
                     "diff": mp["observed"][k], "95% pairs": f"days: [{a[0]:+.4f}, {a[1]:+.4f}]",
                     "95% fire weeks": f"7-day blocks: [{b[0]:+.4f}, {b[1]:+.4f}]",
                     "width ratio": (b[1] - b[0]) / (a[1] - a[0])})
    save_json("week_bootstrap", res)
    log_md(f"## E22 Key differences: pair vs fire-week block bootstrap ({stamp()}) -> results/week_bootstrap.json\n\n"
           "2019 validation, 2,000 resamples. 'pairs' = cluster bootstrap over pair_id (as in E3 / E15); 'fire weeks' "
           "= resample whole ISO weeks of the fire date (all pairs of a week together). Map: resample the 31 days "
           "(as E17b) vs circular 7-day blocks. (yes) = interval excludes 0. These intervals are per comparison; "
           "about 80 input-model configurations were compared on 2019 (E13-E16) and more than 75 intervals examined, "
           "with no multiplicity correction, so borderline intervals should be read as suggestive.\n\n"
           + md_table(rows, ["task", "difference (AUPRC)", "diff", "95% pairs", "95% fire weeks", "width ratio"],
                      fmt={"diff": "+.4f", "width ratio": ".2f"}))


if __name__ == "__main__":
    main()
