"""E17: October 2019 daily risk maps with the chosen models (E16).

Models are trained on 2012-2018 (where task, training rows only) with the
E16 choice for 'where + history + block' (the map model), 'where'
(conditions only) and a history-only LightGBM (fire history + WUI block
inputs only, E1 grid tuned on 2019 like every other setting), with a fixed
number of trees / epochs (no early stopping), as in E10. They score every
cell-day of October 2019 (5,003 WUI cells x 31 days = 155,093). October
2019 is validation-year data, so this is not a test result.

Scores are prior-corrected exactly as in E10 (pi = October 2012-18 base
rate per cell-day, training ratio 1:2) and turned into the E10 risk levels
(multiples of pi). Capture rates: share of the observed fire cell-days
(fires assigned to their nearest cell, as in E10) that fall in the riskiest
10% / 20% of cells of their day (per-day ranking, summed over the month),
and with one ranking pooled over the whole month. Per-cell-day output for
the web app: results/map_oct2019_predictions.csv.gz.

python experiments/e17_map_oct2019.py -> results/map_oct2019.json, results/map_oct2019_predictions.csv.gz,
figures/map_oct2019_10.png, figures/map_oct2019_24.png, figures/map_oct2019_month.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire import longhist  # noqa: E402
from wildfire.calibration import prior_correct, reliability  # noqa: E402
from wildfire.config import BLOCK, CACHE, COLOURS, HISTORY, RESULTS, set_style  # noqa: E402
from wildfire.data import VARIANTS, build_arrays, fixed_inputs, load_task  # noqa: E402
from wildfire.evaluate import metrics  # noqa: E402
from wildfire.io import load_json, load_preds, log_md, md_table, save_fig, save_json, save_preds, stamp  # noqa: E402
from wildfire.longrun import BAG  # noqa: E402
from wildfire.models import LGB_GRID, make  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e10_calibration import LEVELS, cell_fires  # noqa: E402

LOW, HIGH = "#fff3e0", "#b30000"
DAYS = [10, 24]
OUT_CSV = RESULTS / "map_oct2019_predictions.csv.gz"


def level_of(ratio):
    lab = np.empty(len(ratio), object)
    for lo, hi, l in LEVELS:
        lab[(ratio >= lo) & (ratio < hi)] = l.split(" (")[0]
    return lab


def map_arrays(c, var):
    """Training arrays (2012-2018 rows of the where task) and map arrays for a
    chosen configuration c (from model_choice.json)."""
    task, hist = VARIANTS[var]
    df = load_task(task)
    tr = (df.split == "train").to_numpy()
    rep = "summary" if c["inputs"]["weather_representation"] == "summary" else "seq"
    fixed = fixed_inputs(hist)
    a = longhist.build(task, tr, c["history_length_days"], c["channels"], rep, fixed)
    A = a.subset(np.where(tr)[0])
    M = longhist.build("mapmonth", None, c["history_length_days"], c["channels"], rep, fixed, stats=a.stats)
    A.flat_cols = M.flat_cols = a.flat_cols
    return A, M


def fit_fixed(c, A, seed=0, bag=False):
    m = c["model"]
    if m.startswith("LightGBM"):
        cfg = dict(c["config"])
        return make("LightGBM", seed=seed, n_estimators=int(c["best_iteration"]), early_stopping=False,
                    **cfg, **(BAG if bag else {})).fit(A, None)
    if m == "RF":
        return make("RF", random_state=seed, **c["config"]).fit(A, None)
    if m.startswith("LSTM"):
        return make("LSTM", seed=seed, epochs_fixed=int(c["best_epoch"]), **c["config"]).fit(A, None)
    raise ValueError(f"cannot refit {m} for the map")


def member_cfg(var, key):
    for name in ("seeds", "history_length", "anomalies"):
        r = load_json(name).get(var, {}).get(key)
        if r:
            return r
    raise KeyError(key)


def score_choice(var, tag):
    """Map scores of the E16 choice for var (cached)."""
    cached = load_preds("mapmonth", tag)
    if cached is not None:
        return cached[1], None
    c = load_json("model_choice")[var]
    A, M = map_arrays(c, var)
    if c["model"] in ("LightGBM", "RF", "LSTM"):
        model = fit_fixed(c, A)
        p = model.predict(M)
    elif c["model"] in ("LightGBM 3-seed ensemble", "LSTM 3-seed mean"):
        ps = []
        for k in c["members"]:
            r = member_cfg(var, k)
            cc = dict(c, config=r["config"], best_iteration=r.get("best_iteration"), best_epoch=r.get("best_epoch"))
            ps.append(fit_fixed(cc, A, seed=r["seed"], bag="|bag" in k).predict(M))
        model, p = None, np.mean(ps, 0)
    else:
        raise ValueError("the rank ensemble is not a probability; not used for the map")
    save_preds("mapmonth", tag, M.meta.sample_id.to_numpy(), p)
    if c["model"] == "LightGBM":
        model.m.booster_.save_model(str(CACHE / f"map_lgb_{var}.txt"))
    return p, model


def score_history_only():
    cached = load_preds("mapmonth", "v3_history_only")
    hist_cols = BLOCK + HISTORY
    if cached is not None:
        return cached[1], load_json("map_oct2019").get("history_only_model", {})
    df = load_task("where")
    tr = (df.split == "train").to_numpy(); va = (df.split == "val").to_numpy()
    a = build_arrays(df, tr, daily_vars=[], fixed_cols=hist_cols)
    A, V = a.subset(np.where(tr)[0]), a.subset(np.where(va)[0])
    best = None
    for cfg in LGB_GRID:
        m = make("LightGBM", **cfg).fit(A, V)
        ap = metrics(V.y, m.predict(V))["AUPRC"]
        if best is None or ap > best[0]:
            best = (ap, cfg, m.best_iteration)
    ap, cfg, it = best
    from wildfire.data import load_map
    mm = load_map()
    M = build_arrays(mm, None, daily_vars=[], fixed_cols=hist_cols, stats=a.stats)
    m = make("LightGBM", n_estimators=int(it), early_stopping=False, **cfg).fit(A, None)
    p = m.predict(M)
    save_preds("mapmonth", "v3_history_only", mm.sample_id.to_numpy(), p)
    return p, {"inputs": hist_cols, "config": cfg, "best_iteration": int(it), "AUPRC_2019_where": float(ap)}


def day_rank(m, p):
    """Per-day percentile rank 0-99 (99 = riskiest 1% of cells that day)."""
    r = np.zeros(len(p), np.int16)
    for d, idx in m.groupby("date").indices.items():
        rk = rankdata(p[idx], method="average")
        r[idx] = np.clip(np.floor(100 * (rk - 1) / len(idx)), 0, 99).astype(np.int16)
    return r


def evaluate_map(m, p, pi):
    y = m.fire.values
    pc = prior_correct(p, pi)
    r = metrics(y, p)
    rk = day_rank(m, p)
    rel, ece, brier = reliability(y, pc, n_bins=10, strategy="quantile")
    res = {"AUROC_cellday": r["AUROC"], "AUPRC_cellday": r["AUPRC"], "chance": r["chance"],
           "expected_fires": float(pc.sum()), "observed_fire_celldays": int(y.sum()),
           "observed_fires": int(m.n_obs.sum()), "ECE_corrected": ece, "Brier_corrected": brier,
           "reliability_deciles": rel, "capture": {}}
    for top in (10, 20):
        hit = rk >= 100 - top
        res["capture"][f"top{top}_per_day"] = float(y[hit].sum() / y.sum())
        res["capture"][f"top{top}_share_celldays"] = float(hit.mean())
        thr = np.quantile(p, 1 - top / 100)
        res["capture"][f"top{top}_pooled_month"] = float(y[p >= thr].sum() / y.sum())
        daily = m.assign(h=hit & (y == 1)).groupby("date").agg(f=("fire", "sum"), h=("h", "sum"))
        res["capture"][f"top{top}_daily_median_on_days_with_fires"] = float(
            (daily.h[daily.f > 0] / daily.f[daily.f > 0]).median())
    lv = {}
    ratio = pc / pi
    avg = y.mean()
    for lo, hi, lab in LEVELS:
        s = (ratio >= lo) & (ratio < hi)
        lv[lab] = {"share_celldays": float(s.mean()), "n_celldays": int(s.sum()),
                   "observed_fire_celldays": int(y[s].sum()),
                   "observed_rate": float(y[s].mean()) if s.any() else float("nan"),
                   "observed_rate_vs_average": float(y[s].mean() / avg) if s.any() else float("nan"),
                   "mean_corrected_p": float(pc[s].mean()) if s.any() else float("nan")}
    res["levels"] = lv
    return res, pc, rk


def outline(cells):
    import shapely
    from shapely.geometry import MultiPoint
    pts = MultiPoint(list(zip(cells.lon, cells.lat)))
    h = shapely.concave_hull(pts, ratio=0.08)
    return h.buffer(0.08)


def map_fig(m, day, pc, rk, title_model, cap, hull):
    from matplotlib.colors import LinearSegmentedColormap
    plt = set_style()
    cmap = LinearSegmentedColormap.from_list("risk", [LOW, HIGH])
    d = m.date == pd.Timestamp(2019, 10, day)
    sub = m[d]; r = rk[d.values]
    fig, ax = plt.subplots(figsize=(6.4, 7.2))
    geoms = getattr(hull, "geoms", [hull])
    for g in geoms:
        x, y = g.exterior.xy
        ax.fill(x, y, color="#f5f5f5", lw=0.6, ec="#bbbbbb", zorder=0)
    lo = r < 80
    ax.scatter(sub.lon[lo], sub.lat[lo], c=r[lo], cmap=cmap, vmin=0, vmax=99, s=3, lw=0, zorder=1)
    sc = ax.scatter(sub.lon[~lo], sub.lat[~lo], c=r[~lo], cmap=cmap, vmin=0, vmax=99, s=9, lw=0.25,
                    edgecolors="#7a0000", zorder=2)
    f = sub[sub.fire == 1]
    rf = r[(sub.fire == 1).values]
    ax.scatter(f.lon, f.lat, s=60, facecolors="none", edgecolors=COLOURS["text"], lw=1.1, zorder=3)
    caught = int((rf >= 80).sum())
    ax.set_aspect(1 / np.cos(np.deg2rad(37)))
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(f"Fire-start risk at the wild-urban interface, {day} October 2019\n"
                 f"{title_model}", fontsize=9)
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("Risk rank that day (0 = lowest, 99 = highest)")
    cb.ax.axhline(80, color=COLOURS["text"], lw=0.8)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=HIGH, mec="#7a0000", ms=4, label="Riskiest 20% of cells"),
                       Line2D([], [], marker="o", ls="", mfc="none", mec=COLOURS["text"], ms=7,
                              label=f"Fire started ({len(f)}; {caught} in riskiest 20%)")],
              loc="lower left", fontsize=7)
    return fig


def month_fig(res):
    plt = set_style()
    show = [("Chance", None, COLOURS["chance"]), ("History only", "history_only", "#f6b48f"),
            ("Conditions only", "conditions_only", "#e8743b"), ("E10 random forest", "E10_RF", COLOURS["RF"]),
            ("Chosen (combined)", "chosen", HIGH)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(2); w = 0.16
    for i, (lab, k, col) in enumerate(show):
        vals = [0.10, 0.20] if k is None else [res[k]["capture"]["top10_per_day"], res[k]["capture"]["top20_per_day"]]
        ax.bar(x + (i - 2) * w, vals, w, color=col, label=lab)
        for xi, v in zip(x, vals):
            ax.text(xi + (i - 2) * w, v + 0.006, f"{v * 100:.0f}%", ha="center", fontsize=7)
    n = res["chosen"]["observed_fire_celldays"]
    ax.set_xticks(x, ["Riskiest 10% of cells each day", "Riskiest 20% of cells each day"])
    ax.set_ylabel(f"Share of the {n} fire cell-days caught")
    ax.set_title("October 2019: share of observed fire starts in the cells flagged as riskiest that day", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(0, max(0.6, ax.get_ylim()[1]))
    return fig


def main():
    out = load_json("map_oct2019")
    cal = load_json("calibration")
    pi = cal["base_rate"]["pi_october_2012_2018"]
    m, cells, f = cell_fires()
    oct19 = f[(f.date >= "2019-10-01") & (f.date <= "2019-10-31")]
    obs = oct19.groupby(["cell", "date"]).size().rename("n_obs").reset_index()
    m = m.merge(obs, on=["cell", "date"], how="left")
    m["n_obs"] = m.n_obs.fillna(0).astype(int)
    m["fire"] = (m.n_obs > 0).astype(int)
    choice = load_json("model_choice")
    out["pi"] = pi
    out["choice"] = {v: {k: choice[v][k] for k in ("model", "history_length_days", "anomalies", "channels",
                                                   "AUPRC_2019")} for v in ("where_hist", "where")}
    score_choice("where_hist", "v3_chosen_where_hist")
    print("chosen scored", flush=True)
    score_choice("where", "v3_chosen_where")
    print("conditions scored", flush=True)
    _, out["history_only_model"] = score_history_only()

    def align(tag):
        r = load_preds("mapmonth", tag)
        s = dict(zip(r[0], r[1]))
        return np.array([s[i] for i in m.sample_id])
    P = {"chosen": align("v3_chosen_where_hist"), "conditions_only": align("v3_chosen_where"),
         "history_only": align("v3_history_only"), "E10_RF": align("RF"), "E10_LightGBM": align("LightGBM")}
    res, keep = {}, {}
    for k, p in P.items():
        res[k], pc, rk = evaluate_map(m, p, pi)
        keep[k] = (pc, rk)
        print(k, {kk: round(v, 4) for kk, v in res[k]["capture"].items()}, round(res[k]["AUROC_cellday"], 4),
              round(res[k]["expected_fires"], 1), flush=True)
    out["models"] = res
    save_json("map_oct2019", out)
    # per-cell-day predictions for the web app
    pc, rk = keep["chosen"]
    pred = pd.DataFrame({"sample_id": m.sample_id, "cell": m.cell, "lat": m.lat.round(5), "lon": m.lon.round(5),
                         "date": m.date.dt.strftime("%Y-%m-%d"), "score": np.round(P["chosen"], 6),
                         "p_fire": np.round(pc, 7), "risk_level": level_of(pc / pi), "day_rank": rk,
                         "fire": m.fire, "n_fires": m.n_obs})
    pred.to_csv(OUT_CSV, index=False, compression="gzip")
    c = choice["where_hist"]
    lab = (f"Chosen model: {c['model']}, {c['history_length_days']} days of weather"
           f"{' + anomalies' if c['anomalies'] else ''}, fire history and WUI block inputs")
    hull = outline(cells)
    for day in DAYS:
        fig = map_fig(m, day, pc, rk, lab, None, hull)
        save_fig(fig, f"map_oct2019_{day}")
    save_fig(month_fig(res), "map_oct2019_month")
    # day stats for the two figure days
    out["figure_days"] = {}
    for day in DAYS:
        d = (m.date == pd.Timestamp(2019, 10, day)).values
        out["figure_days"][day] = {"fire_celldays": int(m.fire.values[d].sum()),
                                   "in_top20": int(((rk >= 80) & d & (m.fire.values == 1)).sum()),
                                   "in_top10": int(((rk >= 90) & d & (m.fire.values == 1)).sum()),
                                   "expected_fires": float(pc[d].sum())}
    save_json("map_oct2019", out)
    rows, lrows = [], []
    names = {"chosen": "chosen (where + history + block)", "conditions_only": "conditions only (where)",
             "history_only": "history only (fire history + WUI block)", "E10_RF": "E10 RF",
             "E10_LightGBM": "E10 LightGBM"}
    for k, r in res.items():
        rows.append({"model": names[k], "AUROC": r["AUROC_cellday"], "AUPRC": r["AUPRC_cellday"], "chance": r["chance"],
                     "top 10%/day": r["capture"]["top10_per_day"], "top 20%/day": r["capture"]["top20_per_day"],
                     "top 10% month": r["capture"]["top10_pooled_month"],
                     "top 20% month": r["capture"]["top20_pooled_month"],
                     "expected fires": r["expected_fires"], "observed fire cell-days": r["observed_fire_celldays"],
                     "ECE": r["ECE_corrected"], "Brier": r["Brier_corrected"]})
        for lab_, v in r["levels"].items():
            if k in ("chosen", "E10_RF"):
                lrows.append({"model": names[k], "level": lab_, "share of cell-days": v["share_celldays"],
                              "fire cell-days": v["observed_fire_celldays"], "observed rate": v["observed_rate"],
                              "x average": v["observed_rate_vs_average"], "mean corrected p": v["mean_corrected_p"]})
    log_md(f"## E17 October 2019 daily risk maps ({stamp()}) -> results/map_oct2019.json, "
           "results/map_oct2019_predictions.csv.gz, figures/map_oct2019_10.png, figures/map_oct2019_24.png, "
           f"figures/map_oct2019_month.png\n\n{lab}. Trained on 2012-2018, fixed trees/epochs; "
           f"prior correction with pi = {pi:.6f} (October 2012-18). October 2019 is validation-year data. Capture = "
           "share of the observed fire cell-days in the riskiest 10% / 20% of cells of their own day (per day), or of "
           "all cell-days of the month (pooled).\n\n"
           + md_table(rows, ["model", "AUROC", "AUPRC", "chance", "top 10%/day", "top 20%/day", "top 10% month",
                             "top 20% month", "expected fires", "observed fire cell-days", "ECE", "Brier"],
                      fmt={"AUPRC": ".5f", "chance": ".5f", "ECE": ".6f", "Brier": ".6f", "expected fires": ".1f"})
           + "\n\nRisk levels (multiples of pi):\n\n"
           + md_table(lrows, ["model", "level", "share of cell-days", "fire cell-days", "observed rate", "x average",
                              "mean corrected p"], fmt={"observed rate": ".5f", "mean corrected p": ".5f"})
           + "\n\nFigure days: " + "; ".join(f"{d} Oct: {v['fire_celldays']} fire cell-days, {v['in_top20']} in riskiest "
                                             f"20%, {v['in_top10']} in riskiest 10%, expected {v['expected_fires']:.1f}"
                                             for d, v in out["figure_days"].items()))


def rf_map_choice():
    """Random forest for the map, chosen on 2019 only with the E16 rule
    restricted to RF: the RF E13/E14 unit (where + history + block, seed 0)
    with the highest 2019 AUPRC is the reference; among the RF units whose
    paired cluster-bootstrap difference to it includes 0, the simplest
    (shorter history, fewer channels, fewer inputs) is chosen. (v3 took the
    highest-AUPRC RF; after the v4 summary-feature fix the highest is 30 d,
    +0.0014 over 10 d, so the rule now matters and is stated explicitly.)
    Returns (chosen key, its result, top key, info)."""
    from wildfire.evaluate import boot_auprc, diff_summary
    from wildfire.preds import val_frame
    from e15_significance_v3 import all_units, get_pred
    from e16_model_choice import NCH, n_inputs
    va = val_frame("where_hist")
    U = {k: r for k, r in all_units("where_hist").items() if r["model"] == "RF"}
    P = {k: get_pred("where_hist", "RF", k, va) for k in U}
    Bt = boot_auprc(va.label.values, P, va.pair_id.values)
    top = max(U, key=lambda k: U[k]["AUPRC"])
    info = {}
    for k in U:
        d = diff_summary(va.label.values, P[top], P[k], Bt[top], Bt[k]) if k != top else None
        info[k] = {"AUPRC": U[k]["AUPRC"], "top_minus": d, "within_noise": d is None or d["ci95"][0] <= 0}
    eq = [k for k in U if info[k]["within_noise"]]
    ch = min(eq, key=lambda k: (U[k]["W"], NCH[U[k]["chans"]], n_inputs(U[k]), -U[k]["AUPRC"]))
    return ch, U[ch], top, info


def sensitivity():
    """The chosen (2019 matched-sample) model ranks map cell-days worse than
    the E10 RF. Check: the best E13/E14 RF configuration for where + history
    on the map, and day-cluster bootstrap intervals (resample the 31 days,
    2,000 times) for differences in cell-day AUROC and per-day top-20%
    capture between the map models."""
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from e15_significance_v3 import best_unit, desc
    out = load_json("map_oct2019")
    pi = out["pi"]
    m, cells, f = cell_fires()
    oct19 = f[(f.date >= "2019-10-01") & (f.date <= "2019-10-31")]
    obs = oct19.groupby(["cell", "date"]).size().rename("n_obs").reset_index()
    m = m.merge(obs, on=["cell", "date"], how="left")
    m["n_obs"] = m.n_obs.fillna(0).astype(int)
    m["fire"] = (m.n_obs > 0).astype(int)
    k, r, ktop, rf_info = rf_map_choice()
    rtop = load_json("history_length").get("where_hist", {}).get(ktop) or load_json("anomalies")["where_hist"][ktop]
    tag = "v3_rf_best_where_hist"
    tag_top = "v4_rf_top_where_hist"
    for kk, rr, tt in ((k, r, tag), (ktop, rtop, tag_top)):
        if kk == k and tt == tag_top:
            continue
        if tt == tag_top and ktop == k:
            continue
        if load_preds("mapmonth", tt) is None:
            c = {"model": "RF", "config": rr["config"], "history_length_days": rr["W"], "channels": rr["chans"],
                 "inputs": {"weather_representation": rr["rep"]}}
            A, M = map_arrays(c, "where_hist")
            p = fit_fixed(c, A).predict(M)
            save_preds("mapmonth", tt, M.meta.sample_id.to_numpy(), p)

    def align(t):
        z = load_preds("mapmonth", t)
        d = dict(zip(z[0], z[1]))
        return np.array([d[i] for i in m.sample_id])
    P = {"chosen": align("v3_chosen_where_hist"), "RF_best_v3": align(tag), "E10_RF": align("RF"),
         "conditions_only": align("v3_chosen_where"), "history_only": align("v3_history_only")}
    if ktop != k:
        P["RF_top_2019"] = align(tag_top)
    res, pcs = {}, {}
    for name, p in P.items():
        res[name], pcs[name], _ = evaluate_map(m, p, pi)
    out["models"]["RF_best_v3"] = res["RF_best_v3"]
    out["models"]["RF_best_v3"]["config"] = {"key": k, "desc": desc(r), "2019_AUPRC": r["AUPRC"],
                                             "n_inputs": r["n_inputs"], "rf_config": r["config"],
                                             "selection": "E16 rule restricted to RF (simplest within the noise "
                                                          "of the highest-AUPRC RF, chosen on 2019 only)"}
    out["rf_map_choice"] = {"chosen": k, "top_2019": ktop,
                            "candidates": {kk: {"AUPRC": v["AUPRC"], "within_noise": v["within_noise"],
                                                "top_minus": (None if v["top_minus"] is None else
                                                              {"diff": v["top_minus"]["observed_diff"],
                                                               "ci95": v["top_minus"]["ci95"]})}
                                           for kk, v in rf_info.items()}}
    if ktop != k:
        out["models"]["RF_top_2019"] = res["RF_top_2019"]
        out["models"]["RF_top_2019"]["config"] = {"key": ktop, "desc": desc(rtop), "2019_AUPRC": rtop["AUPRC"],
                                                  "n_inputs": rtop["n_inputs"]}
    else:
        out["models"].pop("RF_top_2019", None)
    y = m.fire.values
    days = m.date.values
    ud = np.unique(days)
    idx_by_day = [np.where(days == d)[0] for d in ud]
    ranks = {n: day_rank(m, p) for n, p in P.items()}
    rng = np.random.default_rng(0)
    B = 2000
    stats = {n: {"AUROC": np.empty(B), "top20": np.empty(B)} for n in P}
    for b in range(B):
        idx = np.concatenate([idx_by_day[i] for i in rng.integers(0, len(ud), len(ud))])
        yb = y[idx]
        for n, p in P.items():
            stats[n]["AUROC"][b] = roc_auc_score(yb, p[idx])
            stats[n]["top20"][b] = (ranks[n][idx] >= 80)[yb == 1].mean()
    comp = {}
    rows = []
    pairs = [("chosen", "E10_RF"), ("RF_best_v3", "E10_RF"), ("chosen", "RF_best_v3"),
             ("conditions_only", "E10_RF"), ("history_only", "E10_RF")]
    if "RF_top_2019" in P:
        pairs.append(("RF_top_2019", "RF_best_v3"))
    for a, bname in pairs:
        for met in ("AUROC", "top20"):
            d = stats[a][met] - stats[bname][met]
            obs_ = (res[a]["AUROC_cellday"] - res[bname]["AUROC_cellday"]) if met == "AUROC" else \
                (res[a]["capture"]["top20_per_day"] - res[bname]["capture"]["top20_per_day"])
            lo, hi = np.percentile(d, [2.5, 97.5])
            comp[f"{a} - {bname} | {met}"] = {"observed_diff": float(obs_), "ci95": [float(lo), float(hi)],
                                              "share_a_better": float((d > 0).mean())}
            rows.append({"comparison": f"{a} - {bname}", "metric": "cell-day AUROC" if met == "AUROC" else
                         "top-20%/day capture", "diff": float(obs_), "95% CI (days resampled)": f"[{lo:+.4f}, {hi:+.4f}]",
                         "share first better": float((d > 0).mean())})
    out["sensitivity"] = {"note": "day-cluster bootstrap (31 days resampled with replacement, 2,000 times)",
                          "comparisons": comp}
    save_json("map_oct2019", out)
    rr = res["RF_best_v3"]
    note = ""
    if "RF_top_2019" in res:
        rt = res["RF_top_2019"]
        note = (f" The highest-AUPRC RF on 2019 is {desc(rtop)} ({rtop['AUPRC']:.4f}); it is within the noise of the "
                f"chosen one, so the E16 rule keeps the simpler {desc(r)}. Top RF on the map: AUROC "
                f"{rt['AUROC_cellday']:.4f}, top 20%/day {rt['capture']['top20_per_day']:.4f} (sensitivity only).")
    log_md(f"## E17b Map sensitivity: chosen LightGBM vs random forests on the October 2019 map ({stamp()}) "
           "-> results/map_oct2019.json (models.RF_best_v3, sensitivity)\n\n"
           f"Map RF = E16 rule restricted to RF (simplest within the noise of the best 2019 RF).{note}\n\n"
           f"Map RF for where + history ({desc(r)}, 2019 AUPRC {r['AUPRC']:.4f}) on the map: AUROC "
           f"{rr['AUROC_cellday']:.4f}, AUPRC {rr['AUPRC_cellday']:.5f}, top 10%/day {rr['capture']['top10_per_day']:.4f}, "
           f"top 20%/day {rr['capture']['top20_per_day']:.4f}, expected fires {rr['expected_fires']:.1f} vs "
           f"{rr['observed_fire_celldays']} observed fire cell-days, ECE {rr['ECE_corrected']:.6f}.\n\n"
           + md_table(rows, ["comparison", "metric", "diff", "95% CI (days resampled)", "share first better"],
                      fmt={"diff": "+.4f", "share first better": ".3f"}))


def write_rf_csv():
    """Same per-cell-day file for the best E13/E14 RF (where + history), which
    ranks the map better than the 2019-chosen LightGBM (E17b). The app can use
    either file; SHAP explanations (E18) exist only for the LightGBM file."""
    out = load_json("map_oct2019")
    pi = out["pi"]
    m, cells, f = cell_fires()
    oct19 = f[(f.date >= "2019-10-01") & (f.date <= "2019-10-31")]
    obs = oct19.groupby(["cell", "date"]).size().rename("n_obs").reset_index()
    m = m.merge(obs, on=["cell", "date"], how="left")
    m["n_obs"] = m.n_obs.fillna(0).astype(int)
    m["fire"] = (m.n_obs > 0).astype(int)
    z = load_preds("mapmonth", "v3_rf_best_where_hist")
    d = dict(zip(z[0], z[1]))
    p = np.array([d[i] for i in m.sample_id])
    pc = prior_correct(p, pi)
    rk = day_rank(m, p)
    pd.DataFrame({"sample_id": m.sample_id, "cell": m.cell, "lat": m.lat.round(5), "lon": m.lon.round(5),
                  "date": m.date.dt.strftime("%Y-%m-%d"), "score": np.round(p, 6), "p_fire": np.round(pc, 7),
                  "risk_level": level_of(pc / pi), "day_rank": rk, "fire": m.fire, "n_fires": m.n_obs}
                 ).to_csv(RESULTS / "map_oct2019_predictions_rf.csv.gz", index=False, compression="gzip")
    out["recommendation"] = (
        "The E16 rule (2019 matched-sample AUPRC) picks LightGBM, but on the October 2019 map (all cell-days) the "
        "random forest ranks cell-days significantly better (E17b: AUROC "
        f"{-out['sensitivity']['comparisons']['chosen - RF_best_v3 | AUROC']['observed_diff']:+.3f}, top-20%/day capture "
        f"{-out['sensitivity']['comparisons']['chosen - RF_best_v3 | top20']['observed_diff']:+.3f} for the "
        "map RF vs the chosen LightGBM; day-cluster bootstrap). For the web map, "
        f"map_oct2019_predictions_rf.csv.gz (map RF: {out['models']['RF_best_v3']['config']['desc']}) is the "
        "better-performing file; "
        "map_oct2019_predictions.csv.gz (chosen LightGBM) is the one with SHAP explanations.")
    save_json("map_oct2019", out)


if __name__ == "__main__":
    if "--rf-csv" in sys.argv:
        write_rf_csv()
    elif "--sensitivity" in sys.argv:
        sensitivity()
    else:
        main()
