"""E10: calibration and risk levels.

1. Reliability of raw 2019 scores (where + history, where): in the 1:2
   validation sample a calibrated score should equal the fire share.
   Brier score and expected calibration error (10 equal-width bins).
2. Real base rate per cell-day: every recorded WUI fire (fires_wui.csv,
   FPA FOD) is assigned to its nearest October-2019 map cell (5,003 WUI
   cells; every fire lies within 5.8 km of a cell). Base rate pi = fires per
   cell-day over the Octobers of the training years 2012-2018.
3. Prior correction (Dal Pozzolo et al. 2015) of map scores: RF and LightGBM
   (where + history settings from E0/E1, trained on 2012-2018) score all
   155,093 cell-days of October 2019; scores are corrected with the training
   ratio (1:2) and pi, then checked against the fires that actually started
   in each cell that day: expected vs observed count, reliability by
   decile, and risk levels (multiples of pi) with their observed fire rates.
   October 2019 is part of the validation year, so this is not a test result.

python experiments/e10_calibration.py -> results/calibration.json,
figures/calibration.png, figures/risk_levels.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.calibration import beta_from_rates, prior_correct, reliability  # noqa: E402
from wildfire.config import COLOURS, DATA, NAMES, set_style  # noqa: E402
from wildfire.data import build_arrays, fixed_inputs, load_map, load_task  # noqa: E402
from wildfire.evaluate import metrics  # noqa: E402
from wildfire.io import (load_json, load_preds, log_md, md_table, save_fig,  # noqa: E402
                         save_json, save_preds, stamp)
from wildfire.models import make  # noqa: E402
from wildfire.preds import aligned, best_deep  # noqa: E402
from wildfire.settings import chosen  # noqa: E402

LEVELS = [(0, 0.5, "Low (<0.5x)"), (0.5, 1.5, "Moderate (0.5-1.5x)"), (1.5, 3, "High (1.5-3x)"),
          (3, np.inf, "Very high (>=3x)")]
MAP_MODELS = ["RF", "LightGBM"]


def cell_fires():
    """Map cells, and WUI fires with their nearest cell."""
    m = load_map()
    cells = m.drop_duplicates(["lat", "lon"])[["lat", "lon"]].reset_index(drop=True)
    cells["cell"] = np.arange(len(cells))
    f = pd.read_csv(DATA / "fires_wui.csv", parse_dates=["date"])
    tree = BallTree(np.radians(cells[["lat", "lon"]].values), metric="haversine")
    d, idx = tree.query(np.radians(f[["lat", "lon"]].values), k=1)
    f["cell"] = idx[:, 0]
    f["cell_km"] = d[:, 0] * 6371.0088
    m = m.merge(cells, on=["lat", "lon"], how="left")
    return m, cells, f


def main():
    out = load_json("calibration")
    # --- 1. reliability on the 1:2 validation samples
    rows = []
    for var in ("where_hist", "where"):
        va, preds = aligned(var)
        deep = best_deep(var)
        models = list(dict.fromkeys([m for m in ["LR", "RF", "LightGBM", "LSTM", deep] if m in preds]))
        out[var] = {}
        for m in models:
            rel, ece, brier = reliability(va.label.values, preds[m])
            out[var][m] = {"reliability": rel, "ECE": ece, "Brier": brier,
                           "mean_score": float(preds[m].mean()), "fire_share": float(va.label.mean())}
            rows.append({"variant": var, "model": m, "Brier": brier, "ECE": ece,
                         "mean score": float(preds[m].mean()), "fire share": float(va.label.mean())})
    save_json("calibration", out)

    # --- 2. base rate per cell-day
    m, cells, f = cell_fires()
    n_cells = len(cells)
    oct_tr = f[(f.date.dt.month == 10) & f.date.dt.year.between(2012, 2018)]
    pi = len(oct_tr) / (n_cells * 31 * 7)
    all_tr = f[f.date.dt.year.between(2012, 2018)]
    pi_year = len(all_tr) / (n_cells * (pd.Timestamp("2019-01-01") - pd.Timestamp("2012-01-01")).days)
    oct19 = f[(f.date >= "2019-10-01") & (f.date <= "2019-10-31")]
    out["base_rate"] = {"pi_october_2012_2018": pi, "pi_all_days_2012_2018": pi_year,
                        "n_cells": n_cells, "fires_oct_2012_2018": int(len(oct_tr)),
                        "fires_oct_2019": int(len(oct19)), "pi_observed_oct_2019": len(oct19) / (n_cells * 31),
                        "max_fire_to_cell_km": float(f.cell_km.max()),
                        "median_fire_to_cell_km": float(f.cell_km.median())}
    out["beta"] = beta_from_rates(pi)
    out["check_identity"] = float(prior_correct(1 / 3, 1 / 3))
    out["check_base"] = float(prior_correct(1 / 3, pi))

    # observed fires per cell-day in October 2019
    obs = oct19.groupby(["cell", "date"]).size().rename("n_obs").reset_index()
    m = m.merge(obs, on=["cell", "date"], how="left")
    m["n_obs"] = m.n_obs.fillna(0).astype(int)
    m["fire"] = (m.n_obs > 0).astype(int)

    # --- 3. score the map with models trained on 2012-2018
    df = load_task("where")
    tr = (df.split == "train").to_numpy()
    a = build_arrays(df, tr, fixed_cols=fixed_inputs(True))
    A = a.subset(np.where(tr)[0])
    M = build_arrays(m.assign(label=m.fire), None, fixed_cols=fixed_inputs(True), stats=a.stats)
    out["map"] = {}
    lvl_rows, rel_rows = [], []
    for name in MAP_MODELS:
        cached = load_preds("mapmonth", name)
        if cached is not None:
            p = cached[1]
        else:
            model = make(name, **chosen("where_hist", name, fixed_epochs=True)).fit(A, None)
            p = model.predict(M)
            save_preds("mapmonth", name, m.sample_id, p)
        pc = prior_correct(p, pi)
        r = metrics(m.fire.values, p)
        expected = float(pc.sum())
        res = {"AUPRC_cellday": r["AUPRC"], "AUROC_cellday": r["AUROC"], "chance": r["chance"],
               "expected_fires": expected, "observed_fire_celldays": int(m.fire.sum()),
               "observed_fires": int(m.n_obs.sum())}
        rel, ece, brier = reliability(m.fire.values, pc, n_bins=10, strategy="quantile")
        res["reliability_deciles"] = rel
        res["ECE_corrected"] = ece
        res["Brier_corrected"] = brier
        levels = {}
        ratio = pc / pi
        avg = m.fire.mean()
        for lo, hi, lab in LEVELS:
            s = (ratio >= lo) & (ratio < hi)
            levels[lab] = {"share_celldays": float(s.mean()), "n_celldays": int(s.sum()),
                           "observed_fire_celldays": int(m.fire[s].sum()),
                           "observed_rate": float(m.fire[s].mean()) if s.any() else float("nan"),
                           "observed_rate_vs_average": float(m.fire[s].mean() / avg) if s.any() else float("nan"),
                           "mean_corrected_p": float(pc[s].mean()) if s.any() else float("nan")}
            lvl_rows.append({"model": name, "level": lab, "share of cell-days": levels[lab]["share_celldays"],
                             "fire cell-days": levels[lab]["observed_fire_celldays"],
                             "observed rate": levels[lab]["observed_rate"],
                             "x average": levels[lab]["observed_rate_vs_average"],
                             "mean corrected p": levels[lab]["mean_corrected_p"]})
        res["levels"] = levels
        out["map"][name] = res
        rel_rows.append({"model": name, "AUROC (cell-day)": r["AUROC"], "AUPRC (cell-day)": r["AUPRC"],
                         "chance": r["chance"], "expected fires": expected,
                         "observed fire cell-days": int(m.fire.sum()), "ECE (corrected)": ece})
        print(name, res["expected_fires"], res["observed_fire_celldays"], r["AUROC"], flush=True)
        save_json("calibration", out)

    # --- figures
    plt = set_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    ax = axes[0]
    for mname, r in out["where_hist"].items():
        rel = r["reliability"]
        ax.plot([b["mean_score"] for b in rel], [b["fire_share"] for b in rel], "o-", ms=3,
                color=COLOURS[mname], label=f"{NAMES[mname]} (ECE {r['ECE']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=COLOURS["chance"], label="Perfect calibration")
    ax.set_xlabel("Mean raw score in bin")
    ax.set_ylabel("Observed fire share in bin")
    ax.set_title("Raw scores, 2019 validation samples (1 fire : 2 no-fire)")
    ax.legend(fontsize=7)
    ax = axes[1]
    for name in MAP_MODELS:
        rel = out["map"][name]["reliability_deciles"]
        ax.plot([b["mean_score"] * 100 for b in rel], [b["fire_share"] * 100 for b in rel], "o-", ms=3,
                color=COLOURS[name], label=f"{NAMES[name]} (decile bins)")
    hi = max(max(b["mean_score"], b["fire_share"]) for n in MAP_MODELS
             for b in out["map"][n]["reliability_deciles"]) * 100
    ax.plot([0, hi], [0, hi], "--", color=COLOURS["chance"], label="Perfect calibration")
    ax.axhline(pi * 100, color=COLOURS["chance"], ls=":", lw=0.8, label=f"Oct 2012-18 base rate {pi * 100:.3f}%")
    ax.set_xlabel("Prior-corrected fire probability per cell-day (%)")
    ax.set_ylabel("Observed share of cell-days with a fire (%)")
    ax.set_title("October 2019 map, 155,093 cell-days")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, "calibration")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    labs = [l for _, _, l in LEVELS]
    x = np.arange(len(labs)); w = 0.38
    for i, name in enumerate(MAP_MODELS):
        lv = out["map"][name]["levels"]
        ax.bar(x + (i - 0.5) * w, [lv[l]["observed_rate_vs_average"] for l in labs], w, color=COLOURS[name],
               label=NAMES[name])
        for xi, l in zip(x, labs):
            ax.text(xi + (i - 0.5) * w, lv[l]["observed_rate_vs_average"] + 0.05,
                    f"{lv[l]['share_celldays'] * 100:.0f}%", ha="center", fontsize=7)
    ax.axhline(1, color=COLOURS["chance"], ls="--", label="October 2019 average")
    ax.set_xticks(x, labs)
    ax.set_xlabel("Risk level (prior-corrected probability as a multiple of the Oct 2012-18 base rate)")
    ax.set_ylabel("Observed fire rate / October 2019 average")
    ax.set_title("Observed fire rate by risk level, October 2019 (labels: share of cell-days)")
    ax.legend(fontsize=8)
    save_fig(fig, "risk_levels")
    br = out["base_rate"]
    log_md(f"## E10 Calibration and risk levels ({stamp()}) -> results/calibration.json, figures/calibration.png, "
           "figures/risk_levels.png\n\n"
           + md_table(rows, ["variant", "model", "Brier", "ECE", "mean score", "fire share"])
           + f"\n\nBase rate (WUI fires assigned to nearest of {br['n_cells']} map cells; max distance "
           f"{br['max_fire_to_cell_km']:.2f} km): October 2012-2018 pi = {pi:.6f} per cell-day "
           f"({br['fires_oct_2012_2018']} fires); all days 2012-2018 {pi_year:.6f}; observed October 2019 "
           f"{br['pi_observed_oct_2019']:.6f} ({br['fires_oct_2019']} fires). beta = {out['beta']:.6f}. "
           f"Checks: correct(1/3, pi=1/3) = {out['check_identity']:.4f}; correct(1/3, pi) = {out['check_base']:.6f}.\n\n"
           "October 2019 map (models trained 2012-2018 with where + history settings; Oct 2019 is validation-year data):\n\n"
           + md_table(rel_rows, ["model", "AUROC (cell-day)", "AUPRC (cell-day)", "chance", "expected fires",
                                 "observed fire cell-days", "ECE (corrected)"],
                      fmt={"chance": ".5f", "AUPRC (cell-day)": ".5f", "ECE (corrected)": ".6f"})
           + "\n\nRisk levels:\n\n" + md_table(lvl_rows, ["model", "level", "share of cell-days", "fire cell-days",
                                                         "observed rate", "x average", "mean corrected p"],
                                              fmt={"observed rate": ".5f", "mean corrected p": ".5f"}))


if __name__ == "__main__":
    main()
