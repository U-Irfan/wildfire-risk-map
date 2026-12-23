"""E10: calibration and risk levels.

1. Reliability of raw 2019 scores (where + history, where): in the 1:2
   validation sample a calibrated score should equal the fire share.
   Reports Brier score and expected calibration error (10 equal bins).
2. Prior correction to real per-cell-day probabilities (Dal Pozzolo et al.
   2015). The real base rate pi should come from FOD fires in the WUI map
   cells (needs samples_mapmonth.csv with the cell coordinates). Until that
   file exists, a PROVISIONAL pi is used: 2019 sample fires / (5,003 WUI
   cells * 365 days), which assumes the sample holds every recorded WUI fire.

python experiments/e10_calibration.py -> results/calibration.json, figures/calibration.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.calibration import beta_from_rates, prior_correct, reliability  # noqa: E402
from wildfire.config import COLOURS, DATA, NAMES, set_style  # noqa: E402
from wildfire.io import log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.preds import aligned, best_deep  # noqa: E402

N_CELLS = 5003  # WUI cells in features_mapmonth.csv (155,093 cell-days / 31)


def base_rate():
    f = DATA / "samples_mapmonth.csv"
    if f.exists():
        from wildfire.history import load_fod
        cells = pd.read_csv(f).drop_duplicates(["lat", "lon"])[["lat", "lon"]]
        fod = load_fod(columns=("LATITUDE", "LONGITUDE", "FIRE_YEAR"),
                       where="STATE='CA' AND FIRE_YEAR BETWEEN 2012 AND 2018")
        # fires inside each 5 km cell (+-2.5 km around the cell centre)
        dlat = 2.5 / 111.0
        n = 0
        for la, lo in cells.values:
            dlon = dlat / np.cos(np.radians(la))
            n += int((((fod.LATITUDE - la).abs() < dlat) & ((fod.LONGITUDE - lo).abs() < dlon)).sum())
        days = 7 * 365 + 2
        return {"pi": n / (len(cells) * days), "source": "FOD 2012-2018 fires in WUI map cells",
                "n_fires": n, "n_cells": int(len(cells)), "provisional": False}
    va, _ = aligned("where_hist", models=[])
    n = int(va.label.sum())
    return {"pi": n / (N_CELLS * 365), "source": "PROVISIONAL: 2019 sample fires / (5,003 cells * 365 days)",
            "n_fires": n, "n_cells": N_CELLS, "provisional": True}


def main():
    out = {}
    br = base_rate()
    out["base_rate"] = br
    pi = br["pi"]
    out["beta"] = beta_from_rates(pi)
    out["check_identity"] = float(prior_correct(1 / 3, 1 / 3))  # must be 1/3
    out["check_base"] = float(prior_correct(1 / 3, pi))         # must be pi
    rows = []
    for var in ("where_hist", "where"):
        va, preds = aligned(var)
        deep = best_deep(var)
        models = [m for m in ["LR", "RF", "LightGBM", "LSTM", deep] if m in preds]
        models = list(dict.fromkeys(models))
        out[var] = {}
        for m in models:
            p = preds[m]
            rel, ece, brier = reliability(va.label.values, p)
            pc = prior_correct(p, pi)
            out[var][m] = {"reliability": rel, "ECE": ece, "Brier": brier,
                           "mean_score": float(p.mean()), "fire_share": float(va.label.mean()),
                           "corrected_quantiles": {q: float(np.quantile(pc, q)) for q in (0.1, 0.5, 0.9, 0.99)},
                           "corrected_max_over_pi": float(pc.max() / pi)}
            rows.append({"variant": var, "model": m, "Brier": brier, "ECE": ece,
                         "mean score": float(p.mean()), "fire share": float(va.label.mean()),
                         "corrected p (median)": float(np.median(pc)),
                         "corrected p (99th pct)": float(np.quantile(pc, 0.99))})
    save_json("calibration", out)

    plt = set_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    ax = axes[0]
    var = "where_hist"
    for m, r in out[var].items():
        rel = r["reliability"]
        ax.plot([b["mean_score"] for b in rel], [b["fire_share"] for b in rel], "o-", ms=3,
                color=COLOURS[m], label=f"{NAMES[m]} (ECE {r['ECE']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=COLOURS["chance"], label="Perfect calibration")
    ax.axhline(1 / 3, color=COLOURS["chance"], lw=0.6, ls=":")
    ax.set_xlabel("Mean raw score in bin")
    ax.set_ylabel("Observed fire share in bin")
    ax.set_title("Reliability, where + history + block, 2019 (1 fire : 2 no-fire)")
    ax.legend(fontsize=7)
    ax = axes[1]
    p = np.linspace(0.001, 0.999, 400)
    for mult, ls in ((0.5, ":"), (1, "-"), (2, "--")):
        ax.plot(p, prior_correct(p, pi * mult) * 100, ls, color=COLOURS["RF"],
                label=f"base rate {pi * mult * 100:.3f}% per cell-day" + (" (provisional)" if mult == 1 and br["provisional"] else ""))
    ax.set_yscale("log")
    ax.set_xlabel("Raw model score (1:2 training balance)")
    ax.set_ylabel("Prior-corrected fire probability per cell-day (%)")
    ax.set_title("Prior correction (Dal Pozzolo et al. 2015)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, "calibration")
    log_md(f"## E10 Calibration ({stamp()}) -> results/calibration.json, figures/calibration.png\n\n"
           f"Base rate: {br['source']}: pi = {pi:.6f} per cell-day ({br['n_fires']} fires), beta = {out['beta']:.6f}. "
           f"Checks: correct(1/3, pi=1/3) = {out['check_identity']:.4f}; correct(1/3, pi) = {out['check_base']:.6f}.\n\n"
           + md_table(rows, ["variant", "model", "Brier", "ECE", "mean score", "fire share",
                             "corrected p (median)", "corrected p (99th pct)"],
                      fmt={"corrected p (median)": ".6f", "corrected p (99th pct)": ".6f"})
           + ("\n\nBLOCKED: real base rate needs samples_mapmonth.csv (cell coordinates)." if br["provisional"] else ""))


if __name__ == "__main__":
    main()
