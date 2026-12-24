"""E4: year-by-year (rolling-origin) validation.

For each year k in 2015..2019: train on 2012..k-1, score year k. 2020 is
never used. Settings are fixed from E0/E1 (no re-tuning). The scored year
must not pick anything, so the LSTM trains for the E0 best epoch and
LightGBM uses the E1 number of trees (no early stopping). Scaling is refit
on each fold's training years. A sample's year is its fire's year (so
same-place controls dated in late Dec / early Jan stay with their fire).

python experiments/e4_rolling_origin.py -> results/rolling_origin.json, figures/rolling_origin.png
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import COLOURS, NAMES, set_style  # noqa: E402
from wildfire.data import VARIANT_LABELS, VARIANTS, build_arrays, fixed_inputs, load_task  # noqa: E402
from wildfire.evaluate import metrics  # noqa: E402
from wildfire.io import load_json, log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.models import make  # noqa: E402
from wildfire.settings import chosen  # noqa: E402

YEARS = list(range(2015, 2020))
MODELS = ["LR", "RF", "LightGBM", "LSTM"]
VARS = ["where_hist", "when"]


def main():
    out = load_json("rolling_origin")
    for var in VARS:
        task, hist = VARIANTS[var]
        df = load_task(task)
        for k in YEARS:
            tr = (df.pair_year < k).to_numpy()
            te = (df.pair_year == k).to_numpy()
            assert k <= 2019 and df.pair_year.max() <= 2019
            a = build_arrays(df, tr, fixed_cols=fixed_inputs(hist))
            A, B = a.subset(np.where(tr)[0]), a.subset(np.where(te)[0])
            for m in MODELS:
                if str(k) in out.get(var, {}).get(m, {}):
                    continue
                cfg = chosen(var, m, fixed_epochs=True)
                p = make(m, **cfg).fit(A, None).predict(B)
                r = metrics(B.y, p)
                r["n_train"] = int(len(A.y))
                out.setdefault(var, {}).setdefault(m, {})[str(k)] = r
                print(var, k, m, f"{r['AUPRC']:.4f} chance {r['chance']:.4f}", flush=True)
                save_json("rolling_origin", out)
    rows = []
    for var in VARS:
        for m in MODELS:
            d = out[var][m]
            ys = [d[str(k)]["AUPRC"] for k in YEARS]
            ch = [d[str(k)]["chance"] for k in YEARS]
            lift = [a - c for a, c in zip(ys, ch)]
            out[var][m]["summary"] = {"AUPRC_mean": float(np.mean(ys)), "AUPRC_sd": float(np.std(ys, ddof=1)),
                                      "lift_mean": float(np.mean(lift)), "lift_sd": float(np.std(lift, ddof=1))}
            row = {"variant": var, "model": m}
            row.update({str(k): v for k, v in zip(YEARS, ys)})
            row["mean +- sd"] = f"{np.mean(ys):.4f} +- {np.std(ys, ddof=1):.4f}"
            row["lift over chance"] = f"{np.mean(lift):+.4f} +- {np.std(lift, ddof=1):.4f}"
            rows.append(row)
        row = {"variant": var, "model": "chance"}
        row.update({str(k): out[var]["RF"][str(k)]["chance"] for k in YEARS})
        rows.append(row)
    save_json("rolling_origin", out)

    plt = set_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=False)
    for ax, var in zip(axes, VARS):
        for m in MODELS:
            ax.plot(YEARS, [out[var][m][str(k)]["AUPRC"] for k in YEARS], "o-",
                    color=COLOURS[m], label=NAMES[m])
        ax.plot(YEARS, [out[var]["RF"][str(k)]["chance"] for k in YEARS], "--",
                color=COLOURS["chance"], label="Chance")
        ax.set_title(VARIANT_LABELS[var])
        ax.set_xlabel("Scored year (trained on 2012 to year before)")
        ax.set_ylabel("AUPRC")
        ax.set_xticks(YEARS)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8)
    save_fig(fig, "rolling_origin")
    log_md(f"## E4 Rolling-origin validation ({stamp()}) -> results/rolling_origin.json, figures/rolling_origin.png\n\n"
           "Fixed settings from E0/E1, LSTM epochs and LightGBM trees fixed (no early stopping on the scored year).\n\n"
           + md_table(rows, ["variant", "model"] + [str(k) for k in YEARS] + ["mean +- sd", "lift over chance"]))


if __name__ == "__main__":
    main()
