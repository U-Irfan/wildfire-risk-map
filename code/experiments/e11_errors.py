"""E11: error analysis on 2019 (where + history).

Recall of the top-scored third (share of 2019 fires whose score is in the
top third of all 2019 samples) by month, by E5 k-means region and by fire
size class, for RF and the best deep model (highest mean AUPRC over seeds
in E2). Precision-recall curves for every model on one figure, one panel
per task variant.

python experiments/e11_errors.py -> results/errors.json, figures/errors.png, figures/pr_curves.png
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire import regions  # noqa: E402
from wildfire.config import COLOURS, NAMES, set_style  # noqa: E402
from wildfire.data import VARIANT_LABELS, VARIANTS  # noqa: E402
from wildfire.evaluate import top_third_recall  # noqa: E402
from wildfire.io import log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.preds import ALL_MODELS, aligned, best_deep  # noqa: E402

SIZE_BINS = [(0, 0.25, "A <0.25 ac"), (0.25, 10, "B 0.25-10 ac"), (10, 100, "C 10-100 ac"),
             (100, np.inf, "D+ >=100 ac")]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def breakdown(va, p):
    y = va.label.values
    overall, top = top_third_recall(y, p)
    f = (y == 1)
    res = {"overall": overall, "month": {}, "region": {}, "size": {}}
    mon = va.date.dt.month.values
    for k in range(1, 13):
        s = f & (mon == k)
        if s.sum():
            res["month"][MONTHS[k - 1]] = {"recall": float(top[s].mean()), "n": int(s.sum())}
    reg = regions.assign(va, "kmeans5")
    names = regions.names("kmeans5")
    for r in sorted(names):
        s = f & (reg == r)
        res["region"][names[r]] = {"recall": float(top[s].mean()), "n": int(s.sum())}
    ac = va.fire_acres.values
    for lo, hi, lab in SIZE_BINS:
        s = f & (ac >= lo) & (ac < hi)
        res["size"][lab] = {"recall": float(top[s].mean()), "n": int(s.sum())}
    res["precision_top_third"] = float(y[top].mean())
    return res


def main():
    out = {}
    var = "where_hist"
    va, preds = aligned(var)
    deep = best_deep(var)
    out["best_deep"] = deep
    for m in ["RF", deep, "LightGBM"]:
        out[m] = breakdown(va, preds[m])
    save_json("errors", out)

    plt = set_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [12, 5, 4]})
    show = ["RF", deep]
    for ax, key, title in zip(axes, ["month", "region", "size"], ["Month", "Region (k-means)", "Fire size class"]):
        labs = list(out["RF"][key])
        x = np.arange(len(labs)); w = 0.38
        for i, m in enumerate(show):
            ax.bar(x + (i - 0.5) * w, [out[m][key][l]["recall"] for l in labs], w, color=COLOURS[m], label=NAMES[m])
        ax.axhline(1 / 3, color=COLOURS["chance"], ls="--", label="Chance (1/3)")
        ticks = [f"{l.split(' (')[0]}\n(n={out['RF'][key][l]['n']})" for l in labs]
        ax.set_xticks(x, ticks, fontsize=7, rotation=0 if key != "size" else 20)
        ax.set_xlabel(title)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Share of 2019 fires in top-scored third")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Where + history + block, 2019 validation: which fires are missed", fontsize=10)
    fig.tight_layout()
    save_fig(fig, "errors")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    pr = {}
    for ax, v in zip(axes, VARIANTS):
        va_v, pv = aligned(v)
        y = va_v.label.values
        for m in ALL_MODELS:
            if m not in pv:
                continue
            prec, rec, _ = precision_recall_curve(y, pv[m])
            ap = average_precision_score(y, pv[m])
            ax.plot(rec, prec, color=COLOURS[m], lw=1.2, label=f"{NAMES[m]} ({ap:.3f})")
            pr.setdefault(v, {})[m] = ap
        ax.axhline(y.mean(), color=COLOURS["chance"], ls="--", label=f"Chance ({y.mean():.3f})")
        ax.set_xlabel("Recall (share of 2019 fires found)")
        ax.set_ylabel("Precision (share of flagged samples that are fires)")
        ax.set_title(VARIANT_LABELS[v])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(fontsize=7, title="AUPRC", title_fontsize=7)
    fig.tight_layout()
    save_fig(fig, "pr_curves")
    out["AUPRC"] = pr
    save_json("errors", out)
    rows = []
    for key in ("month", "region", "size"):
        for l in out["RF"][key]:
            rows.append({"by": key, "group": l, "n fires": out["RF"][key][l]["n"],
                         "RF": out["RF"][key][l]["recall"], deep: out[deep][key][l]["recall"],
                         "LightGBM": out["LightGBM"][key][l]["recall"]})
    rows.append({"by": "all", "group": "all fires", "n fires": int(va.label.sum()), "RF": out["RF"]["overall"],
                 deep: out[deep]["overall"], "LightGBM": out["LightGBM"]["overall"]})
    log_md(f"## E11 Error analysis, where + history 2019 ({stamp()}) -> results/errors.json, figures/errors.png, "
           f"figures/pr_curves.png\n\nRecall of top-scored third (chance 1/3). Best deep model: {deep}. "
           f"Precision of top third: RF {out['RF']['precision_top_third']:.4f}, {deep} {out[deep]['precision_top_third']:.4f}.\n\n"
           + md_table(rows, ["by", "group", "n fires", "RF", deep, "LightGBM"]))


if __name__ == "__main__":
    main()
