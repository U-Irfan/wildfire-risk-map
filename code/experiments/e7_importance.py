"""E7: input importance.

Permutation importance by input group on 2019: shuffle a whole group across
2019 samples (all 10 days of a daily variable move together, and all
variables of a group get the same shuffle), re-score, record the AUPRC
drop; 10 repeats. RF, LightGBM and LSTM (E0/E1 settings, refit exactly as
in E0/E1) on where + history and when.
SHAP (TreeExplainer) for LightGBM on where + history: beeswarm of the 20
strongest inputs and mean |SHAP| by input group.

python experiments/e7_importance.py -> results/importance.json,
figures/importance.png, figures/shap_beeswarm_where.png, figures/shap_groups_where.png
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import COLOURS, GROUPS, NAMES, set_style  # noqa: E402
from wildfire.data import VARIANT_LABELS, VARIANTS, Arrays, get_split  # noqa: E402
from wildfire.evaluate import fast_ap  # noqa: E402
from wildfire.io import load_json, log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.models import make  # noqa: E402
from wildfire.settings import chosen  # noqa: E402

MODELS = ["RF", "LightGBM", "LSTM"]
VARS = ["where_hist", "when"]
REPEATS = 10


def permute_group(a, cols, rng):
    perm = rng.permutation(len(a.y))
    seq, fixed = a.seq.copy(), a.fixed.copy()
    for c in cols:
        if c in a.daily_vars:
            j = a.daily_vars.index(c)
            seq[:, :, j] = a.seq[perm, :, j]
        elif c in a.fixed_cols:
            j = a.fixed_cols.index(c)
            fixed[:, j] = a.fixed[perm, j]
    return Arrays(seq, fixed, a.y, a.daily_vars, a.fixed_cols, a.meta)


def group_of(col):
    base = re.sub(r"_d\d$", "", col)
    for g, cols in GROUPS.items():
        if col in cols or base in cols:
            return g
    return "other"


def shap_part(out):
    import shap
    tr, va = get_split("where", True)
    m = make("LightGBM", **chosen("where_hist", "LightGBM", fixed_epochs=True)).fit(tr, None)
    ex = shap.TreeExplainer(m.m)
    sv = ex.shap_values(va.flat)
    if isinstance(sv, list):
        sv = sv[1]
    names = va.flat_names
    plt = set_style()
    expl = shap.Explanation(values=sv, base_values=np.full(len(sv), ex.expected_value if np.ndim(ex.expected_value) == 0 else ex.expected_value[-1]),
                            data=va.flat, feature_names=names)
    plt.figure()
    shap.plots.beeswarm(expl, max_display=20, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 7)
    ax = fig.axes[0]
    ax.set_xlabel("SHAP value (change in log-odds of a fire; LightGBM, where + history + block, 2019)")
    save_fig(fig, "shap_beeswarm_where")
    plt.close(fig)
    absmean = np.abs(sv).mean(0)
    by_group = {}
    for n, v in zip(names, absmean):
        g = group_of(n)
        by_group[g] = by_group.get(g, 0.0) + float(v)
    order = sorted(by_group, key=by_group.get)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(order, [by_group[g] for g in order], color=COLOURS["LightGBM"])
    ax.set_xlabel("Sum over inputs of mean |SHAP| (log-odds)")
    ax.set_ylabel("Input group")
    ax.set_title("LightGBM, where + history + block, 2019 validation")
    save_fig(fig, "shap_groups_where")
    plt.close(fig)
    top = sorted(zip(names, absmean), key=lambda t: -t[1])[:20]
    out["shap_where_hist_LightGBM"] = {"by_group": by_group,
                                       "top20": [{"input": n, "mean_abs_shap": float(v)} for n, v in top]}


def main():
    out = load_json("importance")
    for var in VARS:
        task, hist = VARIANTS[var]
        tr, va = get_split(task, hist)
        groups = {g: c for g, c in GROUPS.items()
                  if any(x in tr.daily_vars or x in tr.fixed_cols for x in c)}
        for m in MODELS:
            if m in out.get(var, {}):
                continue
            model = make(m, **chosen(var, m)).fit(tr, va)
            base = fast_ap(va.y, model.predict(va))
            res = {"base_AUPRC": base, "groups": {}}
            for g, cols in groups.items():
                rng = np.random.default_rng(0)
                drops = [base - fast_ap(va.y, model.predict(permute_group(va, cols, rng)))
                         for _ in range(REPEATS)]
                res["groups"][g] = {"mean_drop": float(np.mean(drops)), "sd": float(np.std(drops, ddof=1)),
                                    "drops": drops}
                print(var, m, g, f"{np.mean(drops):+.4f}", flush=True)
            out.setdefault(var, {})[m] = res
            save_json("importance", out)
    if "shap_where_hist_LightGBM" not in out:
        shap_part(out)
        save_json("importance", out)

    plt = set_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, var in zip(axes, VARS):
        gs = list(out[var]["RF"]["groups"])
        gs = sorted(gs, key=lambda g: np.mean([out[var][m]["groups"][g]["mean_drop"] for m in MODELS]))
        y = np.arange(len(gs))
        h = 0.27
        for i, m in enumerate(MODELS):
            d = out[var][m]["groups"]
            ax.barh(y + (i - 1) * h, [d[g]["mean_drop"] for g in gs], h,
                    xerr=[d[g]["sd"] for g in gs], color=COLOURS[m], label=NAMES[m], capsize=2)
        ax.set_yticks(y, gs)
        ax.axvline(0, color=COLOURS["chance"], lw=0.8)
        ax.set_xlabel("Drop in 2019 AUPRC when the group is shuffled")
        ax.set_title(VARIANT_LABELS[var])
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save_fig(fig, "importance")
    rows = []
    for var in VARS:
        for g in out[var]["RF"]["groups"]:
            row = {"variant": var, "group": g}
            for m in MODELS:
                d = out[var][m]["groups"][g]
                row[m] = f"{d['mean_drop']:+.4f} +- {d['sd']:.4f}"
            rows.append(row)
    sh = out["shap_where_hist_LightGBM"]
    srows = [{"group": g, "sum mean|SHAP|": v} for g, v in sorted(sh["by_group"].items(), key=lambda t: -t[1])]
    log_md(f"## E7 Permutation importance (AUPRC drop, 10 repeats) ({stamp()}) -> results/importance.json, "
           "figures/importance.png, figures/shap_beeswarm_where.png, figures/shap_groups_where.png\n\n"
           + md_table(rows, ["variant", "group"] + MODELS)
           + "\n\nBase 2019 AUPRC: " + ", ".join(f"{v}/{m} {out[v][m]['base_AUPRC']:.4f}" for v in VARS for m in MODELS)
           + "\n\nSHAP (LightGBM, where + history):\n\n" + md_table(srows, ["group", "sum mean|SHAP|"])
           + "\n\nTop SHAP inputs: " + ", ".join(t["input"] for t in sh["top20"][:10]))


if __name__ == "__main__":
    main()
