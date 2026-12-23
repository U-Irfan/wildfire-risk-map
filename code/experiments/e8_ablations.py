"""E8: input ablations on the where task (RF and LightGBM).

Inputs added one group at a time: weather only (ERA5-Land, 10 days) ->
+ vegetation -> + terrain -> + population (= the default conditions-only
set) -> + fire history -> + WUI block (= the where + history set). Then the US-only GRIDMET variables: added to the
conditions-only set, added to the full set, and used in place of ERA5-Land.
RF depth chosen on 2019 from {15, None} (the two best depths in E0);
LightGBM uses the E1 where + history config with early stopping on 2019.
Each step is compared with the step before by a paired cluster bootstrap
(2,000 resamples of pair_id groups).

python experiments/e8_ablations.py -> results/ablations.json, figures/ablations.png
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import COLOURS, ERA5, GROUPS, GRIDMET, HISTORY, NAMES, set_style  # noqa: E402
from wildfire.data import build_arrays, load_task  # noqa: E402
from wildfire.evaluate import cluster_bootstrap_diff, metrics  # noqa: E402
from wildfire.io import load_json, log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.models import tune  # noqa: E402
from wildfire.settings import chosen  # noqa: E402

VEG, TER, POP = ["NDVI", "EVI"], ["elevation", "slope", "aspect"], ["population_density"]
BLK = GROUPS["WUI block"]
STEPS = [  # name, daily vars, fixed inputs, compare-with
    ("weather only", ERA5, [], None),
    ("+ vegetation", ERA5, VEG, "weather only"),
    ("+ terrain", ERA5, VEG + TER, "+ vegetation"),
    ("+ population", ERA5, VEG + TER + POP, "+ terrain"),
    ("+ fire history", ERA5, VEG + TER + POP + HISTORY, "+ population"),
    ("+ WUI block", ERA5, VEG + TER + POP + HISTORY + BLK, "+ fire history"),
    ("conditions + GRIDMET", ERA5 + GRIDMET, VEG + TER + POP, "+ population"),
    ("full + GRIDMET", ERA5 + GRIDMET, VEG + TER + POP + HISTORY + BLK, "+ WUI block"),
    ("GRIDMET instead of ERA5 (full)", GRIDMET, VEG + TER + POP + HISTORY + BLK, "+ WUI block"),
]
MODELS = ["RF", "LightGBM"]


def main():
    out = load_json("ablations")
    df = load_task("where")
    tr = (df.split == "train").to_numpy(); va = (df.split == "val").to_numpy()
    preds = {}
    lgb_cfg = {k: v for k, v in chosen("where_hist", "LightGBM").items()}
    grids = {"RF": [dict(max_depth=15), dict(max_depth=None)], "LightGBM": [lgb_cfg]}
    for name, dv, fx, _ in STEPS:
        a = build_arrays(df, tr, daily_vars=dv, fixed_cols=fx)
        A, V = a.subset(np.where(tr)[0]), a.subset(np.where(va)[0])
        for m in MODELS:
            cfg, model, p, table = tune(m, grids[m], A, V)
            preds[(name, m)] = p
            r = metrics(V.y, p)
            r.update(best_config=cfg, n_inputs=int(A.flat.shape[1]))
            out.setdefault(name, {})[m] = r
            print(name, m, f"{r['AUPRC']:.4f}", flush=True)
    y, g = V.y, V.meta.pair_id.values
    for name, _, _, prev in STEPS:
        if prev is None:
            continue
        for m in MODELS:
            out[name][m]["vs_" + prev] = cluster_bootstrap_diff(y, preds[(name, m)], preds[(prev, m)], g)
    save_json("ablations", out)
    rows = []
    for name, _, _, prev in STEPS:
        for m in MODELS:
            r = out[name][m]
            b = r.get("vs_" + prev) if prev else None
            rows.append({"inputs": name, "model": m, "n inputs": r["n_inputs"], "AUPRC": r["AUPRC"],
                         "AUROC": r["AUROC"], "vs": prev or "",
                         "diff": f"{b['observed_diff']:+.4f}" if b else "",
                         "95% CI": f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]" if b else "",
                         "share better": f"{b['share_a_better']:.3f}" if b else ""})
    plt = set_style()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    names = [s[0] for s in STEPS]
    x = np.arange(len(names)); w = 0.38
    for i, m in enumerate(MODELS):
        ax.bar(x + (i - 0.5) * w, [out[n][m]["AUPRC"] for n in names], w, color=COLOURS[m], label=NAMES[m])
    ax.axhline(1 / 3, color=COLOURS["chance"], ls="--", label="Chance")
    ax.axvline(5.5, color=COLOURS["chance"], lw=0.6)
    ax.set_xticks(x, names, rotation=25, ha="right")
    ax.set_ylabel("2019 AUPRC")
    ax.set_xlabel("Inputs (left: global inputs added in turn; right: US-only GRIDMET)")
    ax.set_ylim(0.3, max(out[n][m]["AUPRC"] for n in names for m in MODELS) + 0.05)
    ax.legend(fontsize=8, loc="upper left")
    save_fig(fig, "ablations")
    log_md(f"## E8 Input ablations, where task ({stamp()}) -> results/ablations.json, figures/ablations.png\n\n"
           + md_table(rows, ["inputs", "model", "n inputs", "AUPRC", "AUROC", "vs", "diff", "95% CI", "share better"]))


if __name__ == "__main__":
    main()
