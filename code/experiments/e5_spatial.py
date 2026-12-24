"""E5: spatial generalisation inside California (spatial block CV).

For each region R (k-means 5 regions, and North/Central/South latitude
bands): train on 2012-2018 samples OUTSIDE R, score 2019 samples INSIDE R.
Compare with the model trained on all regions, scored on the same 2019
samples in R. Settings fixed from E0/E1; LSTM epochs and LightGBM trees
fixed (the held-out region never picks anything). Regions are assigned per
sample (a where-task control can lie in a different region from its fire).

python experiments/e5_spatial.py -> results/spatial.json, figures/spatial_regions.png, figures/spatial.png
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire import regions  # noqa: E402
from wildfire.config import COLOURS, NAMES, set_style  # noqa: E402
from wildfire.data import VARIANT_LABELS, VARIANTS, build_arrays, fixed_inputs, load_task  # noqa: E402
from wildfire.evaluate import metrics  # noqa: E402
from wildfire.io import load_json, load_preds, log_md, md_table, save_fig, save_json, save_preds, stamp  # noqa: E402
from wildfire.models import make  # noqa: E402
from wildfire.settings import chosen  # noqa: E402

MODELS = ["RF", "LightGBM", "LSTM"]
VARS = ["where_hist", "when"]
SCHEMES = ["kmeans5", "bands"]


def region_map():
    plt = set_style()
    df = load_task("where")
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.5))
    pal = ["#257de0", "#f47230", "#00b894", "#7b61ff", "#9b2226"]
    for ax, sch in zip(axes, SCHEMES):
        r = regions.assign(df, sch)
        nm = regions.names(sch)
        for k in sorted(nm):
            m = r == k
            ax.scatter(df.lon[m], df.lat[m], s=1, color=pal[k], alpha=0.5, rasterized=True,
                       label=f"{nm[k]}: {m.sum():,} samples")
        if sch == "bands":
            for b in (38.5, 35.5):
                ax.axhline(b, color=COLOURS["chance"], lw=0.8, ls="--")
        ax.set_aspect(1 / np.cos(np.radians(37)))
        ax.set_xlabel("Longitude (degrees)")
        ax.set_ylabel("Latitude (degrees)")
        ax.set_title("k-means regions (k = 5)" if sch == "kmeans5" else "Latitude bands")
        ax.legend(markerscale=8, fontsize=7, loc="lower left")
    fig.tight_layout()
    save_fig(fig, "spatial_regions")


def main():
    out = load_json("spatial")
    for var in VARS:
        task, hist = VARIANTS[var]
        df = load_task(task)
        tr_all = (df.split == "train").to_numpy()
        va_all = (df.split == "val").to_numpy()
        # model trained on all regions (scored per region below)
        key_all = f"{var}|all"
        full_preds = {}
        a = build_arrays(df, tr_all, fixed_cols=fixed_inputs(hist))
        A = a.subset(np.where(tr_all)[0]); V = a.subset(np.where(va_all)[0])
        for m in MODELS:
            cached = load_preds(var, m, tag="spatial_all_regions")
            if cached is not None:  # finished before a restart
                full_preds[m] = cached[1]
                continue
            full_preds[m] = make(m, **chosen(var, m, fixed_epochs=True)).fit(A, None).predict(V)
            save_preds(var, m, V.meta.sample_id, full_preds[m], tag="spatial_all_regions")
            print(var, "all regions", m, metrics(V.y, full_preds[m])["AUPRC"], flush=True)
        for sch in SCHEMES:
            reg = regions.assign(df, sch)
            reg_va = reg[va_all]
            for R, rname in regions.names(sch).items():
                done = out.get(var, {}).get(sch, {}).get(str(R), {})
                if all(m in done for m in MODELS):
                    continue
                tr = tr_all & (reg != R)
                te = va_all & (reg == R)
                b = build_arrays(df, tr, fixed_cols=fixed_inputs(hist))
                Btr = b.subset(np.where(tr)[0]); Bte = b.subset(np.where(te)[0])
                for m in MODELS:
                    if m in done:
                        continue
                    p_out = make(m, **chosen(var, m, fixed_epochs=True)).fit(Btr, None).predict(Bte)
                    r_out = metrics(Bte.y, p_out)
                    r_in = metrics(V.y[reg_va == R], full_preds[m][reg_va == R])
                    out.setdefault(var, {}).setdefault(sch, {}).setdefault(str(R), {})[m] = {
                        "region": rname, "held_out": r_out, "all_regions": r_in,
                        "n_train_held_out": int(len(Btr.y)), "n_train_all": int(len(A.y))}
                    print(var, sch, rname, m, f"held-out {r_out['AUPRC']:.4f} vs all {r_in['AUPRC']:.4f} "
                          f"chance {r_out['chance']:.4f}", flush=True)
                    save_json("spatial", out)
        out[var][key_all] = {m: metrics(V.y, full_preds[m]) for m in MODELS}
        save_json("spatial", out)
    rows = []
    for var in VARS:
        for sch in SCHEMES:
            for R, d in out[var][sch].items():
                for m, r in d.items():
                    rows.append({"variant": var, "scheme": sch, "region": r["region"], "model": m,
                                 "held-out AUPRC": r["held_out"]["AUPRC"],
                                 "all-regions AUPRC": r["all_regions"]["AUPRC"],
                                 "drop": r["all_regions"]["AUPRC"] - r["held_out"]["AUPRC"],
                                 "chance": r["held_out"]["chance"], "n scored": r["held_out"]["n"]})
    # figure: held-out vs all-regions AUPRC per region (k-means), per variant
    plt = set_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, var in zip(axes, VARS):
        d = out[var]["kmeans5"]
        Rs = sorted(d, key=int)
        x = np.arange(len(Rs))
        w = 0.26
        for i, m in enumerate(MODELS):
            ho = [d[R][m]["held_out"]["AUPRC"] for R in Rs]
            al = [d[R][m]["all_regions"]["AUPRC"] for R in Rs]
            ax.bar(x + (i - 1) * w, al, w, color=COLOURS[m], alpha=0.35)
            ax.bar(x + (i - 1) * w, ho, w, color=COLOURS[m], label=NAMES[m])
        ch = [d[R]["RF"]["held_out"]["chance"] for R in Rs]
        for xi, c in zip(x, ch):
            ax.plot([xi - 1.5 * w, xi + 1.5 * w], [c, c], color=COLOURS["chance"], ls="--", lw=1)
        ax.set_xticks(x, [f"R{int(R) + 1}" for R in Rs])
        ax.set_xlabel("Held-out region (k-means, north to south)")
        ax.set_ylabel("2019 AUPRC")
        ax.set_title(VARIANT_LABELS[var])
    axes[0].plot([], [], color=COLOURS["chance"], ls="--", label="Chance (share of fires in region)")
    axes[0].bar([0], [0], color="#cccccc", label="Pale bar: same model trained on all regions")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8)
    save_fig(fig, "spatial")
    region_map()
    log_md(f"## E5 Spatial hold-out ({stamp()}) -> results/spatial.json, figures/spatial.png, figures/spatial_regions.png\n\n"
           "Train 2012-2018 outside region, score 2019 inside region; 'all-regions' = same 2019 samples scored by the model trained on every region.\n\n"
           + md_table(rows, ["variant", "scheme", "region", "model", "held-out AUPRC", "all-regions AUPRC",
                             "drop", "chance", "n scored"], fmt={"drop": "+.4f"}))


if __name__ == "__main__":
    main()
