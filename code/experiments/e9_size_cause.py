"""E9: results by fire size and by cause (2019).

Size: 2019 results restricted to fires >= 1 acre and >= 10 acres, each
kept with its own matched no-fire samples (its pair_id group).
Cause: each fire sample is joined to its FPA FOD record. The record is
found as the FOD fire on the same discovery date nearest to the sample's
lat/lon; the match rate (exact same position and date) is reported, and the
match is cross-checked against pair_id (which is the FOD_ID). Then, for
each cause, recall of the top-scored third = share of that cause's fires
that fall in the top third of all 2019 samples by score.

python experiments/e9_size_cause.py -> results/size_cause.json, figures/size_cause.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import COLOURS, NAMES, set_style  # noqa: E402
from wildfire.data import VARIANTS  # noqa: E402
from wildfire.evaluate import metrics, top_third_recall  # noqa: E402
from wildfire.history import EARTH_KM, load_fod  # noqa: E402
from wildfire.io import log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.preds import aligned, best_deep  # noqa: E402


def join_causes(fires):
    """fires: DataFrame with pair_id, lat, lon, date. Returns it with FOD cause columns."""
    yrs = sorted(fires.date.dt.year.unique())
    fod = load_fod(where=f"STATE='CA' AND FIRE_YEAR BETWEEN {min(yrs)} AND {max(yrs)}")
    rows = []
    for d, grp in fires.groupby(fires.date):
        cand = fod[fod.DISCOVERY_DATE == d]
        if len(cand) == 0:
            for _, r in grp.iterrows():
                rows.append({"pair_id": r.pair_id, "match_km": np.nan, "FOD_ID": np.nan})
            continue
        tree = BallTree(np.radians(cand[["LATITUDE", "LONGITUDE"]].values), metric="haversine")
        dist, idx = tree.query(np.radians(grp[["lat", "lon"]].values), k=1)
        c = cand.iloc[idx[:, 0]]
        for (_, r), dd, (_, cr) in zip(grp.iterrows(), dist[:, 0] * EARTH_KM, c.iterrows()):
            rows.append({"pair_id": r.pair_id, "match_km": dd, "FOD_ID": cr.FOD_ID,
                         "cause_class": cr.NWCG_CAUSE_CLASSIFICATION, "general_cause": cr.NWCG_GENERAL_CAUSE,
                         "fod_size": cr.FIRE_SIZE})
    j = pd.DataFrame(rows)
    out = fires.merge(j, on="pair_id", how="left")
    stats = {"n_fires": int(len(out)),
             "exact_position_and_date": int((out.match_km < 1e-3).sum()),
             "within_100m": int((out.match_km < 0.1).sum()),
             "nearest_is_own_FOD_ID": int((out.FOD_ID == out.pair_id).sum())}
    stats["exact_rate"] = stats["exact_position_and_date"] / stats["n_fires"]
    stats["own_id_rate"] = stats["nearest_is_own_FOD_ID"] / stats["n_fires"]
    # use the record whose FOD_ID = pair_id when the nearest record differs (co-located fires)
    if (out.FOD_ID != out.pair_id).any():
        own = load_fod(where=f"FOD_ID IN ({','.join(str(int(x)) for x in out.pair_id)})")
        own = own.set_index("FOD_ID")
        bad = out.FOD_ID != out.pair_id
        out.loc[bad, "cause_class"] = out.loc[bad, "pair_id"].map(own.NWCG_CAUSE_CLASSIFICATION).values
        out.loc[bad, "general_cause"] = out.loc[bad, "pair_id"].map(own.NWCG_GENERAL_CAUSE).values
        stats["fixed_by_FOD_ID"] = int(bad.sum())
    return out, stats


def main():
    out = {}
    rows_size, rows_cause = [], []
    for var in VARIANTS:
        va, preds = aligned(var)
        y = va.label.values
        acres = va[va.label == 1].set_index("pair_id").fire_acres
        fire_acres = va.pair_id.map(acres).values
        out[var] = {"size": {}, "cause": {}}
        for thr in (0, 1, 10):
            keep = fire_acres >= thr
            for m, p in preds.items():
                r = metrics(y[keep], p[keep])
                out[var]["size"].setdefault(f">={thr} acres", {})[m] = r
                rows_size.append({"variant": var, "fires": f">={thr} acres", "model": m,
                                  "n fires": int(y[keep].sum()), "AUPRC": r["AUPRC"], "AUROC": r["AUROC"],
                                  "chance": r["chance"]})
        fires = va[va.label == 1][["pair_id", "lat", "lon", "date"]].copy()
        joined, stats = join_causes(fires)
        out[var]["cause_join"] = stats
        cause = va.pair_id.map(joined.set_index("pair_id").cause_class)
        gen = va.pair_id.map(joined.set_index("pair_id").general_cause)
        for m, p in preds.items():
            overall, top = top_third_recall(y, p)
            res = {"overall": overall}
            for col, lab in ((cause, "class"), (gen, "general")):
                for c in sorted(col[y == 1].dropna().unique()):
                    sel = (y == 1) & (col == c).values
                    res[f"{lab}:{c}"] = {"recall_top_third": float(top[sel].mean()), "n": int(sel.sum())}
            out[var]["cause"][m] = res
        for k, v in out[var]["cause"]["RF"].items():
            if k == "overall":
                continue
            row = {"variant": var, "cause": k, "n fires": v["n"]}
            for m in preds:
                row[m] = out[var]["cause"][m][k]["recall_top_third"]
            rows_cause.append(row)
        row = {"variant": var, "cause": "all fires", "n fires": int(y.sum())}
        row.update({m: out[var]["cause"][m]["overall"] for m in preds})
        rows_cause.append(row)
        print(var, stats, flush=True)
        save_json("size_cause", out)

    plt = set_style()
    var = "where_hist"
    deep = best_deep(var)
    models = ["LR", "RF", "LightGBM", deep] if deep != "LSTM" else ["LR", "RF", "LightGBM", "LSTM"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1, 2]})
    ax = axes[0]
    labs = [">=0 acres", ">=1 acres", ">=10 acres"]
    x = np.arange(3); w = 0.2
    for i, m in enumerate(models):
        ax.bar(x + (i - 1.5) * w, [out[var]["size"][l][m]["AUPRC"] for l in labs], w, color=COLOURS[m], label=NAMES[m])
    ax.axhline(1 / 3, color=COLOURS["chance"], ls="--", label="Chance")
    ax.set_xticks(x, ["All fires", ">= 1 acre", ">= 10 acres"])
    ax.set_ylabel("2019 AUPRC")
    ax.set_xlabel("Fires kept (with their matched no-fire samples)")
    ax.set_ylim(0.3, None)
    h, l = ax.get_legend_handles_labels()
    ax = axes[1]
    gen_keys = [k for k in out[var]["cause"]["RF"] if k.startswith("general:")]
    gen_keys = sorted(gen_keys, key=lambda k: -out[var]["cause"]["RF"][k]["n"])
    x = np.arange(len(gen_keys))
    for i, m in enumerate(models):
        ax.bar(x + (i - 1.5) * w, [out[var]["cause"][m][k]["recall_top_third"] for k in gen_keys], w,
               color=COLOURS[m])
    ax.axhline(1 / 3, color=COLOURS["chance"], ls="--")
    ax.set_xticks(x, [f"{k.split(':', 1)[1]} (n={out[var]['cause']['RF'][k]['n']})" for k in gen_keys],
                  rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("Share of fires in top-scored third")
    ax.set_xlabel("FOD general cause (2019 fires)")
    fig.suptitle("Where + history + block, 2019 validation", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8)
    save_fig(fig, "size_cause")
    st = "; ".join(f"{v}: exact {out[v]['cause_join']['exact_rate']:.4f}, own FOD_ID {out[v]['cause_join']['own_id_rate']:.4f} "
                   f"(n={out[v]['cause_join']['n_fires']})" for v in out)
    mcols = list(aligned("where_hist")[1])
    log_md(f"## E9 Fire size and cause ({stamp()}) -> results/size_cause.json, figures/size_cause.png\n\n"
           + md_table(rows_size, ["variant", "fires", "model", "n fires", "AUPRC", "AUROC", "chance"])
           + f"\n\nCause join (nearest FOD record on the same date): {st}\n\n"
           "Recall of top-scored third by cause:\n\n"
           + md_table(rows_cause, ["variant", "cause", "n fires"] + mcols))


if __name__ == "__main__":
    main()
