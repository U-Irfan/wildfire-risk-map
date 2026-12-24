"""E21: repeat locations, done fully (review findings F2, F3).

E12 removed 2019 fires near a 1992-2011 FOD fire (the fire-history input).
2019 fires also repeat the coordinates of 2012-2018 TRAINING fires, and the
fixed inputs (terrain, population, block) fingerprint those points, so even
the conditions-only model can gain from them. Here, on 2019 (where task):

- distances of every 2019 sample to (i) the nearest California FOD fire of
  1992-2011 (any size or cause: the fire-history source, from
  cache/history_where.csv), (ii) the nearest 2012-2018 training fire
  (samples_all.csv, split == 'train', label 1), (iii) the smaller of the two;
- for 1 / 50 / 100 / 250 m and each source: AUPRC / AUROC after removing the
  fires within that distance TOGETHER WITH their matched no-fire samples
  (the whole pair_id group, so chance stays 1/3), versus removing the same
  number of randomly chosen fire groups (20 repeats);
- the fire-history gain on each subset: where + history + block minus where
  (conditions only), and where + history + block minus where + block (no
  history; E8 ablation predictions) for RF and LightGBM, with 95% cluster-
  bootstrap intervals (2,000 resamples of pair_id) on source (iii);
- models: LR / RF / LightGBM (10 d raw, E0/E1 predictions) and, if present,
  the v4 E16 choice (LightGBM, summary weather) and the best v4 RF.
2020 is never loaded. The resulting buffer rule is frozen in
results/test_protocol.json (experiments/test_protocol.py) before any 2020
scoring.

python experiments/e21_repeat_locations_v4.py -> results/repeat_locations_v4.json, figures/repeat_locations.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import CACHE, COLOURS, DATA, NAMES, set_style  # noqa: E402
from wildfire.evaluate import _members, fast_ap  # noqa: E402
from wildfire.io import load_json, load_preds, log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.longrun import ptag  # noqa: E402
from wildfire.preds import val_frame  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

EARTH_KM = 6371.0088
THR_M = [1, 50, 100, 250]
SOURCES = {"fod": "1992-2011 FOD fire", "train": "2012-2018 training fire", "either": "either"}
N_RANDOM = 20
B = 2000


def distances(va):
    """Metres from each 2019 sample to the nearest FOD 1992-2011 fire and the
    nearest 2012-2018 training fire."""
    from sklearn.neighbors import BallTree
    h = pd.read_csv(CACHE / "history_where.csv", usecols=["sample_id", "hist_nearest_km"]).set_index("sample_id")
    d_fod = h.hist_nearest_km.reindex(va.sample_id).to_numpy() * 1000.0
    s = pd.read_csv(DATA / "samples_all.csv", usecols=["lat", "lon", "label", "split"])
    tr = s[(s.split == "train") & (s.label == 1)]
    t = BallTree(np.radians(tr[["lat", "lon"]].to_numpy()), metric="haversine")
    d, _ = t.query(np.radians(va[["lat", "lon"]].to_numpy()), k=1)
    d_tr = d[:, 0] * EARTH_KM * 1000.0
    return {"fod": d_fod, "train": d_tr, "either": np.fmin(d_fod, d_tr)}


def model_list():
    """(label, variant, model, tag) of the predictions to rescore."""
    L = []
    for m in ("LR", "RF", "LightGBM"):
        L.append((f"{NAMES[m]} where (10 d raw)", "where", m, ""))
        L.append((f"{NAMES[m]} where + history + block (10 d raw)", "where_hist", m, ""))
    for m in ("RF", "LightGBM"):
        L.append((f"{NAMES[m]} where + block, no history (10 d raw)", "where", m, "ablation___WUI_block"))
    mc = load_json("model_choice")
    for var in ("where", "where_hist"):
        c = mc.get(var, {})
        if c.get("unit_key"):
            L.append((f"E16 choice {var} ({c['model']}, {c['history_length_days']} d {c['inputs']['weather_representation']})",
                      var, c["model"], ptag(c["unit_key"])))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from e15_significance_v3 import best_unit, desc
    for var in ("where", "where_hist"):
        try:
            k, r = best_unit(var, "RF")
            L.append((f"best v4 RF {var} ({desc(r)})", var, "RF", ptag(k)))
        except ValueError:
            pass
    return L


# pairs of (with history, without) for the fire-history gain
GAINS = [("RF", "Random forest where + history + block (10 d raw)", "Random forest where (10 d raw)",
          "Random forest where + block, no history (10 d raw)"),
         ("LightGBM", "LightGBM where + history + block (10 d raw)", "LightGBM where (10 d raw)",
          "LightGBM where + block, no history (10 d raw)"),
         ("LR", "Logistic regression where + history + block (10 d raw)", "Logistic regression where (10 d raw)", None)]


def boot_gain(y, pa, pb, groups, keep, seed=0):
    """95% cluster-bootstrap interval of AUPRC(a) - AUPRC(b) on rows `keep`."""
    yk, a, b = y[keep], pa[keep], pb[keep]
    mem = _members(groups[keep])
    rng = np.random.default_rng(seed)
    d = np.empty(B)
    for i in range(B):
        idx = np.concatenate([mem[j] for j in rng.integers(0, len(mem), len(mem))])
        d[i] = fast_ap(yk[idx], a[idx]) - fast_ap(yk[idx], b[idx])
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def main():
    va = val_frame("where")
    y = va.label.values
    g = va.pair_id.values
    D = distances(va)
    P = {}
    for lab, var, m, tag in model_list():
        r = load_preds(var, m, tag=tag)
        if r is None:
            print("missing", lab, flush=True)
            continue
        s = dict(zip(r[0], r[1]))
        P[lab] = np.array([s[i] for i in va.sample_id])
    fires = va[va.label == 1]
    res = {"n_fires": int(y.sum()), "n_rows": int(len(y)), "share_within": {}, "subsets": {}, "gains": {}}
    for src, d in D.items():
        for t in THR_M:
            res["share_within"][f"{src}|{t}"] = {"fires": float((d[y == 1] < t).mean()),
                                                 "no_fire": float((d[y == 0] < t).mean())}
    rng = np.random.default_rng(0)
    fire_groups = fires.pair_id.to_numpy()
    full = {lab: {"AUPRC": fast_ap(y, p), "AUROC": float(roc_auc_score(y, p))} for lab, p in P.items()}
    res["subsets"]["all"] = {"n_fires": int(y.sum()), "models": full}
    for mode, src in [(m_, s_) for m_ in ("pair", "sym") for s_ in D]:
        d = D[src]
        dfire = pd.Series(d[y == 1], index=fire_groups)
        for t in THR_M:
            drop = set(dfire.index[dfire.to_numpy() < t])
            keep = ~np.isin(g, list(drop))
            near_neg = (y == 0) & (d < t)
            n_extra = int((near_neg & keep).sum())     # near no-fire rows not already dropped with a group
            if mode == "sym":
                keep &= ~near_neg
            # random removal of the same number of fire groups (sym: and of no-fire rows)
            rand = []
            for _ in range(N_RANDOM):
                rd = rng.choice(fire_groups, len(drop), replace=False)
                k_ = ~np.isin(g, rd)
                if mode == "sym":
                    cand = np.where(k_ & (y == 0))[0]
                    k_[rng.choice(cand, min(n_extra, len(cand)), replace=False)] = False
                rand.append(k_)
            mres = {}
            for lab, p in P.items():
                ap_r = [fast_ap(y[k], p[k]) for k in rand]
                mres[lab] = {"AUPRC": fast_ap(y[keep], p[keep]), "AUROC": float(roc_auc_score(y[keep], p[keep])),
                             "random_removal_AUPRC_mean": float(np.mean(ap_r)),
                             "random_removal_AUPRC_sd": float(np.std(ap_r))}
            key = f"{src}|{t}" if mode == "pair" else f"sym:{src}|{t}"
            res["subsets"][key] = {"source": SOURCES[src], "threshold_m": t, "n_fire_groups_dropped": len(drop),
                                   "mode": mode, "n_nofire_dropped_extra": n_extra if mode == "sym" else 0,
                                   "n_fires": int(y[keep].sum()), "n_rows": int(keep.sum()),
                                   "chance": float(y[keep].mean()), "models": mres}
            for mod, a, b, c in GAINS:
                if a not in P or b not in P:
                    continue
                gr = {"hist_block_minus_where": mres[a]["AUPRC"] - mres[b]["AUPRC"],
                      "random_removal_hist_block_minus_where": mres[a]["random_removal_AUPRC_mean"]
                      - mres[b]["random_removal_AUPRC_mean"]}
                if c in P:
                    gr["hist_minus_block_only"] = mres[a]["AUPRC"] - mres[c]["AUPRC"]
                if src == "either":  # noqa: SIM102
                    gr["hist_block_minus_where_ci95"] = boot_gain(y, P[a], P[b], g, keep)
                    if c in P:
                        gr["hist_minus_block_only_ci95"] = boot_gain(y, P[a], P[c], g, keep)
                res["gains"].setdefault(mod, {})[key] = gr
            print(key, len(drop), {k: round(v["AUPRC"], 4) for k, v in list(mres.items())[:6]}, flush=True)
    for mod, a, b, c in GAINS:
        if a in P and b in P:
            keep = np.ones(len(y), bool)
            gr = {"hist_block_minus_where": full[a]["AUPRC"] - full[b]["AUPRC"],
                  "hist_block_minus_where_ci95": boot_gain(y, P[a], P[b], g, keep)}
            if c in P:
                gr["hist_minus_block_only"] = full[a]["AUPRC"] - full[c]["AUPRC"]
                gr["hist_minus_block_only_ci95"] = boot_gain(y, P[a], P[c], g, keep)
            res["gains"].setdefault(mod, {})["all"] = gr
    save_json("repeat_locations_v4", res)
    figure(res)
    report(res)


def figure(res):
    plt = set_style()
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    xs = [0] + THR_M
    xt = ["all"] + [f"<{t} m" for t in THR_M]
    show = [("Random forest where + history + block (10 d raw)", COLOURS["RF"], "-"),
            ("Random forest where (10 d raw)", COLOURS["RF"], ":"),
            ("LightGBM where + history + block (10 d raw)", COLOURS["LightGBM"], "-"),
            ("LightGBM where (10 d raw)", COLOURS["LightGBM"], ":"),
            ("Logistic regression where + history + block (10 d raw)", COLOURS["LR"], "-"),
            ("Logistic regression where (10 d raw)", COLOURS["LR"], ":")]
    for row, mode in enumerate(("pair", "sym")):
        pre = "" if mode == "pair" else "sym:"
        for ax, src in zip(axes[row, :3], SOURCES):
            for lab, col, ls in show:
                ys = [res["subsets"]["all"]["models"][lab]["AUPRC"]] + \
                     [res["subsets"][f"{pre}{src}|{t}"]["models"][lab]["AUPRC"] for t in THR_M]
                ax.plot(range(len(xs)), ys, ls, marker="o", ms=3.5, color=col, lw=1.4,
                        label=lab.replace(" (10 d raw)", ""))
                if ls == "-" and lab.startswith("Random"):
                    rm = [ys[0]] + [res["subsets"][f"{pre}{src}|{t}"]["models"][lab]["random_removal_AUPRC_mean"]
                                    for t in THR_M]
                    sd = [0] + [res["subsets"][f"{pre}{src}|{t}"]["models"][lab]["random_removal_AUPRC_sd"]
                                for t in THR_M]
                    ax.fill_between(range(len(xs)), np.array(rm) - 2 * np.array(sd), np.array(rm) + 2 * np.array(sd),
                                    color=COLOURS["RF"], alpha=0.18, lw=0,
                                    label="RF + history + block, same number removed at random (±2 sd)")
            nd = [res["subsets"][f"{pre}{src}|{t}"]["n_fires"] for t in THR_M]
            ax.set_xticks(range(len(xs)), [f"all\n({res['n_fires']})"] + [f"{a}\n({n})" for a, n in zip(xt[1:], nd)],
                          fontsize=7)
            what = "fires (with their pair)" if mode == "pair" else "fires (with their pair) and no-fire samples"
            ax.set_title(f"Drop {what}\nnear {'an earlier ' + SOURCES[src] if src != 'either' else 'either source'}",
                         fontsize=8.5)
            ax.set_ylabel("2019 AUPRC")
            ax.set_xlabel("removed within (fires left)", fontsize=8)
        ax = axes[row, 3]
        for mod, col in (("RF", COLOURS["RF"]), ("LightGBM", COLOURS["LightGBM"]), ("LR", COLOURS["LR"])):
            G = res["gains"].get(mod, {})
            keys = ["all"] + [f"{pre}either|{t}" for t in THR_M]
            ys = np.array([G[k]["hist_block_minus_where"] for k in keys])
            lo = np.array([G[k]["hist_block_minus_where_ci95"][0] for k in keys])
            hi = np.array([G[k]["hist_block_minus_where_ci95"][1] for k in keys])
            ax.errorbar(np.arange(len(keys)) + {"RF": -0.1, "LightGBM": 0, "LR": 0.1}[mod], ys, yerr=[ys - lo, hi - ys],
                        fmt="-o", ms=3.5, capsize=2, color=col, label=f"{NAMES[mod]}")
        ax.axhline(0, color=COLOURS["chance"], lw=1)
        ax.set_xticks(range(len(xs)), xt, fontsize=7)
        ax.set_xlabel("near either source, removed within", fontsize=8)
        ax.set_ylabel("AUPRC gain: + history + block minus where (95% CI)", fontsize=8)
        ax.set_title("Fire-history + block gain on the same subsets", fontsize=8.5)
        ax.legend(fontsize=7)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.4, -0.04))
    fig.suptitle("Repeat locations, 2019 where task. Top: drop fires near an earlier fire (and their matched no-fire "
                 "samples). Bottom: also drop no-fire samples near an earlier fire (symmetric de-duplication; "
                 "chance rises from 0.333 to 0.345 at 100 m and 0.399 at 250 m)",
                 fontsize=10)
    fig.tight_layout()
    save_fig(fig, "repeat_locations")


def report(res):
    rows = []
    labs = list(res["subsets"]["all"]["models"])
    for key, s in res["subsets"].items():
        row = {"subset": "all 2019 fires" if key == "all" else
               f"{'sym: ' if s['mode'] == 'sym' else ''}drop < {s['threshold_m']} m of {s['source']}",
               "fires left": s["n_fires"], "chance": s.get("chance", 1 / 3)}
        for lab in labs:
            short = lab.replace(" (10 d raw)", "").replace("Random forest", "RF").replace("Logistic regression", "LR")
            v = s["models"][lab]
            row[short] = f"{v['AUPRC']:.4f}" + (f" ({v['random_removal_AUPRC_mean']:.4f})" if key != "all" else "")
        rows.append(row)
    cols = ["subset", "fires left", "chance"] + [lab.replace(" (10 d raw)", "").replace("Random forest", "RF")
                                       .replace("Logistic regression", "LR") for lab in labs]
    grows = []
    for mod, G in res["gains"].items():
        for key, gr in G.items():
            grows.append({"model": mod, "subset": key, "+hist+block - where": gr["hist_block_minus_where"],
                          "95% CI": (f"[{gr['hist_block_minus_where_ci95'][0]:+.4f}, {gr['hist_block_minus_where_ci95'][1]:+.4f}]"
                                     if "hist_block_minus_where_ci95" in gr else ""),
                          "history alone (vs +block)": gr.get("hist_minus_block_only", float("nan")),
                          "95% CI ": (f"[{gr['hist_minus_block_only_ci95'][0]:+.4f}, {gr['hist_minus_block_only_ci95'][1]:+.4f}]"
                                      if "hist_minus_block_only_ci95" in gr else ""),
                          "random removal: +hist+block - where": gr.get("random_removal_hist_block_minus_where",
                                                                        float("nan"))})
    srows = [{"source | distance": k, "fires": v["fires"], "no-fire": v["no_fire"]} for k, v in res["share_within"].items()]
    log_md(f"## E21 Repeat locations: 1992-2011 FOD and 2012-2018 training fires ({stamp()}) -> "
           "results/repeat_locations_v4.json, figures/repeat_locations.png\n\n"
           "Share of 2019 samples within the distance of an earlier fire:\n\n"
           + md_table(srows, ["source | distance", "fires", "no-fire"], fmt={"fires": ".4f", "no-fire": ".4f"})
           + "\n\n2019 AUPRC after removing those fires with their matched no-fire samples (whole pair_id groups, "
           "chance stays 1/3); 'sym:' = also remove every no-fire sample within the distance (symmetric "
           "de-duplication: no evaluated sample is that close to an earlier fire). In brackets: mean over 20 random "
           "removals of the same numbers of fire groups (and no-fire rows).\n\n"
           + md_table(rows, cols)
           + "\n\nFire-history gain on each subset (95% cluster-bootstrap interval, 2,000 resamples of pair_id, on "
           "'either' subsets and on all fires):\n\n"
           + md_table(grows, ["model", "subset", "+hist+block - where", "95% CI", "history alone (vs +block)", "95% CI ",
                              "random removal: +hist+block - where"],
                      fmt={"+hist+block - where": "+.4f", "history alone (vs +block)": "+.4f",
                           "random removal: +hist+block - where": "+.4f"}))


if __name__ == "__main__":
    main()
