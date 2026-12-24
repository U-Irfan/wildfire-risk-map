"""E16: final model choice per task, on 2019 only (2020 stays locked).

Candidates per task: every seed-0 E13/E14 unit (LightGBM, RF, LSTM x
window x channels x representation), the two 3-seed ensembles of E15, and a
simple LightGBM + LSTM ensemble (mean of the rank-normalised seed-0
predictions of each at its best configuration).
Rule: the candidate with the highest 2019 AUPRC is the reference; every
candidate whose paired cluster-bootstrap difference to it (2,000 resamples
of pair_id, 95% interval) includes 0 is 'within the noise'. Among those the
simplest is chosen, by (model complexity: tree model < LSTM < 3-seed
ensemble < LightGBM + LSTM ensemble; then shorter history; then fewer
weather channels (raw < anomalies < raw + anomalies); then fewer inputs;
then higher AUPRC). The LightGBM + LSTM ensemble is therefore chosen only
if it is significantly better than everything else.

python experiments/e16_model_choice.py -> results/model_choice.json, results/model_choice_full.json,
figures/model_choice.png, figures/pr_curves.png (updated with the chosen configurations)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import COLOURS, NAMES, set_style  # noqa: E402
from wildfire.data import VARIANT_LABELS, VARIANTS, fixed_inputs  # noqa: E402
from wildfire.evaluate import boot_auprc, ci, diff_summary, fast_ap  # noqa: E402
from wildfire.io import load_json, log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.longrun import ukey  # noqa: E402
from wildfire.preds import ALL_MODELS, aligned, val_frame  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e15_significance_v3 import all_units, best_unit, desc, ensembles, get_pred  # noqa: E402

VARS = ["where_hist", "where", "when"]
RANK = {"RF": 1, "LightGBM": 1, "LSTM": 2, "LSTM 3-seed mean": 3, "LightGBM 3-seed ensemble": 3,
        "LightGBM + LSTM rank ensemble": 4}
NCH = {"raw": 1, "anom": 2, "both": 3}


def n_inputs(r):
    n = r["n_inputs"]
    return n if isinstance(n, int) else n[0] * n[1] + n[2]


def rank01(p):
    return (rankdata(p) - 1) / (len(p) - 1)


def candidates(var, va):
    cands = {}
    for k, r in all_units(var).items():
        cands[k] = {"model": r["model"], "W": r["W"], "chans": r["chans"], "rep": r["rep"],
                    "n_inputs": n_inputs(r), "p": get_pred(var, r["model"], k, va), "desc": desc(r),
                    "config": r.get("config"), "best_iteration": r.get("best_iteration"),
                    "best_epoch": r.get("best_epoch")}
    for name, (p, keys) in ensembles(var, va).items():
        base = "LSTM" if name.startswith("LSTM") else "LightGBM"
        _, r = best_unit(var, base)
        cands[name] = {"model": name, "W": r["W"], "chans": r["chans"], "rep": r["rep"], "n_inputs": n_inputs(r),
                       "p": p, "desc": desc(r), "members": keys}
    kg, rg = best_unit(var, "LightGBM")
    kl, rl = best_unit(var, "LSTM")
    p = 0.5 * (rank01(cands[kg]["p"]) + rank01(cands[kl]["p"]))
    cands["LightGBM + LSTM rank ensemble"] = {"model": "LightGBM + LSTM rank ensemble", "W": max(rg["W"], rl["W"]),
                                              "chans": max(rg["chans"], rl["chans"], key=NCH.get), "rep": "mixed",
                                              "n_inputs": n_inputs(rg) + n_inputs(rl), "p": p,
                                              "desc": f"LightGBM ({desc(rg)}) + LSTM ({desc(rl)})",
                                              "members": [kg, kl]}
    return cands


def complexity(c, ap):
    return (RANK[c["model"]], c["W"], NCH[c["chans"]], c["n_inputs"], -ap)


def main():
    full, choice, rows, preds = {}, {}, [], {}
    for var in VARS:
        va = val_frame(var)
        y, g = va.label.values, va.pair_id.values
        C = candidates(var, va)
        B = boot_auprc(y, {k: c["p"] for k, c in C.items()}, g)
        ap = {k: fast_ap(y, c["p"]) for k, c in C.items()}
        top = max(ap, key=ap.get)
        within = {}
        for k in C:
            d = diff_summary(y, C[top]["p"], C[k]["p"], B[top], B[k]) if k != top else None
            within[k] = d is None or d["ci95"][0] <= 0
            C[k]["vs_top"] = d
        eq = [k for k in C if within[k]]
        chosen = min(eq, key=lambda k: complexity(C[k], ap[k]))
        ens = "LightGBM + LSTM rank ensemble"
        ens_vs = {k: diff_summary(y, C[ens]["p"], C[k]["p"], B[ens], B[k]) for k in C if k != ens}
        ens_sig = all(d["ci95"][0] > 0 for d in ens_vs.values())
        c = C[chosen]
        task, hist = VARIANTS[var]
        rationale = (f"Highest 2019 AUPRC: {top} ({C[top]['desc']}) {ap[top]:.4f}. {len(eq)} of {len(C)} candidates "
                     f"are within its 95% bootstrap interval; the simplest of those is {c['model']} with {c['desc']} "
                     f"(AUPRC {ap[chosen]:.4f}"
                     + (f"; top minus chosen {C[chosen]['vs_top']['observed_diff']:+.4f}, 95% CI "
                        f"[{C[chosen]['vs_top']['ci95'][0]:+.4f}, {C[chosen]['vs_top']['ci95'][1]:+.4f}]"
                        if C[chosen]["vs_top"] else "") + "). "
                     + ("The LightGBM + LSTM rank ensemble is significantly better than every other candidate."
                        if ens_sig else "The LightGBM + LSTM rank ensemble is not significantly better than every "
                        "other candidate, so it is not chosen."))
        choice[var] = {
            "task": var, "task_label": VARIANT_LABELS[var], "model": c["model"],
            "inputs": {"daily_weather": "ERA5-Land: temperature_2m_max, temperature_2m_min, dewpoint_temperature_2m, "
                                        "total_precipitation_sum, u/v_component_of_wind_10m, "
                                        "volumetric_soil_water_layer_1",
                       "weather_representation": "sequence" if c["model"].startswith("LSTM") else c["rep"],
                       "fixed": fixed_inputs(hist)},
            "history_length_days": c["W"], "anomalies": c["chans"] != "raw", "channels": c["chans"],
            "config": c.get("config"), "best_iteration": c.get("best_iteration"), "best_epoch": c.get("best_epoch"),
            "unit_key": chosen if chosen in all_units(var) else None, "members": c.get("members"),
            "AUPRC_2019": ap[chosen], "AUPRC_2019_ci95": ci(B[chosen]), "chance": float(y.mean()),
            "AUROC_2019": float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y, c["p"])),
            "top_candidate": top, "top_AUPRC": ap[top], "n_candidates": len(C), "n_within_noise": len(eq),
            "rank_ensemble_AUPRC": ap[ens], "rank_ensemble_significantly_best": ens_sig,
            "rationale": rationale, "note": "Chosen on 2019 validation; 2020 test year not used."}
        full[var] = {k: {kk: vv for kk, vv in v.items() if kk != "p"} | {"AUPRC": ap[k], "AUPRC_ci95": ci(B[k]),
                                                                         "within_noise_of_top": within[k]}
                     for k, v in C.items()}
        for k in sorted(C, key=lambda k: -ap[k])[:8] + ([chosen] if chosen not in sorted(C, key=lambda k: -ap[k])[:8] else []):
            d = C[k]["vs_top"]
            rows.append({"task": var, "candidate": f"{C[k]['model']} ({C[k]['desc']})", "AUPRC": ap[k],
                         "95% interval": f"[{ci(B[k])[0]:.3f}, {ci(B[k])[1]:.3f}]",
                         "top - candidate": f"{d['observed_diff']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]" if d else "top",
                         "within noise": "yes" if within[k] else "no", "chosen": "CHOSEN" if k == chosen else ""})
        save_json("model_choice", choice)
        save_json("model_choice_full", full)
        print(var, rationale, flush=True)
        preds[var] = {k: C[k]["p"] for k in C}  # for figures only, not saved
    figures(full, choice, preds)
    log_md(f"## E16 Final model choice on 2019 ({stamp()}) -> results/model_choice.json, results/model_choice_full.json, "
           "figures/model_choice.png, figures/pr_curves.png\n\nTop 8 candidates per task by 2019 AUPRC (plus the "
           "chosen one). Rule: within the 95% bootstrap interval of the top candidate -> pick the simplest (tree model < "
           "LSTM < 3-seed ensemble < LightGBM+LSTM ensemble; then shorter history, fewer channels, fewer inputs).\n\n"
           + md_table(rows, ["task", "candidate", "AUPRC", "95% interval", "top - candidate", "within noise", "chosen"])
           + "\n\n" + "\n".join(f"- {v}: **{c['model']}**, {c['history_length_days']} days, anomalies "
                                f"{'yes' if c['anomalies'] else 'no'}, AUPRC {c['AUPRC_2019']:.4f} "
                                f"[{c['AUPRC_2019_ci95'][0]:.4f}, {c['AUPRC_2019_ci95'][1]:.4f}]. {c['rationale']}"
                                for v, c in choice.items()))


def figures(full, choice, preds):
    plt = set_style()
    v2 = load_json("lightgbm")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, var in zip(axes, VARS):
        F = full[var]
        names = []
        for m in ("LightGBM", "RF", "LSTM"):
            k, _ = best_unit(var, m)
            names.append((f"{NAMES[m]}\n10 d raw", ukey(m, 10, "raw", "raw"), m))
            names.append((f"{NAMES[m]}\nbest ({F[k]['desc']})", k, m))
        names += [("LightGBM\n3-seed", "LightGBM 3-seed ensemble", "LightGBM"),
                  ("LSTM\n3-seed", "LSTM 3-seed mean", "LSTM"),
                  ("LightGBM +\nLSTM ranks", "LightGBM + LSTM rank ensemble", "text")]
        ch_key = choice[var]["unit_key"] or choice[var]["model"]
        if ch_key not in [n[1] for n in names]:
            cm = F[ch_key]["model"]
            names.insert(2 * ["LightGBM", "RF", "LSTM"].index(cm) + 2 if cm in ("LightGBM", "RF", "LSTM") else len(names),
                         (f"{NAMES.get(cm, cm)}\nchosen ({F[ch_key]['desc']})", ch_key, cm if cm in COLOURS else "text"))
        for i, (lab, k, col) in enumerate(names):
            r = F[k]
            ax.bar(i, r["AUPRC"], 0.7, color=COLOURS[col], alpha=0.45 if "10 d raw" in lab else 1.0,
                   edgecolor=COLOURS["text"] if k == ch_key else "none", lw=2 if k == ch_key else 0,
                   yerr=[[r["AUPRC"] - r["AUPRC_ci95"][0]], [r["AUPRC_ci95"][1] - r["AUPRC"]]],
                   error_kw=dict(lw=0.8, capsize=2, ecolor=COLOURS["text"]))
            if k == ch_key:
                ax.text(i, r["AUPRC_ci95"][1] + 0.002, "chosen", ha="center", fontsize=7, fontweight="bold")
        ax.axhline(v2[var]["AUPRC"], color=COLOURS["LightGBM"], ls=":", lw=1, label=f"v2 LightGBM 10 d ({v2[var]['AUPRC']:.3f})")
        lo = min(F[k]["AUPRC_ci95"][0] for _, k, _ in names)
        hi = max(F[k]["AUPRC_ci95"][1] for _, k, _ in names)
        ax.set_ylim(lo - 0.01, hi + 0.02)
        ax.set_xticks(range(len(names)), [n[0] for n in names], fontsize=5.5, rotation=90)
        ax.set_title(f"{VARIANT_LABELS[var]} (chance {choice[var]['chance']:.3f})")
        ax.set_ylabel("2019 AUPRC (95% interval)")
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Final comparison on 2019 validation (pale = 10 days raw; chosen = simplest within the noise of the best)",
                 fontsize=10)
    fig.tight_layout()
    save_fig(fig, "model_choice")

    # updated PR curves: v2 models (10-day) + chosen v3 configuration
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, var in zip(axes, VARS):
        va_v, pv = aligned(var)
        y = va_v.label.values
        for m in ALL_MODELS:
            if m not in pv:
                continue
            prec, rec, _ = precision_recall_curve(y, pv[m])
            ax.plot(rec, prec, color=COLOURS[m], lw=0.9, alpha=0.6,
                    label=f"{NAMES[m]} 10 d ({average_precision_score(y, pv[m]):.3f})")
        c = choice[var]
        k = c["unit_key"] or c["model"]
        p = preds[var][k]
        prec, rec, _ = precision_recall_curve(y, p)
        base = c["model"].split()[0] if c["model"].split()[0] in COLOURS else "text"
        ax.plot(rec, prec, color=COLOURS["text"], lw=2.0,
                label=f"Chosen: {c['model']}, {c['history_length_days']} d"
                      f"{', anomalies' if c['anomalies'] else ''} ({average_precision_score(y, p):.3f})")
        ax.axhline(y.mean(), color=COLOURS["chance"], ls="--", label=f"Chance ({y.mean():.3f})")
        ax.set_xlabel("Recall (share of 2019 fires found)")
        ax.set_ylabel("Precision (share of flagged samples that are fires)")
        ax.set_title(VARIANT_LABELS[var])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(fontsize=6.5, title="AUPRC", title_fontsize=7)
    fig.tight_layout()
    save_fig(fig, "pr_curves")


if __name__ == "__main__":
    main()
