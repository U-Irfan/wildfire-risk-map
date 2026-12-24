"""E14: weather against normal (anomalies).

For each band and day: anomaly = value - clim_mean and standardised anomaly
= anomaly / clim_sd (clim over 1991-2020, +-15 days of the sample's day of
year; sd near 0 -> missing). Channel sets: raw (baseline, from E13),
anomalies only (anomaly + standardised anomaly, 14 channels), raw +
anomalies (21 channels). Windows: 10 days and the best E13 window for that
task and model (if that is 10, only 10). Tabular models use the
representation (raw daily columns or summary features) that was best in E13
at that window. Same three tasks and LightGBM / RF / LSTM.
Hypothesis: anomalies help the 'when' task (timing) more than 'where'.

python experiments/e14_anomalies.py [--report] -> results/anomalies.json, figures/anomalies.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import COLOURS, NAMES, set_style  # noqa: E402
from wildfire.data import VARIANT_LABELS  # noqa: E402
from wildfire.evaluate import boot_auprc, ci, diff_summary  # noqa: E402
from wildfire.io import load_json, log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.longrun import run_units, ukey  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e13_history_length import aligned_preds  # noqa: E402

VARS = ["where_hist", "where", "when"]
MODELS = ["LightGBM", "RF", "LSTM"]
CHANS = ["raw", "anom", "both"]
CH_LABEL = {"raw": "raw only", "anom": "anomalies only", "both": "raw + anomalies"}


def best_rep(h, var, model, W):
    if model == "LSTM":
        return "raw"
    c = {rep: h[var][ukey(model, W, "raw", rep)]["AUPRC"] for rep in ("raw", "summary")
         if ukey(model, W, "raw", rep) in h[var]}
    return max(c, key=c.get)


def best_window(h, var, model):
    c = {}
    for W in (10, 30, 60):
        for rep in ("raw", "summary"):
            k = ukey(model, W, "raw", rep)
            if k in h[var]:
                c[W] = max(c.get(W, -1), h[var][k]["AUPRC"])
    return max(c, key=c.get)


def plan():
    h = load_json("history_length")
    us, sel = [], {}
    for var in VARS:
        for model in MODELS:
            Wb = best_window(h, var, model)
            sel.setdefault(var, {})[model] = {"best_window": Wb, "windows": sorted({10, Wb}),
                                              "rep": {W: best_rep(h, var, model, W) for W in sorted({10, Wb})}}
            for W in sorted({10, Wb}):
                rep = best_rep(h, var, model, W)
                for ch in ("anom", "both"):
                    us.append(dict(var=var, model=model, W=W, chans=ch, rep=rep))
    return us, sel


def collect(sel):
    """All E14 cells (raw from E13) with paired bootstrap vs raw."""
    h, a = load_json("history_length"), load_json("anomalies")
    out = {"selection": sel, "cells": {}}
    rows = []
    for var in VARS:
        keys = []
        for model in MODELS:
            for W in sel[var][model]["windows"]:
                rep = sel[var][model]["rep"][str(W)] if str(W) in sel[var][model]["rep"] else sel[var][model]["rep"][W]
                for ch in CHANS:
                    keys.append((model, W, ch, rep, ukey(model, W, ch, rep)))
        va, P = aligned_preds(var, [(k[0], k[4]) for k in keys])
        B = boot_auprc(va.label.values, P, va.pair_id.values)
        y = va.label.values
        for model, W, ch, rep, k in keys:
            src = h if ch == "raw" else a
            r = src.get(var, {}).get(k)
            if r is None or k not in P:
                continue
            cell = {"AUPRC": r["AUPRC"], "AUROC": r["AUROC"], "AUPRC_ci95": ci(B[k]), "rep": rep,
                    "n_inputs": r["n_inputs"], "chance": r["chance"]}
            kraw = ukey(model, W, "raw", rep)
            if ch != "raw" and kraw in P:
                cell["vs_raw"] = diff_summary(y, P[k], P[kraw], B[k], B[kraw])
            out["cells"].setdefault(var, {})[k] = cell
            d = cell.get("vs_raw")
            rows.append({"task": var, "model": NAMES[model], "window": W, "tabular inputs": rep if model != "LSTM" else "seq",
                         "channels": CH_LABEL[ch], "AUPRC": r["AUPRC"],
                         "95% interval": f"[{cell['AUPRC_ci95'][0]:.3f}, {cell['AUPRC_ci95'][1]:.3f}]",
                         "vs raw": f"{d['observed_diff']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]" if d else "",
                         "share better": f"{d['share_a_better']:.3f}" if d else ""})
    # hypothesis: gain from anomalies (best of anom / both minus raw) by task
    hyp = {}
    for var in VARS:
        for model in MODELS:
            for W in sel[var][model]["windows"]:
                rep = sel[var][model]["rep"].get(str(W), sel[var][model]["rep"].get(W))
                g = [out["cells"][var][ukey(model, W, ch, rep)]["vs_raw"]["observed_diff"]
                     for ch in ("anom", "both") if ukey(model, W, ch, rep) in out["cells"].get(var, {})]
                if g:
                    hyp.setdefault(var, {})[f"{model}|W={W}"] = max(g)
    out["hypothesis_best_gain"] = hyp
    out["hypothesis_mean_gain"] = {v: float(np.mean(list(d.values()))) for v, d in hyp.items()}
    save_json("anomalies", {**load_json("anomalies"), "summary": out})
    return out, rows


def figure(out, sel):
    plt = set_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    alpha = {"raw": 1.0, "anom": 0.55, "both": 0.3}
    hatch = {"raw": "", "anom": "//", "both": ".."}
    for ax, var in zip(axes, VARS):
        xt, xl, x = [], [], 0
        for model in MODELS:
            for W in sel[var][model]["windows"]:
                rep = sel[var][model]["rep"].get(str(W), sel[var][model]["rep"].get(W))
                for j, ch in enumerate(CHANS):
                    c = out["cells"][var].get(ukey(model, W, ch, rep))
                    if not c:
                        continue
                    ax.bar(x + j * 0.27, c["AUPRC"], 0.27, color=COLOURS[model], alpha=alpha[ch], hatch=hatch[ch],
                           edgecolor=COLOURS[model], lw=0.6,
                           yerr=[[c["AUPRC"] - c["AUPRC_ci95"][0]], [c["AUPRC_ci95"][1] - c["AUPRC"]]],
                           error_kw=dict(lw=0.8, capsize=1.5, ecolor=COLOURS["text"]))
                xt.append(x + 0.27); xl.append(f"{NAMES[model]}\n{W} d"); x += 1
        ch0 = next(iter(out["cells"][var].values()))["chance"]
        ax.axhline(ch0, color=COLOURS["chance"], ls="--", lw=0.8)
        vals = [c["AUPRC_ci95"][0] for c in out["cells"][var].values()]
        ax.set_ylim(max(ch0 - 0.01, min(vals) - 0.02), max(c["AUPRC_ci95"][1] for c in out["cells"][var].values()) + 0.01)
        ax.set_xticks(xt, xl, fontsize=7)
        ax.set_title(f"{VARIANT_LABELS[var]} (chance {ch0:.3f})")
        ax.set_ylabel("2019 AUPRC (95% interval)")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(facecolor="#999999", alpha=alpha[c], hatch=hatch[c], edgecolor="#555555",
                                  label=CH_LABEL[c]) for c in CHANS], fontsize=7, loc="upper right")
    fig.suptitle("Weather against normal: raw values vs anomalies from the 1991-2020 climatology (2019 validation)",
                 fontsize=10)
    fig.tight_layout()
    save_fig(fig, "anomalies")


def main(only_report=False, models=None):
    us, sel = plan()
    a = load_json("anomalies")
    a["selection"] = sel
    save_json("anomalies", a)
    if not only_report:
        us = [u for u in us if models is None or u["model"] in models]
        run_units("anomalies", us, log=lambda s: print(s, flush=True))
        if models is not None:
            return  # report only after every model has run (--report)
    sel = load_json("anomalies")["selection"]
    out, rows = collect(sel)
    figure(out, sel)
    hm = out["hypothesis_mean_gain"]
    log_md(f"## E14 Anomalies (weather against normal) ({stamp()}) -> results/anomalies.json, figures/anomalies.png\n\n"
           "Seed 0. 'vs raw' = paired cluster-bootstrap difference in 2019 AUPRC against raw-only inputs at the same "
           "window and representation (2,000 resamples, 95% interval). Windows: 10 days and the best E13 window per "
           "task and model; tabular inputs = the E13-best representation at that window.\n\n"
           + md_table(rows, ["task", "model", "window", "tabular inputs", "channels", "AUPRC", "95% interval", "vs raw",
                             "share better"])
           + "\n\nHypothesis check (mean over models and windows of the best anomaly gain vs raw): "
           + ", ".join(f"{v} {g:+.4f}" for v, g in hm.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--models", nargs="*", default=None,
                    help="run only these models (deep and tabular models run in separate processes: "
                         "LightGBM's and PyTorch's OpenMP threads slow each other down in one process)")
    a = ap.parse_args()
    main(a.report, a.models)
