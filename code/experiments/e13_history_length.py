"""E13: history length, 10 vs 30 vs 60 days of the 7 ERA5-Land bands.

Three tasks (where + history + block, where, when) x windows 10/30/60.
Models: LightGBM and RF on the raw daily columns (W x 7, day-major) and on
compact summary features (longhist.summary), LSTM on the W-day sequence.
All windows come from the new 60-day pull (d50-d59 = the old 10 days,
checked in e13_check_data.py). Settings as in wildfire/longrun.py (chosen on
2019; 2020 never loaded). 95% intervals: cluster bootstrap over pair_id
(2,000 resamples).

python experiments/e13_history_length.py [--report] -> results/history_length.json,
figures/history_length.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import COLOURS, NAMES, set_style  # noqa: E402
from wildfire.data import VARIANT_LABELS  # noqa: E402
from wildfire.evaluate import boot_auprc, ci  # noqa: E402
from wildfire.io import load_json, load_preds, log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.longrun import ptag, run_units, ukey  # noqa: E402
from wildfire.preds import val_frame  # noqa: E402

VARS = ["where_hist", "where", "when"]
WINDOWS = [10, 30, 60]
SERIES = [("LightGBM", "raw"), ("LightGBM", "summary"), ("RF", "raw"), ("RF", "summary"), ("LSTM", "raw")]
OLD = {"where_hist": {"LightGBM": 0.6528, "RF": 0.6441, "LSTM": 0.6426},
       "where": {"LightGBM": 0.5501, "RF": 0.5385, "LSTM": 0.5373},
       "when": {"LightGBM": 0.4807, "RF": 0.4804, "LSTM": 0.4897}}


def units():
    us = []
    for var in VARS:
        for W in WINDOWS:
            for model, rep in SERIES:
                us.append(dict(var=var, model=model, W=W, chans="raw", rep=rep))
    return us


def aligned_preds(var, keys):
    va = val_frame(var)
    out = {}
    for model, k in keys:
        r = load_preds(var, model, tag=ptag(k))
        if r is None:
            continue
        s = dict(zip(r[0], r[1]))
        out[k] = np.array([s[i] for i in va.sample_id])
    return va, out


def add_intervals(json_name, var_list):
    """95% cluster-bootstrap intervals of AUPRC for every unit (same resamples)."""
    res = load_json(json_name)
    for var in var_list:
        keys = [(r["model"], k) for k, r in res.get(var, {}).items()]
        va, P = aligned_preds(var, keys)
        B = boot_auprc(va.label.values, P, va.pair_id.values)
        for k, b in B.items():
            res[var][k]["AUPRC_ci95"] = ci(b)
    save_json(json_name, res)
    return res


def label(model, rep):
    return f"{NAMES[model]}{' (summary)' if rep == 'summary' else ''}"


def report(res):
    rows = []
    for var in VARS:
        for model, rep in SERIES:
            row = {"task": var, "model": label(model, rep)}
            for W in WINDOWS:
                r = res.get(var, {}).get(ukey(model, W, "raw", rep))
                if r:
                    row[f"{W} d"] = f"{r['AUPRC']:.4f} [{r['AUPRC_ci95'][0]:.3f}, {r['AUPRC_ci95'][1]:.3f}]"
                    row[f"n in {W}"] = r["n_inputs"] if model != "LSTM" else "x".join(map(str, r["n_inputs"]))
            row["v2 (10 d)"] = f"{OLD[var][model]:.4f}" if rep == "raw" else ""
            any_r = next(iter(res[var].values()))
            row["chance"] = f"{any_r['chance']:.4f}"
            rows.append(row)
    plt = set_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=False)
    styles = {"raw": "-", "summary": "--"}
    for ax, var in zip(axes, VARS):
        for j, (model, rep) in enumerate(SERIES):
            xs, ys, lo, hi = [], [], [], []
            for W in WINDOWS:
                r = res.get(var, {}).get(ukey(model, W, "raw", rep))
                if r:
                    xs.append(W + (j - 2) * 0.8); ys.append(r["AUPRC"])
                    lo.append(r["AUPRC"] - r["AUPRC_ci95"][0]); hi.append(r["AUPRC_ci95"][1] - r["AUPRC"])
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o" + styles[rep], ms=4, lw=1.2, capsize=2,
                        color=COLOURS[model], mfc="white" if rep == "summary" else COLOURS[model],
                        label=label(model, rep))
        ch = next(iter(res[var].values()))["chance"]
        ax.set_title(f"{VARIANT_LABELS[var]} (chance {ch:.3f})")
        ax.set_xticks(WINDOWS, [f"{w} days" for w in WINDOWS])
        ax.set_xlabel("Weather history before the day")
        ax.set_ylabel("2019 AUPRC (95% interval)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("History length: 2019 validation AUPRC by number of days of ERA5-Land weather", fontsize=10)
    fig.tight_layout()
    save_fig(fig, "history_length")
    cols = ["task", "model"] + [c for W in WINDOWS for c in (f"{W} d", f"n in {W}")] + ["v2 (10 d)", "chance"]
    log_md(f"## E13 History length 10 / 30 / 60 days ({stamp()}) -> results/history_length.json, "
           "figures/history_length.png\n\n2019 AUPRC [95% cluster-bootstrap interval, 2,000 resamples of pair_id]. "
           "Seed 0. LightGBM re-tuned on 2019 per input set (E1 grid + early stopping); RF depth from E0; LSTM E2 "
           "config with early stopping. 'n in W' = number of inputs (LSTM: days x channels x fixed). "
           "v2 = earlier 10-day result on the old feature file.\n\n" + md_table(rows, cols))


def main(only_report=False, models=None):
    if not only_report:
        us = [u for u in units() if models is None or u["model"] in models]
        run_units("history_length", us, log=lambda s: print(s, flush=True))
        if models is not None:
            return  # report only after every model has run (--report)
    res = add_intervals("history_length", VARS)
    report(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--models", nargs="*", default=None,
                    help="run only these models (deep and tabular models run in separate processes: "
                         "LightGBM's and PyTorch's OpenMP threads slow each other down in one process)")
    a = ap.parse_args()
    main(a.report, a.models)
