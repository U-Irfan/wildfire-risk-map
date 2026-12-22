"""E3: paired cluster bootstrap of 2019 AUPRC differences.

Resamples pair_id groups (a fire together with its controls) with
replacement, 2,000 times, and recomputes AUPRC for both models on the same
resample. Comparisons: each deep model - RF, LightGBM - RF, each deep
model - LightGBM, and RF - LR. Uses the seed-0 predictions of each model's
selected config (E0/E1/E2).

python experiments/e3_significance.py -> results/significance.json
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.data import VARIANTS, load_task  # noqa: E402
from wildfire.evaluate import cluster_bootstrap_diff, fast_ap  # noqa: E402
from wildfire.io import load_preds, log_md, md_table, save_json, stamp  # noqa: E402

DEEP = ["LSTM", "GRU", "TCN", "Transformer"]


def aligned(var):
    df = load_task(VARIANTS[var][0])
    va = df[df.split == "val"].reset_index(drop=True)
    preds = {}
    for m in ["LR", "RF", "LightGBM"] + DEEP:
        r = load_preds(var, m)
        if r is None:
            continue
        sid, p = r
        s = dict(zip(sid, p))
        preds[m] = np.array([s[i] for i in va.sample_id])
    return va, preds


def main():
    out, rows = {}, []
    for var in VARIANTS:
        va, preds = aligned(var)
        y, g = va.label.values, va.pair_id.values
        pairs = [(d, "RF") for d in DEEP] + [("LightGBM", "RF")] + \
                [(d, "LightGBM") for d in DEEP] + [("RF", "LR")]
        out[var] = {"AUPRC": {m: fast_ap(y, p) for m, p in preds.items()}, "diffs": {}}
        for a, b in pairs:
            if a not in preds or b not in preds:
                continue
            r = cluster_bootstrap_diff(y, preds[a], preds[b], g, n_boot=2000, seed=0)
            out[var]["diffs"][f"{a} - {b}"] = r
            rows.append({"variant": var, "comparison": f"{a} - {b}", "diff": r["observed_diff"],
                         "boot mean": r["boot_mean_diff"],
                         "95% CI": f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]",
                         "share first better": r["share_a_better"]})
            print(rows[-1], flush=True)
        save_json("significance", out)
    log_md(f"## E3 Significance: paired cluster bootstrap, 2,000 resamples of pair_id groups ({stamp()}) "
           "-> results/significance.json\n\n"
           + md_table(rows, ["variant", "comparison", "diff", "boot mean", "95% CI", "share first better"],
                      fmt={"diff": "+.4f", "boot mean": "+.4f", "share first better": ".3f"}))


if __name__ == "__main__":
    main()
