"""E3: paired cluster bootstrap of 2019 AUPRC differences.

Resamples pair_id groups (a fire together with its controls) with
replacement, 2,000 times, and recomputes AUPRC for both models on the same
resample. Comparisons: each deep model - RF, LightGBM - RF, each deep
model - LightGBM, and RF - LR. Uses the seed-0 predictions of each model's
selected config (E0/E1/E2). Because that config was picked on 2019 from
several, the same tests are repeated for the untuned E0 LSTM config and for
the mean prediction of the 3 seeds of each best config.

python experiments/e3_significance.py -> results/significance.json
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.data import VARIANTS  # noqa: E402
from wildfire.preds import DEEP, aligned  # noqa: E402
from wildfire.evaluate import cluster_bootstrap_diff, fast_ap  # noqa: E402
from wildfire.io import load_json, load_preds, log_md, md_table, save_json, stamp  # noqa: E402

def main():
    out, rows = {}, []
    for var in VARIANTS:
        va, preds = aligned(var)
        y, g = va.label.values, va.pair_id.values
        deep = load_json("deep").get(var, {})
        # Selection-bias checks: the seed-0 best config was chosen on 2019 out
        # of several configs, so also test (a) the untuned E0 LSTM config and
        # (b) the mean prediction of the 3 seeds of each best config.
        extra = {}
        r0 = load_preds(var, "LSTM", tag="dropout=0.2,hidden=64,layers=1|seed=0")
        if r0 is not None:
            extra["LSTM (E0 config, untuned)"] = r0
        for d in DEEP:
            if d in deep and "best_config" in deep[d]:
                k = ",".join(f"{a}={b}" for a, b in sorted(deep[d]["best_config"].items()))
                runs = [load_preds(var, d, tag=f"{k}|seed={s}") for s in (0, 1, 2)]
                if all(r is not None for r in runs):
                    extra[f"{d} (3-seed mean)"] = (runs[0][0], np.mean([r[1] for r in runs], 0))
        for name, (sid, p) in extra.items():
            m = dict(zip(sid, p))
            preds[name] = np.array([m[i] for i in va.sample_id])
        pairs = [(d, "RF") for d in DEEP] + [("LightGBM", "RF")] + \
                [(d, "LightGBM") for d in DEEP] + [("RF", "LR")] + \
                [(e, "RF") for e in extra] + [(e, "LightGBM") for e in extra]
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
