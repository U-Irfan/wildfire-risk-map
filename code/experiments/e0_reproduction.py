"""E0: reproduce the original 2019 results (LR, RF, LSTM) for the three
task variants: where (conditions only), where + history, when (same place).

python experiments/e0_reproduction.py [--models LR RF LSTM]
Writes results/reproduction.json and caches 2019 predictions.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.data import VARIANTS, get_split  # noqa: E402
from wildfire.evaluate import metrics  # noqa: E402
from wildfire.io import (load_json, load_preds, log_md, md_table,  # noqa: E402
                         save_json, save_preds, stamp)
from wildfire.models import LR_GRID, RF_GRID, tune  # noqa: E402

TARGETS = {  # 2019 AUPRC from results_overnight.csv
    "where": {"LR": 0.4306, "RF": 0.5385, "LSTM": 0.5357},
    "where_hist": {"LR": 0.6102, "RF": 0.6441, "LSTM": 0.6367},
    "when": {"LR": 0.4697, "RF": 0.4804, "LSTM": 0.4882},
}
GRIDS = {"LR": LR_GRID, "RF": RF_GRID, "LSTM": [dict(hidden=64, layers=1, dropout=0.2, seed=0)]}


def main(models, variants):
    out = load_json("reproduction")
    rows = []
    for var in variants:
        task, hist = VARIANTS[var]
        tr, va = get_split(task, hist)
        print(f"{var}: train {tr.flat.shape}, val {va.flat.shape}", flush=True)
        for name in models:
            if name in out.get(var, {}) and load_preds(var, name) is not None:
                continue  # finished before a restart
            cfg, m, p, table = tune(name, GRIDS[name], tr, va)
            r = metrics(va.y, p)
            r.update(best_config=cfg, grid=table, target_AUPRC=TARGETS[var][name],
                     n_fixed=tr.fixed.shape[1], fixed_inputs=tr.fixed_cols)
            if hasattr(m, "best_epoch"):
                r["best_epoch"] = m.best_epoch
                r["val_curve"] = m.history
            out.setdefault(var, {})[name] = r
            save_preds(var, name, va.meta.sample_id, p)
            save_json("reproduction", out)
    for var in out:
        for name, r in out[var].items():
            rows.append({"variant": var, "model": name, "AUPRC": r["AUPRC"],
                         "target": r["target_AUPRC"], "gap": r["AUPRC"] - r["target_AUPRC"],
                         "AUROC": r["AUROC"], "F1": r["F1"], "chance": r["chance"],
                         "n": r["n"], "best": str(r["best_config"])})
    log_md(f"## E0 Reproduction ({stamp()}) -> results/reproduction.json\n\n"
           "F1 = best F1 over thresholds (matches the original F1 values).\n\n"
           + md_table(rows, ["variant", "model", "AUPRC", "target", "gap", "AUROC", "F1",
                             "chance", "n", "best"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["LR", "RF", "LSTM"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a = ap.parse_args()
    main(a.models, a.variants)
