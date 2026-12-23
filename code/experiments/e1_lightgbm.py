"""E1: LightGBM baseline on all three task variants.

Grid: num_leaves {15, 31, 63} x learning_rate {0.03, 0.1}; up to 2000
trees with early stopping (100 rounds) on 2019 AUPRC. 2019 therefore picks
both the config and the number of trees, the same role it plays for the
other models (C for LR, depth for RF, epoch for the deep models).

python experiments/e1_lightgbm.py   -> results/lightgbm.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.data import VARIANTS, get_split  # noqa: E402
from wildfire.evaluate import metrics  # noqa: E402
from wildfire.io import load_json, load_preds, log_md, md_table, save_json, save_preds, stamp  # noqa: E402
from wildfire.models import LGB_GRID, tune  # noqa: E402


def main(variants):
    out, rows = load_json("lightgbm"), []
    rep = load_json("reproduction")
    for var in variants:
        if var in out and load_preds(var, "LightGBM") is not None:
            continue  # finished before a restart
        task, hist = VARIANTS[var]
        tr, va = get_split(task, hist)
        cfg, m, p, table = tune("LightGBM", LGB_GRID, tr, va)
        r = metrics(va.y, p)
        r.update(best_config=cfg, best_iteration=m.best_iteration, grid=table)
        out[var] = r
        save_preds(var, "LightGBM", va.meta.sample_id, p)
        save_json("lightgbm", out)
        r["fixed_inputs"] = tr.fixed_cols
        out[var] = r
        save_json("lightgbm", out)
    for var, r in out.items():
        rf = rep.get(var, {}).get("RF", {}).get("AUPRC", float("nan"))
        rows.append({"variant": var, "AUPRC": r["AUPRC"], "RF AUPRC": rf,
                     "AUROC": r["AUROC"], "F1": r["F1"], "chance": r["chance"],
                     "best": f"{r['best_config']}, trees={r['best_iteration']}"})
    log_md(f"## E1 LightGBM ({stamp()}) -> results/lightgbm.json\n\n"
           "Early stopping on 2019 AUPRC (2019 = model-selection year, as for all models).\n\n"
           + md_table(rows, ["variant", "AUPRC", "RF AUPRC", "AUROC", "F1", "chance", "best"]))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    main(ap.parse_args().variants)
