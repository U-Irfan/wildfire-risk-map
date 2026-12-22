"""E2: deep model family on the three task variants.

LSTM tuning (6 configs), GRU (2), temporal CNN (3), Transformer (2), all
with the LSTM's head and training recipe (Adam 1e-3, batch 256, <=60 epochs,
early stopping patience 6 on 2019 AUPRC). Configs are compared on seed 0;
the best config of each architecture is then re-run with seeds 1 and 2 and
reported as mean +- sd over seeds 0-2. Resumable: finished runs are skipped.

python experiments/e2_deep.py [--variants where where_hist when] [--archs LSTM GRU TCN Transformer]
-> results/deep.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.data import VARIANTS, get_split  # noqa: E402
from wildfire.evaluate import metrics  # noqa: E402
from wildfire.io import load_json, log_md, md_table, save_json, save_preds, stamp  # noqa: E402
from wildfire.models import Deep  # noqa: E402

CONFIGS = {
    "LSTM": [dict(hidden=64, layers=1, dropout=0.2), dict(hidden=32, layers=1, dropout=0.2),
             dict(hidden=128, layers=1, dropout=0.2), dict(hidden=64, layers=2, dropout=0.2),
             dict(hidden=64, layers=1, dropout=0.4), dict(hidden=128, layers=2, dropout=0.4)],
    "GRU": [dict(hidden=64, layers=1, dropout=0.2), dict(hidden=128, layers=1, dropout=0.2)],
    "TCN": [dict(channels=32, layers=2, dropout=0.2), dict(channels=64, layers=2, dropout=0.2),
            dict(channels=64, layers=3, dropout=0.2)],
    "Transformer": [dict(d_model=32, heads=2, layers=2, dropout=0.2),
                    dict(d_model=64, heads=2, layers=2, dropout=0.2)],
}
SEEDS = [0, 1, 2]


def key(cfg):
    return ",".join(f"{k}={v}" for k, v in sorted(cfg.items()))


def run(arch, cfg, seed, tr, va):
    m = Deep(arch=arch, seed=seed, **cfg).fit(tr, va)
    p = m.predict(va)
    r = metrics(va.y, p)
    r.update(best_epoch=m.best_epoch, epochs_run=len(m.history), val_curve=m.history,
             seconds=round(m.train_seconds, 1))
    return r, p


def main(variants, archs):
    out = load_json("deep")
    for var in variants:
        task, hist = VARIANTS[var]
        tr, va = get_split(task, hist)
        for arch in archs:
            d = out.setdefault(var, {}).setdefault(arch, {"runs": {}})
            for cfg in CONFIGS[arch]:
                k = f"{key(cfg)}|seed=0"
                if k in d["runs"]:
                    continue
                r, p = run(arch, cfg, 0, tr, va)
                d["runs"][k] = r
                save_preds(var, arch, va.meta.sample_id, p, tag=f"{key(cfg)}|seed=0")
                print(f"{var} {arch} {k}: AUPRC {r['AUPRC']:.4f} ep {r['best_epoch']} "
                      f"({r['seconds']}s)", flush=True)
                save_json("deep", out)
            best_cfg = max(CONFIGS[arch], key=lambda c: d["runs"][f"{key(c)}|seed=0"]["AUPRC"])
            d["best_config"] = best_cfg
            for seed in SEEDS[1:]:
                k = f"{key(best_cfg)}|seed={seed}"
                if k in d["runs"]:
                    continue
                r, p = run(arch, best_cfg, seed, tr, va)
                d["runs"][k] = r
                save_preds(var, arch, va.meta.sample_id, p, tag=f"{key(best_cfg)}|seed={seed}")
                print(f"{var} {arch} {k}: AUPRC {r['AUPRC']:.4f} ep {r['best_epoch']}", flush=True)
                save_json("deep", out)
            seeds = [d["runs"][f"{key(best_cfg)}|seed={s}"] for s in SEEDS]
            for mname in ("AUPRC", "AUROC", "F1"):
                vals = [s[mname] for s in seeds]
                d[f"{mname}_mean"] = float(np.mean(vals))
                d[f"{mname}_sd"] = float(np.std(vals, ddof=1))
            d["AUPRC_seed0"] = seeds[0]["AUPRC"]
            d["chance"] = seeds[0]["chance"]
            # seed-0 predictions of the best config = the model used in E3
            from wildfire.io import load_preds
            sid, p = load_preds(var, arch, tag=f"{key(best_cfg)}|seed=0")
            save_preds(var, arch, sid, p)
            save_json("deep", out)
    rows = []
    for var in out:
        for arch, d in out[var].items():
            if "AUPRC_mean" not in d:
                continue
            rows.append({"variant": var, "model": arch, "best config": key(d["best_config"]),
                         "AUPRC seed0": d["AUPRC_seed0"],
                         "AUPRC mean+-sd (3 seeds)": f"{d['AUPRC_mean']:.4f} +- {d['AUPRC_sd']:.4f}",
                         "AUROC mean": d["AUROC_mean"], "chance": d["chance"]})
            for k, r in d["runs"].items():
                pass
    cfg_rows = [{"variant": v, "model": a, "run": k, "AUPRC": r["AUPRC"], "best epoch": r["best_epoch"]}
                for v in out for a, d in out[v].items() for k, r in d["runs"].items()]
    log_md(f"## E2 Deep models ({stamp()}) -> results/deep.json\n\n"
           + md_table(rows, ["variant", "model", "best config", "AUPRC seed0",
                             "AUPRC mean+-sd (3 seeds)", "AUROC mean", "chance"])
           + "\n\nAll runs:\n\n" + md_table(cfg_rows, ["variant", "model", "run", "AUPRC", "best epoch"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--archs", nargs="+", default=list(CONFIGS))
    a = ap.parse_args()
    main(a.variants, a.archs)
