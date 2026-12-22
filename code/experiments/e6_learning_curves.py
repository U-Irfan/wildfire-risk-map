"""E6: learning curves.

Training fires subsampled to about 1k, 2k, 5k, 10k and all 18,670 (by
pair_id, so each fire keeps its own controls); 3 random subsamples for
each smaller size. Scaling refit on each subsample. LR / RF with the E0
settings; LSTM with the E0 config and early stopping on 2019 (the same
model-selection role 2019 plays in E0). Scored on all of 2019.

python experiments/e6_learning_curves.py -> results/learning_curves.json, figures/learning_curves.png
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import COLOURS, NAMES, set_style  # noqa: E402
from wildfire.data import VARIANT_LABELS, VARIANTS, build_arrays, fixed_inputs, load_task  # noqa: E402
from wildfire.evaluate import metrics  # noqa: E402
from wildfire.io import load_json, log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.models import make  # noqa: E402
from wildfire.settings import chosen  # noqa: E402

SIZES = [1000, 2000, 5000, 10000, None]  # None = all training fires
MODELS = ["LR", "RF", "LSTM"]
VARS = ["where", "when"]


def main():
    out = load_json("learning_curves")
    for var in VARS:
        task, hist = VARIANTS[var]
        df = load_task(task)
        tr_all = (df.split == "train").to_numpy()
        va = (df.split == "val").to_numpy()
        pairs = np.unique(df.pair_id[tr_all & (df.label == 1)])
        for size in SIZES:
            reps = [0] if size is None else [0, 1, 2]
            n_fires = len(pairs) if size is None else size
            for rep in reps:
                key = f"{n_fires}|rep{rep}"
                if all(key in out.get(var, {}).get(m, {}) for m in MODELS):
                    continue
                if size is None:
                    tr = tr_all
                else:
                    rng = np.random.default_rng(1000 * rep + size)
                    pick = rng.choice(pairs, size, replace=False)
                    tr = tr_all & df.pair_id.isin(pick).to_numpy()
                a = build_arrays(df, tr, fixed_cols=fixed_inputs(hist))
                A, V = a.subset(np.where(tr)[0]), a.subset(np.where(va)[0])
                for m in MODELS:
                    if key in out.get(var, {}).get(m, {}):
                        continue
                    model = make(m, **chosen(var, m)).fit(A, V)
                    r = metrics(V.y, model.predict(V))
                    r["n_train_fires"] = int(A.y.sum())
                    r["n_train_samples"] = int(len(A.y))
                    if hasattr(model, "best_epoch"):
                        r["best_epoch"] = model.best_epoch
                    out.setdefault(var, {}).setdefault(m, {})[key] = r
                    print(var, key, m, f"{r['AUPRC']:.4f}", flush=True)
                    save_json("learning_curves", out)
    rows = []
    summary = {}
    for var in VARS:
        for m in MODELS:
            by = {}
            for k, r in out[var][m].items():
                by.setdefault(int(k.split("|")[0]), []).append(r["AUPRC"])
            summary.setdefault(var, {})[m] = {
                str(n): {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                         "n_reps": len(v)} for n, v in sorted(by.items())}
            row = {"variant": var, "model": m}
            for n, d in summary[var][m].items():
                row[n] = f"{d['mean']:.4f} +- {d['sd']:.4f}" if d["n_reps"] > 1 else f"{d['mean']:.4f}"
            rows.append(row)
    out["summary"] = summary
    save_json("learning_curves", out)

    plt = set_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, var in zip(axes, VARS):
        for m in MODELS:
            s = summary[var][m]
            ns = [int(n) for n in s]
            mu = np.array([s[str(n)]["mean"] for n in ns])
            sd = np.array([s[str(n)]["sd"] for n in ns])
            ax.errorbar(ns, mu, yerr=sd, fmt="o-", color=COLOURS[m], capsize=3, label=NAMES[m])
        ch = next(iter(out[var]["RF"].values()))["chance"]
        ax.axhline(ch, color=COLOURS["chance"], ls="--", label="Chance")
        ax.set_xscale("log")
        ax.set_xlabel("Training fires (log scale; each with its controls)")
        ax.set_ylabel("2019 AUPRC")
        ax.set_title(VARIANT_LABELS[var])
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "learning_curves")
    cols = ["variant", "model"] + list(next(iter(summary["where"].values())).keys())
    log_md(f"## E6 Learning curves ({stamp()}) -> results/learning_curves.json, figures/learning_curves.png\n\n"
           "Columns = number of training fires; mean +- sd over 3 subsamples (1 run for all fires).\n\n"
           + md_table(rows, cols))


if __name__ == "__main__":
    main()
