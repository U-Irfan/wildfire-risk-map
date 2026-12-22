"""2019 predictions saved by E0/E1/E2, aligned to the 2019 rows of a task."""
import numpy as np

from .data import VARIANTS, load_task
from .io import load_json, load_preds

ALL_MODELS = ["LR", "RF", "LightGBM", "LSTM", "GRU", "TCN", "Transformer"]
DEEP = ["LSTM", "GRU", "TCN", "Transformer"]


def val_frame(var):
    df = load_task(VARIANTS[var][0])
    return df[df.split == "val"].reset_index(drop=True)


def aligned(var, models=ALL_MODELS):
    va = val_frame(var)
    preds = {}
    for m in models:
        r = load_preds(var, m)
        if r is None:
            continue
        s = dict(zip(r[0], r[1]))
        preds[m] = np.array([s[i] for i in va.sample_id])
    return va, preds


def best_deep(var):
    """Deep architecture with the highest mean 2019 AUPRC over 3 seeds (E2)."""
    d = load_json("deep").get(var, {})
    cands = {a: r["AUPRC_mean"] for a, r in d.items() if "AUPRC_mean" in r}
    return max(cands, key=cands.get) if cands else "LSTM"
