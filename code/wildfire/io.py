"""Saving results, predictions and the running log."""
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .config import CACHE, FIGURES, RESULTS, WORK

REPO_CODE = Path(__file__).resolve().parents[1]
PRED_DIR = CACHE / "preds"
PRED_DIR.mkdir(parents=True, exist_ok=True)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def load_json(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_json(name, obj):
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(_clean(obj), indent=2))
    dst = REPO_CODE / "results"
    dst.mkdir(exist_ok=True)
    shutil.copy(p, dst / p.name)
    return p


def save_fig(fig, name):
    p = FIGURES / f"{name}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    dst = REPO_CODE / "figures"
    dst.mkdir(exist_ok=True)
    shutil.copy(p, dst / p.name)
    return p


def save_preds(variant, model, sample_ids, p, tag=""):
    f = PRED_DIR / f"{variant}__{model}{('__' + tag) if tag else ''}.npz"
    np.savez(f, sample_id=np.asarray(sample_ids), p=np.asarray(p, np.float64))


def load_preds(variant, model, tag=""):
    f = PRED_DIR / f"{variant}__{model}{('__' + tag) if tag else ''}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return z["sample_id"], z["p"]


def log_md(text):
    p = WORK / "RESULTS.md"
    with open(p, "a") as fh:
        fh.write(text.rstrip() + "\n\n")


def md_table(rows, cols, fmt=None):
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                v = format(v, fmt.get(c, ".4f"))
            cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def stamp():
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
