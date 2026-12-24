"""Metrics and paired cluster bootstrap."""
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, roc_auc_score)


def best_f1(y, p):
    """Highest F1 over all thresholds (threshold chosen on the same data)."""
    pr, rc, _ = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    return float(np.nanmax(f))


def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    return {
        "AUPRC": float(average_precision_score(y, p)),
        "AUROC": float(roc_auc_score(y, p)),
        "F1": best_f1(y, p),
        "F1@0.5": float(f1_score(y, p >= 0.5)),
        "chance": float(y.mean()),
        "n": int(len(y)),
    }


def top_third_recall(y, p):
    """Share of fires that land in the top-scored third of samples."""
    k = int(round(len(p) / 3))
    top = np.zeros(len(p), bool)
    top[np.argsort(-p, kind="stable")[:k]] = True
    return float(top[np.asarray(y) == 1].mean()), top


def fast_ap(y, p):
    """Average precision identical to sklearn's (ties handled the same way)."""
    order = np.argsort(-p, kind="mergesort")
    y = y[order]; p = p[order]
    distinct = np.where(np.diff(p))[0]
    idx = np.r_[distinct, len(y) - 1]
    tps = np.cumsum(y)[idx]
    fps = idx + 1 - tps
    if tps[-1] == 0:
        return np.nan
    prec = tps / (tps + fps)
    rec = tps / tps[-1]
    rec_prev = np.r_[0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def cluster_bootstrap_diff(y, p_a, p_b, groups, n_boot=2000, seed=0, metric=fast_ap):
    """Paired cluster bootstrap of metric(a) - metric(b): resample whole
    pair_id groups (a fire with its controls) with replacement."""
    y = np.asarray(y); p_a = np.asarray(p_a); p_b = np.asarray(p_b)
    g_codes, g_inv = np.unique(groups, return_inverse=True)
    order = np.argsort(g_inv, kind="stable")
    starts = np.searchsorted(g_inv[order], np.arange(len(g_codes)))
    ends = np.r_[starts[1:], len(order)]
    members = [order[s:e] for s, e in zip(starts, ends)]
    rng = np.random.default_rng(seed)
    G = len(g_codes)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, G, G)
        idx = np.concatenate([members[i] for i in pick])
        diffs[b] = metric(y[idx], p_a[idx]) - metric(y[idx], p_b[idx])
    obs = metric(y, p_a) - metric(y, p_b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"observed_diff": float(obs), "boot_mean_diff": float(diffs.mean()),
            "ci95": [float(lo), float(hi)], "share_a_better": float((diffs > 0).mean()),
            "n_boot": n_boot, "n_groups": int(G)}


def _members(groups):
    g_codes, g_inv = np.unique(groups, return_inverse=True)
    order = np.argsort(g_inv, kind="stable")
    starts = np.searchsorted(g_inv[order], np.arange(len(g_codes)))
    ends = np.r_[starts[1:], len(order)]
    return [order[s:e] for s, e in zip(starts, ends)]


def boot_auprc(y, preds, groups, n_boot=2000, seed=0):
    """AUPRC of every prediction vector in preds (name -> scores) on the same
    2,000 cluster-bootstrap resamples of pair_id groups (same resampling
    scheme and seed as cluster_bootstrap_diff). Returns name -> array of
    n_boot AUPRCs; paired differences are differences of these arrays."""
    y = np.asarray(y)
    members = _members(groups)
    G = len(members)
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_boot) for k in preds}
    P = {k: np.asarray(v) for k, v in preds.items()}
    for b in range(n_boot):
        pick = rng.integers(0, G, G)
        idx = np.concatenate([members[i] for i in pick])
        yb = y[idx]
        for k, p in P.items():
            out[k][b] = fast_ap(yb, p[idx])
    return out


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5])
    return [float(lo), float(hi)]


def diff_summary(y, p_a, p_b, boot_a, boot_b):
    """Paired difference a - b from precomputed bootstrap AUPRC arrays."""
    d = boot_a - boot_b
    return {"observed_diff": float(fast_ap(np.asarray(y), np.asarray(p_a)) - fast_ap(np.asarray(y), np.asarray(p_b))),
            "boot_mean_diff": float(d.mean()), "ci95": ci(d), "share_a_better": float((d > 0).mean()),
            "n_boot": int(len(d))}
