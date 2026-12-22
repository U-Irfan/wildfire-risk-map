"""Calibration helpers.

Training uses 1 fire : 2 no-fire samples, so a model's score is (at best)
the probability of a fire in that 1:2 world, not the real chance of a fire
in a cell on a day. Prior correction (Dal Pozzolo et al. 2015):

    p' = beta * p / (beta * p - p + 1)

with beta = the rate at which no-fire samples were kept relative to fires,
i.e. beta = (real odds of a fire) / (odds in the training sample)
          = (pi / (1 - pi)) / (s / (1 - s)),
pi = real base rate per cell-day, s = fire share in training (1/3).
p = s maps to p' = pi.
"""
import numpy as np


def beta_from_rates(pi, s=1 / 3):
    return (pi / (1 - pi)) / (s / (1 - s))


def prior_correct(p, pi, s=1 / 3):
    b = beta_from_rates(pi, s)
    p = np.asarray(p, float)
    return b * p / (b * p - p + 1)


def reliability(y, p, n_bins=10, strategy="uniform"):
    y = np.asarray(y); p = np.asarray(p)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append({"bin_lo": float(edges[b]), "bin_hi": float(edges[b + 1]), "n": int(m.sum()),
                     "mean_score": float(p[m].mean()), "fire_share": float(y[m].mean())})
    ece = sum(r["n"] * abs(r["mean_score"] - r["fire_share"]) for r in rows) / len(y)
    brier = float(np.mean((p - y) ** 2))
    return rows, float(ece), brier
