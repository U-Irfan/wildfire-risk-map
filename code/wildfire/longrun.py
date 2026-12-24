"""Shared runner for the long-history / anomaly experiments (E13-E16).

A unit = (variant, model, window W, channels, representation, seed). Each
finished unit is saved to its results JSON at once (with its 2019
predictions in cache/preds), so a restart loses at most the running unit.

Settings (chosen on 2019 only, as before):
- LightGBM: the E1 grid (num_leaves 15/31/63 x learning rate 0.03/0.1),
  number of trees by early stopping on 2019 AUPRC, re-tuned for every input
  set. Seeds > 0 (E15 ensembles) use the seed-0 tuned leaves / rate with
  row and column subsampling (0.8 / 0.8) so that seeds differ; seed 0 of the
  ensemble is run the same way.
- RF: depth chosen in E0 for the variant (not re-tuned), 300 trees.
- LSTM: E2 tuned config for the variant; epoch by early stopping on 2019.
"""
import time

import numpy as np

from . import longhist
from .data import VARIANTS, fixed_inputs
from .evaluate import metrics
from .io import load_json, save_json, save_preds
from .models import LGB_GRID, make

TAB = ("LightGBM", "RF")
BAG = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.8)


def ukey(model, W, chans, rep, seed=0, bag=False):
    return f"{model}|W={W}|ch={chans}|rep={rep}|seed={seed}" + ("|bag" if bag else "")


def ptag(key):
    return "v3_" + key.replace("|", "_").replace("=", "")


_ARR = {}


def arrays(var, W, chans, rep):
    k = (var, W, chans, "summary" if rep == "summary" else "seq")
    if k not in _ARR:
        _ARR.clear()  # keep one input set in memory (7 GB machine)
        task, hist = VARIANTS[var]
        _ARR[k] = longhist.split(task, fixed_inputs(hist), W, chans, k[3])
    return _ARR[k]


def lstm_cfg(var):
    return dict(load_json("deep")[var]["LSTM"]["best_config"])


def rf_cfg(var):
    return dict(load_json("reproduction")[var]["RF"]["best_config"])


def fit_unit(var, model, W, chans, rep, seed=0, bag=False, lgb_cfg=None, log=print):
    """Fit one unit; returns (result dict, 2019 predictions, fitted model)."""
    tr, va = arrays(var, W, chans, rep)
    t0 = time.time()
    res = {"variant": var, "model": model, "W": W, "chans": chans, "rep": rep, "seed": seed,
           "n_inputs": int(tr.flat.shape[1]) if model in TAB else
           [int(tr.seq.shape[1]), int(tr.seq.shape[2]), int(tr.fixed.shape[1])]}
    if model == "LightGBM":
        if lgb_cfg is None:
            grid = []
            best = None
            for cfg in LGB_GRID:
                m = make("LightGBM", seed=seed, **cfg, **(BAG if bag else {})).fit(tr, va)
                p = m.predict(va)
                ap = metrics(va.y, p)["AUPRC"]
                grid.append({"config": cfg, "val_AUPRC": ap, "best_iteration": m.best_iteration})
                if best is None or ap > best[0]:
                    best = (ap, cfg, m, p)
            _, cfg, m, p = best
            res["grid"] = grid
        else:
            cfg = dict(lgb_cfg)
            m = make("LightGBM", seed=seed, **cfg, **(BAG if bag else {})).fit(tr, va)
            p = m.predict(va)
        res["config"] = cfg
        res["best_iteration"] = int(m.best_iteration)
    elif model == "RF":
        cfg = rf_cfg(var)
        m = make("RF", random_state=seed, **cfg).fit(tr, va)
        p = m.predict(va)
        res["config"] = cfg
    else:
        cfg = lstm_cfg(var)
        m = make(model, seed=seed, **cfg).fit(tr, va)
        p = m.predict(va)
        res["config"] = cfg
        res["best_epoch"] = int(m.best_epoch)
        res["val_curve"] = [float(x) for x in m.history]
    res.update(metrics(va.y, p))
    res["seconds"] = round(time.time() - t0, 1)
    return res, p, m


def run_units(json_name, units, log=print):
    """units: list of dicts with keys var, model, W, chans, rep, [seed, bag,
    lgb_cfg]. Skips units already in results/<json_name>.json."""
    out = load_json(json_name)
    # group by input set so arrays are built once
    first = {}
    for i, u in enumerate(units):
        first.setdefault(u["var"], i)
    order = sorted(range(len(units)), key=lambda i: (first[units[i]["var"]], units[i]["W"], units[i]["chans"],
                                                      units[i]["rep"] == "summary", i))
    for i in order:
        u = units[i]
        seed, bag = u.get("seed", 0), u.get("bag", False)
        k = ukey(u["model"], u["W"], u["chans"], u["rep"], seed, bag)
        if k in out.get(u["var"], {}):
            continue
        lgb_cfg = u.get("lgb_cfg")
        if callable(lgb_cfg):
            lgb_cfg = lgb_cfg(out)
        r, p, _ = fit_unit(u["var"], u["model"], u["W"], u["chans"], u["rep"], seed, bag, lgb_cfg, log)
        tr, va = arrays(u["var"], u["W"], u["chans"], u["rep"])
        save_preds(u["var"], u["model"], va.meta.sample_id.to_numpy(), p, tag=ptag(k))
        out = load_json(json_name)
        out.setdefault(u["var"], {})[k] = r
        save_json(json_name, out)
        log(f"{u['var']} {k}: AUPRC {r['AUPRC']:.4f} AUROC {r['AUROC']:.4f} ({r['seconds']:.0f}s)"
            + (f" cfg {r.get('config')} it {r.get('best_iteration')}" if u["model"] == "LightGBM" else "")
            + (f" ep {r.get('best_epoch')}" if "best_epoch" in r else ""))
    return load_json(json_name)
