"""E19: per-cell-day explanations of the random-forest map model (October 2019).

The app uses the best v3 random forest for the daily map (E17b: it ranks the
October 2019 cell-days better than the 2019-chosen LightGBM). This script
computes exact TreeSHAP values (shap.TreeExplainer, path-dependent, no
background data) for that RF on all 155,093 cell-days, sums them into the
same input groups as E18 and keeps the 5 groups with the largest absolute
contribution per cell-day, with sign.

Units: for a scikit-learn random forest TreeSHAP explains the predicted
probability of the raw (1 fire : 2 no-fire) score, so base_value,
model_output and the contributions are in probability units, not log-odds
(E18, LightGBM, is in log-odds). Otherwise the output has the E18 layout.

Steps (each resumable; run them in order, every step skips finished work):
  --fit       refit the RF (same inputs, depth, trees and seed as E17b) and
              check its map predictions equal the cached E17b predictions
  --time N    time TreeSHAP on N map rows and extrapolate to all rows
  --reduce K  (only if the full forest is too slow) RF with the first K
              trees: refit with n_estimators=K, same seed, check it equals
              the first K trees of the full forest, and compare its map
              metrics with the full RF (must be within 0.005)
  --run       SHAP in chunks of 5,000 rows, each chunk saved on its own
              (cache/shap_rf/), using the full forest or the --reduce one
  --assemble  additivity check, results/map_oct2019_shap_top5_rf.csv.gz and
              results/map_oct2019_shap_rf.json

python experiments/e19_map_shap_rf.py --fit | --time 500 | --reduce K | --run | --assemble
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.calibration import prior_correct  # noqa: E402
from wildfire.config import CACHE, RESULTS  # noqa: E402
from wildfire.io import load_json, load_preds, log_md, md_table, save_json, stamp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e17_map_oct2019 import day_rank, map_arrays  # noqa: E402
from e18_map_shap import group_of  # noqa: E402

CFG = {"model": "RF", "config": {"max_depth": 15}, "history_length_days": 10, "channels": "raw",
       "inputs": {"weather_representation": "summary"}}
N_TREES = 300            # models.RF default, used in E17b
TAG = "v3_rf_best_where_hist"
SHAP_DIR = CACHE / "shap_rf"
SHAP_DIR.mkdir(parents=True, exist_ok=True)
STATE = SHAP_DIR / "state.json"
OUT = RESULTS / "map_oct2019_shap_top5_rf.csv.gz"
CHUNK = 5000
BUDGET_H = 4.0


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(**kw):
    s = state()
    s.update(kw)
    STATE.write_text(json.dumps(s, indent=2))


def arrays():
    A, M = map_arrays(CFG, "where_hist")
    return A, M


def forest_file(k=None):
    return CACHE / f"map_rf_where_hist{'' if k is None else f'_T{k}'}.joblib"


def fit(n_trees=N_TREES, A=None):
    from sklearn.ensemble import RandomForestClassifier
    if A is None:
        A, _ = arrays()
    return RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=5, max_depth=15, random_state=0,
                                  n_jobs=2).fit(A.flat, A.y)


def load_forest(k=None):
    import joblib
    return joblib.load(forest_file(k))


def reference_scores(meta):
    """Map-model scores the explanations must match: the cached E17b predictions
    and the app's file map_oct2019_predictions_rf.csv.gz (score, 6 decimals)."""
    sid, pc = load_preds("mapmonth", TAG)
    d = dict(zip(sid, pc))
    ref = np.array([d[i] for i in meta.sample_id])
    pr = pd.read_csv(RESULTS / "map_oct2019_predictions_rf.csv.gz", usecols=["sample_id", "score"])
    d2 = dict(zip(pr.sample_id, pr.score))
    return ref, np.array([d2[i] for i in meta.sample_id])


def clear_stale():
    """Forest, chunks and timings from an earlier map model."""
    for f in list(SHAP_DIR.glob("chunk_*.npz")) + [forest_file()]:
        f.unlink(missing_ok=True)
    s = state()
    for k in ("fit_check_max_abs_diff", "csv_check_max_abs_diff", "timing", "reduced", "use_trees", "fast_check"):
        s.pop(k, None)
    STATE.write_text(json.dumps(s, indent=2))


def step_fit():
    """Refit (or reuse) the forest and check it reproduces the map model. If a
    cached forest no longer matches the map predictions (the map RF was
    refit), the stale forest and all SHAP chunks are deleted and it is refit."""
    import joblib
    mk = load_json("map_oct2019").get("models", {}).get("RF_best_v3", {}).get("config", {}).get("key")
    want = f"RF|W={CFG['history_length_days']}|ch={CFG['channels']}|rep={CFG['inputs']['weather_representation']}|seed=0"
    if mk is not None and mk != want:
        raise SystemExit(f"map RF in map_oct2019.json is {mk}, but CFG here is {want}: update CFG first")
    A, M = arrays()
    for attempt in range(2):
        f = forest_file()
        if not f.exists():
            t = time.time()
            rf = fit(A=A)
            joblib.dump(rf, f, compress=3)
            print(f"fitted in {time.time() - t:.0f} s", flush=True)
        rf = load_forest()
        p = rf.predict_proba(M.flat)[:, 1]
        ref, ref_csv = reference_scores(M.meta)
        err, err_csv = float(np.abs(p - ref).max()), float(np.abs(p - ref_csv).max())
        print(f"max |p - E17b p| = {err:.2e}; vs app csv (6 dp) {err_csv:.2e}", flush=True)
        if err < 1e-9 and err_csv < 1e-6:
            break
        if attempt == 0:
            print("cached forest does not match the map predictions: clearing stale forest and chunks, refitting",
                  flush=True)
            clear_stale()
    else:
        raise SystemExit("refit forest does not reproduce the map predictions; check CFG against E17b")
    save_state(fit_check_max_abs_diff=err, csv_check_max_abs_diff=err_csv, n_rows=int(len(p)),
               n_inputs=int(M.flat.shape[1]), cols=list(M.flat_cols))


def explainer(rf, fast=False, n_jobs=1):
    """shap.TreeExplainer (exact, path-dependent). fast=True: the same exact
    algorithm from fasttreeshap ('v1', about 1.8x faster here); its values
    were checked against shap.TreeExplainer (step --check-fast) before use."""
    if fast:
        if not hasattr(np, "obj2sctype"):   # fasttreeshap 0.1.6 still calls the NumPy 1 name at import
            np.obj2sctype = lambda d, default=None: (d if isinstance(d, type) and issubclass(d, np.generic)
                                                     else np.dtype(d).type)
        import fasttreeshap
        return fasttreeshap.TreeExplainer(rf, algorithm="v1", n_jobs=n_jobs)
    import shap
    return shap.TreeExplainer(rf)


def step_check_fast(n=200):
    """fasttreeshap v1 vs shap.TreeExplainer on n map rows (max abs difference per value)."""
    _, M = arrays()
    rf = load_forest()
    X = M.flat[-n:]
    t = time.time()
    a, ea = shap_rows(explainer(rf), X)
    ts = time.time() - t
    t = time.time()
    b, eb = shap_rows(explainer(rf, fast=True, n_jobs=2), X)
    tf = time.time() - t
    d = float(np.abs(a - b).max())
    print(f"max |fast - shap| = {d:.2e}, base diff {abs(ea - eb):.2e}; shap {ts:.0f} s, fast (2 jobs) {tf:.0f} s",
          flush=True)
    save_state(fast_check={"rows": n, "max_abs_diff": d, "base_diff": abs(ea - eb), "shap_seconds": ts,
                           "fast_seconds_2jobs": tf, "fast_ms_per_row_2jobs": tf / n * 1000,
                           "extrapolated_hours_fast_2jobs": tf / n * len(M.flat) / 3600})


def shap_rows(ex, X):
    """(n, n_inputs) SHAP values for class 1 and the base value."""
    sv = ex.shap_values(X, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]
    ev = ex.expected_value
    ev = float(np.ravel(ev)[1]) if np.size(ev) > 1 else float(ev)
    return sv, ev


def step_time(n):
    _, M = arrays()
    rf = load_forest()
    ex = explainer(rf)
    X = M.flat[:n]
    t = time.time()
    shap_rows(ex, X)
    s = time.time() - t
    total_h = s / n * len(M.flat) / 3600
    leaves = float(np.mean([e.tree_.n_leaves for e in rf.estimators_]))
    print(f"{n} rows in {s:.1f} s -> {s / n * 1000:.1f} ms/row; all {len(M.flat)} rows ~ {total_h:.2f} h "
          f"(1 process); mean leaves per tree {leaves:.0f}", flush=True)
    save_state(timing={"rows": n, "seconds": s, "ms_per_row": s / n * 1000, "extrapolated_hours_1proc": total_h,
                       "mean_leaves_per_tree": leaves, "n_trees": len(rf.estimators_)})


def metrics_of(p, meta, y):
    from sklearn.metrics import roc_auc_score
    m = meta.assign(fire=y)
    rk = day_rank(m, p)
    return {"AUROC": float(roc_auc_score(y, p)),
            "top10": float(y[rk >= 90].sum() / y.sum()), "top20": float(y[rk >= 80].sum() / y.sum())}


def fire_labels(meta):
    pr = pd.read_csv(RESULTS / "map_oct2019_predictions_rf.csv.gz", usecols=["sample_id", "fire"])
    d = dict(zip(pr.sample_id, pr.fire))
    return np.array([d[i] for i in meta.sample_id])


def step_reduce(k):
    import joblib
    A, M = arrays()
    f = forest_file(k)
    if not f.exists():
        small = fit(k, A=A)
        joblib.dump(small, f, compress=3)
    small = load_forest(k)
    full = load_forest()
    # same seed -> the K trees are the first K trees of the full forest
    same = all((a.tree_.threshold == b.tree_.threshold).all() and (a.tree_.feature == b.tree_.feature).all()
               for a, b in zip(small.estimators_, full.estimators_[:k]))
    y = fire_labels(M.meta)
    meta = M.meta[["sample_id", "date"]].copy()
    mf = metrics_of(full.predict_proba(M.flat)[:, 1], meta, y)
    ms = metrics_of(small.predict_proba(M.flat)[:, 1], meta, y)
    diff = {kk: ms[kk] - mf[kk] for kk in mf}
    ok = all(abs(v) <= 0.005 for v in diff.values())
    print("full", mf, "\nreduced", ms, "\ndiff", diff, "ok", ok, "same first trees", same, flush=True)
    save_state(reduced={"n_trees": k, "same_as_first_trees_of_full": bool(same), "full": mf, "reduced": ms,
                        "diff": diff, "within_0.005": bool(ok)})
    if ok:
        save_state(use_trees=k)


def step_run():
    s = state()
    if s.get("fit_check_max_abs_diff", 1.0) >= 1e-9:
        raise SystemExit("run --fit first (the forest must reproduce the current map predictions)")
    if s.get("fast_check", {}).get("max_abs_diff", 1.0) >= 1e-9:
        print("no fasttreeshap check for this forest: running --check-fast first", flush=True)
        step_check_fast()
        s = state()
    k = s.get("use_trees")
    rf = load_forest(k)
    _, M = arrays()
    X = M.flat
    cols = M.flat_cols
    groups = sorted(set(group_of(c) for c in cols))
    gi = np.array([groups.index(group_of(c)) for c in cols])
    fc = s.get("fast_check", {})
    fast = fc.get("max_abs_diff", 1.0) < 1e-9
    ex = explainer(rf, fast=fast, n_jobs=2)
    print("explainer:", "fasttreeshap v1 (checked exact)" if fast else "shap.TreeExplainer", flush=True)
    n = len(X)
    rest = sys.argv[sys.argv.index("--run") + 1:]
    lo, hi = (int(rest[0]), int(rest[1])) if len(rest) >= 2 else (0, n)   # optional row range (multiples of CHUNK)
    for st in range(lo, min(hi, n), CHUNK):
        f = SHAP_DIR / f"chunk_{st:06d}.npz"
        if f.exists():
            continue
        t = time.time()
        sv, ev = shap_rows(ex, X[st:st + CHUNK])
        G = np.zeros((len(sv), len(groups)), np.float32)
        for j in range(len(groups)):
            G[:, j] = sv[:, gi == j].sum(1)
        np.savez(f.with_suffix(".tmp.npz"), G=G, base=np.float64(ev), sv_sum=sv.sum(1))
        f.with_suffix(".tmp.npz").rename(f)
        print(f"chunk {st} done in {time.time() - t:.0f} s", flush=True)


def step_assemble():
    s = state()
    k = s.get("use_trees")
    rf = load_forest(k)
    _, M = arrays()
    X = M.flat
    n = len(X)
    cols = M.flat_cols
    groups = sorted(set(group_of(c) for c in cols))
    starts = list(range(0, n, CHUNK))
    missing = [st for st in starts if not (SHAP_DIR / f"chunk_{st:06d}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} chunks missing, first {missing[:5]}")
    G = np.vstack([np.load(SHAP_DIR / f"chunk_{st:06d}.npz")["G"] for st in starts])
    base = float(np.load(SHAP_DIR / "chunk_000000.npz")["base"])
    p = rf.predict_proba(X)[:, 1]
    out = base + G.sum(1)
    err_all = float(np.abs(out - p).max())
    rng = np.random.default_rng(0)
    smp = rng.choice(n, 2000, replace=False)
    err_smp = float(np.abs(out[smp] - p[smp]).max())
    full = load_forest()
    p_full = full.predict_proba(X)[:, 1]
    order = np.argsort(-np.abs(G), 1)[:, :5]
    df = pd.DataFrame({"sample_id": M.meta.sample_id.values,
                       "date": pd.to_datetime(M.meta.date).dt.strftime("%Y-%m-%d"),
                       "base_value": np.round(base, 5), "model_output": np.round(out, 5)})
    for r in range(5):
        df[f"group{r + 1}"] = np.array(groups)[order[:, r]]
        df[f"contrib{r + 1}"] = np.round(G[np.arange(n), order[:, r]], 5)
    df.to_csv(OUT, index=False, compression="gzip")
    mean_abs = {g: float(np.abs(G[:, j]).mean()) for j, g in enumerate(groups)}
    top1 = pd.Series(df.group1).value_counts(normalize=True).to_dict()
    pos = {g: float((G[:, j] > 0).mean()) for j, g in enumerate(groups)}
    pi = load_json("map_oct2019")["pi"]
    note = ("Exact TreeSHAP (shap.TreeExplainer, tree_path_dependent) of the E17b random forest "
            f"(10 d summary weather + fire history + WUI block, max_depth 15, min_samples_leaf 5, seed 0, "
            f"{len(rf.estimators_)} trees{'' if k is None else f' = first {k} of the 300-tree map forest, used for explanations only'}).")
    res = {"note": note, "n_trees_explained": len(rf.estimators_), "n_trees_map_model": N_TREES,
           "groups": groups, "n_inputs": len(cols), "n_rows": n,
           "additivity": {"max_abs_error_all_rows": err_all, "max_abs_error_sample_2000": err_smp,
                          "what": "|base_value + sum of group contributions - predict_proba| (probability units)"},
           "explained_vs_map_model_max_abs_diff": float(np.abs(p - p_full).max()),
           "timing": s.get("timing"), "reduced": s.get("reduced"),
           "mean_abs_contribution": mean_abs, "share_top1": top1, "share_positive": pos,
           "columns": list(df.columns),
           "units": "probability of the raw (1 fire : 2 no-fire) RF score; calibrated p = prior_correct(score, pi)",
           "pi": pi}
    save_json("map_oct2019_shap_rf", res)
    rows = [{"group": g, "mean |SHAP| (prob.)": mean_abs[g], "share of cell-days where top group": top1.get(g, 0.0),
             "share positive": pos[g]} for g in sorted(groups, key=lambda g: -mean_abs[g])]
    t = s.get("timing") or {}
    red = s.get("reduced")
    rtxt = ""
    if red:
        rtxt = (f" Full 300-tree forest extrapolated to {t.get('extrapolated_hours_1proc', float('nan')):.1f} h, so the "
                f"explanations use the first {red['n_trees']} trees (refit with n_estimators={red['n_trees']}, same seed; "
                f"identical to the first {red['n_trees']} trees of the map forest: {red['same_as_first_trees_of_full']}). "
                f"Map metrics reduced - full: AUROC {red['diff']['AUROC']:+.4f}, top 10%/day {red['diff']['top10']:+.4f}, "
                f"top 20%/day {red['diff']['top20']:+.4f} (all within 0.005). The app's map values still come from the "
                "full 300-tree forest; only the explanation bars use the reduced forest.")
    else:
        fc = s.get("fast_check", {})
        rtxt = (f" Full 300-tree forest ({t['ms_per_row']:.0f} ms/row on 500 rows)." if "ms_per_row" in t else
                f" Full 300-tree forest, computed with fasttreeshap 'v1' (the same exact algorithm; checked against "
                f"shap.TreeExplainer on {fc.get('rows', 200)} rows: max difference {fc.get('max_abs_diff', float('nan')):.1e}).")
    log_md(f"## E19 RF per-cell-day SHAP explanations, October 2019 ({stamp()}) -> results/map_oct2019_shap_top5_rf.csv.gz, "
           f"results/map_oct2019_shap_rf.json\n\n{note}{rtxt} {n} cell-days, {len(cols)} inputs in {len(groups)} groups; "
           f"values in probability units of the raw score. Additivity max |base + sum - predict_proba| = {err_all:.2e} "
           f"(all rows; 2,000-row sample {err_smp:.2e}).\n\n"
           + md_table(rows, ["group", "mean |SHAP| (prob.)", "share of cell-days where top group", "share positive"]))
    print(json.dumps({"err_all": err_all, "err_smp": err_smp, "mean_abs": mean_abs}, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--fit" in a:
        step_fit()
    elif "--time" in a:
        step_time(int(a[a.index("--time") + 1]))
    elif "--reduce" in a:
        step_reduce(int(a[a.index("--reduce") + 1]))
    elif "--check-fast" in a:
        step_check_fast()
    elif "--run" in a:
        step_run()
    elif "--assemble" in a:
        step_assemble()
    else:
        print(__doc__)
