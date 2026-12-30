"""Phase 2 step "models": contiguous-US models and baselines, evaluated on 2019.

Protocol (2020 stays LOCKED - never scored here):
  * inner fit on 2001-2017, inner validation 2018 (early stopping, tuning,
    epoch choice), then tree models are refitted on 2001-2018 with the chosen
    settings; everything is scored once on 2019.
  * metrics AUPRC (main) and AUROC; 95% intervals and paired differences by a
    cluster bootstrap over pair_id (a fire and its own controls move together).
Tasks
  where        fire vs 2 no-fire places (same state, housing band, +-30 days)
  where_hist   the same + 10-year fire history
  when         fire vs the same place 7 days before / after (weather only)
Feature sets: weather up to D-1 ("next-day", no forecast needed) is the main
set; "+same day" adds day-D values (what a forecast would supply).
Baselines: ERC and BI percentiles (the US operational fire-danger indices).
Models: logistic regression, LightGBM (default + Optuna-tuned), GRU and
Transformer on the 61-day sequences (GPU).
Outputs: <root>/results/*.json, preds_val.parquet; copied to logs/out.
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from p2_common import GRIDMET_VARS, HERE, LOGS, Waiting, log

REGION = {**{s: "West" for s in "WA OR CA NV ID MT WY UT CO AZ NM".split()},
          **{s: "Plains" for s in "ND SD NE KS OK TX".split()},
          **{s: "Midwest" for s in "MN IA MO WI IL IN MI OH".split()},
          **{s: "Southeast" for s in "AR LA MS AL GA FL SC NC TN KY VA WV".split()},
          **{s: "Northeast" for s in "PA NY NJ DE MD DC CT RI MA VT NH ME".split()}}
import os
B_BOOT = int(os.environ.get("P2_BOOT", 1000))
N_TRIALS = int(os.environ.get("P2_TRIALS", 25))
EPOCHS = int(os.environ.get("P2_EPOCHS", 8))
SEED = 0


# ------------------------------------------------------------------ data
def load_table(root):
    f = root / "features"
    need = [f / "tabular.parquet", f / "fire_danger.parquet"]
    if not all(p.exists() for p in need):
        raise Waiting("features / fire danger not finished")
    s = root / "samples"
    where = pd.read_parquet(s / "conus_where.parquet")
    when = pd.read_parquet(s / "conus_when.parquet")
    hist = pd.read_parquet(s / "conus_history.parquet")
    tab = pd.read_parquet(f / "tabular.parquet")
    fd = pd.read_parquet(f / "fire_danger.parquet")
    idx = pd.read_parquet(f / "index.parquet")[["sample_id", "row"]]
    feat = tab.merge(fd, on="sample_id").merge(idx, on="sample_id")
    return where, when, hist, feat


def add_static(df):
    doy = df.date.dt.dayofyear.to_numpy()
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["intermix"] = (df.wui_flag == 1).astype(float)
    df["huden_growth"] = np.log1p(df.huden.fillna(0)) - np.log1p(df.huden_prev.fillna(0))
    df["log_huden"] = np.log1p(df.huden.fillna(0))
    df["region"] = df.state.map(REGION).fillna("Other")
    return df


def feature_sets(cols):
    w = [c for c in cols if any(c.startswith(v + "_") for v in GRIDMET_VARS)
         and not c.endswith("_d0") and "_pct_" not in c]
    w += [c for c in ("pr_sum7", "pr_sum30", "pr_sum60", "days_since_rain", "rain_days30") if c in cols]
    d0 = [c for c in cols if c.endswith("_d0") and "_pct_" not in c]
    fd = [c for c in ("erc_pct_d1", "bi_pct_d1") if c in cols]
    st = [c for c in ("elev_m", "lat", "lon", "doy_sin", "doy_cos", "log_huden", "huden_growth",
                      "veg_pct", "intermix") if c in cols]
    h = ["hist_n1km", "hist_n5km", "hist_n10km", "hist_near_km", "hist_window_years"]
    return dict(weather=sorted(set(w)), same_day=d0, fire_danger=fd, static=st, history=h)


def build_tasks(root):
    where, when, hist, feat = load_table(root)
    where = add_static(where)
    W = where.merge(feat, on="sample_id").merge(hist, on="sample_id")
    # when rows: weather of their own date, place/history of their fire row
    place_cols = ["pair_id", "elev_m"]
    when = when[["sample_id", "lat", "lon", "date", "label", "split", "pair_id", "state",
                 "huden", "huden_prev", "veg_pct", "wui_flag", "hist_ref_date"]].copy()
    when = add_static(when)
    N = when.merge(feat, on="sample_id")
    fire_hist = W.loc[W.label == 1, ["pair_id"] + feature_sets(W.columns)["history"]]
    N = N.merge(fire_hist, on="pair_id", how="left")
    # split by the FIRE's year (controls may sit across New Year)
    W["year"] = W["case_year"] if "case_year" in W else W.date.dt.year
    N["year"] = N.hist_ref_date.dt.year                       # = the case date
    return W, N


# ------------------------------------------------------------------ metrics
def ap_auc(y, p, w=None):
    from sklearn.metrics import average_precision_score, roc_auc_score
    return (float(average_precision_score(y, p, sample_weight=w)),
            float(roc_auc_score(y, p, sample_weight=w)))


def boot_weights(pair_ids, B=B_BOOT, seed=SEED):
    codes, uniq = pd.factorize(pair_ids)
    rng = np.random.default_rng(seed)
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        yield cnt[codes]


def evaluate(y, scores, pair_ids, ref=None, B=B_BOOT):
    """Point AUPRC/AUROC per model + bootstrap CIs; paired difference vs ref."""
    out = {}
    pts = {m: ap_auc(y, s) for m, s in scores.items()}
    bs = {m: [] for m in scores}
    for w in boot_weights(pair_ids, B):
        keep = w > 0
        for m, s in scores.items():
            bs[m].append(ap_auc(y[keep], s[keep], w[keep])[0])
    for m in scores:
        a = np.array(bs[m])
        out[m] = {"auprc": round(pts[m][0], 4), "auroc": round(pts[m][1], 4),
                  "auprc_ci": [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]}
        if ref and m != ref:
            d = a - np.array(bs[ref])
            out[m]["minus_" + ref] = {"diff": round(pts[m][0] - pts[ref][0], 4),
                                      "ci": [round(float(np.percentile(d, 2.5)), 4),
                                             round(float(np.percentile(d, 97.5)), 4)],
                                      "p_better": round(float((d > 0).mean()), 3)}
    return out


# ------------------------------------------------------------------ tree / linear models
def fit_lgbm(Xtr, ytr, Xva, yva, params=None, refit_X=None, refit_y=None):
    import lightgbm as lgb
    p = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_child_samples=100,
             feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
             n_jobs=-1, verbose=-1, seed=SEED)
    p.update(params or {})
    d_tr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
    d_va = lgb.Dataset(Xva, yva, reference=d_tr)
    m = lgb.train(p, d_tr, 4000, valid_sets=[d_va],
                  callbacks=[lgb.early_stopping(100, verbose=False)], feval=None)
    best = m.best_iteration or 500
    if refit_X is not None:
        m = lgb.train(p, lgb.Dataset(refit_X, refit_y), int(best * 1.1))
    return m, best, p


def tune_lgbm(Xtr, ytr, Xva, yva, n_trials=None, max_rows=600000):
    n_trials = n_trials or N_TRIALS
    import lightgbm as lgb
    import optuna
    from sklearn.metrics import average_precision_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if len(Xtr) > max_rows:
        sel = np.random.default_rng(SEED).choice(len(Xtr), max_rows, replace=False)
        Xtr, ytr = Xtr.iloc[sel], ytr[sel]

    def obj(trial):
        p = dict(objective="binary", verbose=-1, n_jobs=-1, seed=SEED,
                 learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                 num_leaves=trial.suggest_int("num_leaves", 31, 511, log=True),
                 min_child_samples=trial.suggest_int("min_child_samples", 20, 1000, log=True),
                 feature_fraction=trial.suggest_float("feature_fraction", 0.3, 1.0),
                 bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0), bagging_freq=1,
                 lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 30, log=True),
                 max_bin=trial.suggest_categorical("max_bin", [63, 255]))
        m = lgb.train(p, lgb.Dataset(Xtr, ytr), 3000, valid_sets=[lgb.Dataset(Xva, yva)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        trial.set_user_attr("best_iter", m.best_iteration)
        return average_precision_score(yva, m.predict(Xva, num_iteration=m.best_iteration))

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=n_trials)
    bp = dict(st.best_params)
    return bp, st.best_value, [t.value for t in st.trials]


def fit_lr(Xtr, ytr):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(C=1.0, max_iter=2000))
    return m.fit(Xtr, ytr)


# ------------------------------------------------------------------ sequence models (GPU)
def seq_model(kind, n_var, n_static, hidden=128):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(2 * n_var, hidden)
            if kind == "gru":
                self.enc = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.1)
            else:
                layer = nn.TransformerEncoderLayer(hidden, 4, 2 * hidden, 0.1, batch_first=True)
                self.enc = nn.TransformerEncoder(layer, 2)
                self.pos = nn.Parameter(torch.zeros(1, 64, hidden))
            self.st = nn.Sequential(nn.Linear(max(n_static, 1), 64), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(hidden + 64, 128), nn.ReLU(), nn.Dropout(0.1),
                                      nn.Linear(128, 1))

        def forward(self, x, s):
            h = self.inp(x)
            if kind == "gru":
                h, _ = self.enc(h)
                h = h[:, -1]
            else:
                h = self.enc(h + self.pos[:, :h.shape[1]])
                h = h.mean(1)
            return self.head(torch.cat([h, self.st(s)], 1)).squeeze(1)

    return Net()


def _blocks(rows, block=200000):
    """rows -> [(positions in rows, start, stop)] of contiguous memmap blocks, so the
    sequence file is always read front to back (fast on a hard disk)."""
    order = np.argsort(rows, kind="stable")
    r = rows[order]
    out = []
    lo = 0
    while lo < len(r):
        start = r[lo]
        hi = np.searchsorted(r, start + block)
        out.append((order[lo:hi], int(start), int(r[hi - 1]) + 1))
        lo = hi
    return out


def train_seq(kind, seq, rows_tr, ytr, st_tr, rows_va, yva, st_va, rows_ev, st_ev,
              ndays, epochs=None, batch=2048, log_tag=""):
    epochs = epochs or EPOCHS
    """seq: memmap [n, 61, V].  ndays: 60 (up to D-1) or 61 (incl. day D)."""
    import torch
    from sklearn.metrics import average_precision_score
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    V = seq.shape[2]
    first = _blocks(rows_tr)[0]
    samp = np.asarray(seq[first[1]:first[2]], np.float32)[rows_tr[first[0]] - first[1]][:50000, :ndays]
    mu = np.nanmean(samp, axis=(0, 1))
    sd = np.nanstd(samp, axis=(0, 1)) + 1e-6
    smu, ssd = np.nanmean(st_tr, 0), np.nanstd(st_tr, 0) + 1e-6

    def prep(x, st):
        x = (x[:, :ndays].astype(np.float32) - mu) / sd
        m = np.isfinite(x)
        x = np.concatenate([np.where(m, x, 0), m.astype(np.float32)], 2)
        s = np.nan_to_num((st - smu) / ssd)
        return torch.from_numpy(x), torch.from_numpy(s.astype(np.float32))

    def read(rows, blk):
        pos, a, b = blk
        data = np.asarray(seq[a:b])
        return pos, data[rows[pos] - a]

    net = seq_model(kind, V, st_tr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    lossf = torch.nn.BCEWithLogitsLoss()
    blk_tr, blk_va, blk_ev = _blocks(rows_tr), _blocks(rows_va), _blocks(rows_ev)

    def predict(rows, st, blks):
        net.eval()
        p = np.empty(len(rows), np.float32)
        with torch.no_grad():
            for blk in blks:
                pos, x = read(rows, blk)
                X, S = prep(x, st[pos])
                for a in range(0, len(pos), 8192):
                    with torch.autocast(dev, enabled=dev == "cuda"):
                        o = net(X[a:a + 8192].to(dev), S[a:a + 8192].to(dev))
                    p[pos[a:a + 8192]] = torch.sigmoid(o.float()).cpu().numpy()
        return p

    best, best_state, t0 = -1, None, time.time()
    for ep in range(epochs):
        net.train()
        for bi in np.random.default_rng(ep).permutation(len(blk_tr)):
            pos, x = read(rows_tr, blk_tr[bi])
            X, S = prep(x, st_tr[pos])
            Y = torch.from_numpy(ytr[pos].astype(np.float32))
            ip = torch.randperm(len(pos))
            for b in range(0, len(pos), batch):
                j = ip[b:b + batch]
                xb, sb, yb = X[j].to(dev), S[j].to(dev), Y[j].to(dev)
                with torch.autocast(dev, enabled=dev == "cuda"):
                    loss = lossf(net(xb, sb), yb)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        ap = average_precision_score(yva, predict(rows_va, st_va, blk_va))
        log("    %s %s epoch %d  inner-val AUPRC %.4f  (%.1f min)" % (log_tag, kind, ep + 1, ap,
                                                                    (time.time() - t0) / 60))
        if ap > best:
            best = ap
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return predict(rows_ev, st_ev, blk_ev), best


# ------------------------------------------------------------------ step
def step_models(root):
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    W, N = build_tasks(root)
    fs = feature_sets(W.columns)
    seq = np.load(root / "features" / "seq.npy", mmap_mode="r")
    results = json.loads((res_dir / "metrics.json").read_text()) if (res_dir / "metrics.json").exists() else {}
    preds = []
    tasks = {
        "where": (W, fs["weather"] + fs["static"]),
        "where_hist": (W, fs["weather"] + fs["static"] + fs["history"]),
        "when": (N, fs["weather"] + ["doy_sin", "doy_cos"]),
    }
    importance = {}
    for task, (D, cols) in tasks.items():
        if task in results and results[task].get("complete"):
            log("  %s already done" % task)
            continue
        t0 = time.time()
        tr_in = D[D.year <= 2017]
        va_in = D[D.year == 2018]
        tr = D[D.year <= 2018]
        ev = D[D.year == 2019]
        y_ev = ev.label.to_numpy()
        log("  task %s: inner-train %d, inner-val %d, train %d, eval(2019) %d, %d features"
            % (task, len(tr_in), len(va_in), len(tr), len(ev), len(cols)))
        sc = {}
        # baselines
        for b in ("erc_pct_d1", "bi_pct_d1", "erc_d1", "bi_d1"):
            sc["baseline_" + b] = ev[b].fillna(ev[b].median()).to_numpy()
        lr_fd = fit_lr(tr[fs["fire_danger"]], tr.label.to_numpy())
        sc["baseline_lr_erc_bi"] = lr_fd.predict_proba(ev[fs["fire_danger"]])[:, 1]
        # logistic regression
        lr = fit_lr(tr[cols], tr.label.to_numpy())
        sc["logistic"] = lr.predict_proba(ev[cols])[:, 1]
        log("    baselines + logistic done (%.1f min)" % ((time.time() - t0) / 60))
        # LightGBM default
        m, best, _ = fit_lgbm(tr_in[cols], tr_in.label.to_numpy(), va_in[cols], va_in.label.to_numpy(),
                              refit_X=tr[cols], refit_y=tr.label.to_numpy())
        sc["lightgbm"] = m.predict(ev[cols])
        log("    LightGBM default: best iter %d (%.1f min)" % (best, (time.time() - t0) / 60))
        # LightGBM + same-day values
        cols_d0 = cols + fs["same_day"]
        m0, _, _ = fit_lgbm(tr_in[cols_d0], tr_in.label.to_numpy(), va_in[cols_d0], va_in.label.to_numpy(),
                            refit_X=tr[cols_d0], refit_y=tr.label.to_numpy())
        sc["lightgbm_sameday"] = m0.predict(ev[cols_d0])
        # LightGBM + fire danger percentiles
        cols_fd = cols + fs["fire_danger"]
        mf, _, _ = fit_lgbm(tr_in[cols_fd], tr_in.label.to_numpy(), va_in[cols_fd], va_in.label.to_numpy(),
                            refit_X=tr[cols_fd], refit_y=tr.label.to_numpy())
        sc["lightgbm_plus_firedanger"] = mf.predict(ev[cols_fd])
        # tuned LightGBM
        bp, bv, trials = tune_lgbm(tr_in[cols], tr_in.label.to_numpy(), va_in[cols], va_in.label.to_numpy())
        mt, best_t, _ = fit_lgbm(tr_in[cols], tr_in.label.to_numpy(), va_in[cols], va_in.label.to_numpy(),
                                 params=bp, refit_X=tr[cols], refit_y=tr.label.to_numpy())
        sc["lightgbm_tuned"] = mt.predict(ev[cols])
        log("    tuned LightGBM: inner-val %.4f, params %s (%.1f min)" % (bv, bp, (time.time() - t0) / 60))
        gain = pd.Series(mt.feature_importance("gain"), index=cols).sort_values(ascending=False)
        importance[task] = (gain / gain.sum()).round(5).head(40).to_dict()
        # SHAP (TreeSHAP built into LightGBM) on up to 20k evaluation rows
        sub = ev.sample(min(20000, len(ev)), random_state=SEED)
        contrib = mt.predict(sub[cols], pred_contrib=True)[:, :-1]
        shap_mean = pd.Series(np.abs(contrib).mean(0), index=cols).sort_values(ascending=False)
        importance[task + "_shap"] = shap_mean.round(5).head(40).to_dict()
        # sequence models on the GPU
        st_cols = [c for c in cols if c in fs["static"] + fs["history"] + ["doy_sin", "doy_cos"]]
        st_cols = list(dict.fromkeys(st_cols))
        inner = {}
        for kind in ("gru", "transformer"):
            try:
                p, bval = train_seq(kind, seq, tr_in.row.to_numpy(), tr_in.label.to_numpy(),
                                    tr_in[st_cols].to_numpy(np.float32), va_in.row.to_numpy(),
                                    va_in.label.to_numpy(), va_in[st_cols].to_numpy(np.float32),
                                    ev.row.to_numpy(), ev[st_cols].to_numpy(np.float32),
                                    ndays=60, log_tag=task)
                sc[kind] = p
                inner[kind] = bval
            except Exception as e:
                log("    %s failed: %r" % (kind, e))
        # ensemble: mean rank of tuned LightGBM and the best sequence model
        from scipy.stats import rankdata
        seqs = [k for k in ("gru", "transformer") if k in sc]
        if seqs:
            bestseq = max(seqs, key=lambda k: inner[k])           # chosen on 2018, not on 2019
            sc["ensemble"] = (rankdata(sc["lightgbm_tuned"]) + rankdata(sc[bestseq])) / (2 * len(y_ev))
        r = evaluate(y_ev, sc, ev.pair_id.to_numpy(), ref="baseline_erc_pct_d1")
        # paired difference tuned LightGBM vs others
        r2 = evaluate(y_ev, {k: sc[k] for k in sc if k in ("lightgbm_tuned", "lightgbm", "logistic",
                                                          "gru", "transformer", "ensemble",
                                                          "lightgbm_sameday", "lightgbm_plus_firedanger")},
                      ev.pair_id.to_numpy(), ref="lightgbm_tuned", B=max(B_BOOT // 2, 20))
        for k, v in r2.items():
            if "minus_lightgbm_tuned" in v:
                r[k]["minus_lightgbm_tuned"] = v["minus_lightgbm_tuned"]
        # by region (tuned LightGBM and ERC percentile)
        reg = {}
        for g, gi in ev.groupby("region").indices.items():
            yy = y_ev[gi]
            if yy.sum() >= 50 and (1 - yy).sum() >= 50:
                reg[g] = {"n_fires": int(yy.sum()), "chance": round(float(yy.mean()), 4),
                          "lightgbm_tuned": round(ap_auc(yy, sc["lightgbm_tuned"][gi])[0], 4),
                          "baseline_erc_pct_d1": round(ap_auc(yy, sc["baseline_erc_pct_d1"][gi])[0], 4)}
        results[task] = {"models": r, "chance": round(float(y_ev.mean()), 4), "n_eval": int(len(ev)),
                         "n_eval_fires": int(y_ev.sum()), "n_train": int(len(tr)), "features": cols,
                         "tuned_params": bp, "tuning_trials": trials, "by_region": reg,
                         "minutes": round((time.time() - t0) / 60, 1), "complete": True}
        (res_dir / "metrics.json").write_text(json.dumps(results, indent=1))
        (res_dir / "importance.json").write_text(json.dumps(importance, indent=1))
        pv = pd.DataFrame({"sample_id": ev.sample_id.to_numpy(), "pair_id": ev.pair_id.to_numpy(),
                           "label": y_ev, "task": task, "state": ev.state.to_numpy()})
        for k, v in sc.items():
            pv[k] = np.asarray(v, np.float32)
        pv.to_parquet(res_dir / ("preds_val_%s.parquet" % task), index=False)
        mt.save_model(str(res_dir / ("lgbm_tuned_%s.txt" % task)))
        log("  task %s done: %s" % (task, {k: v["auprc"] for k, v in r.items()}))
    export_results(root)


def export_results(root):
    """Copy the small result files next to the scripts (logs/out) for upload."""
    src = root / "results"
    dst = LOGS / "out"
    dst.mkdir(exist_ok=True)
    for p in src.glob("*"):
        if p.suffix in (".json", ".parquet", ".txt") and p.stat().st_size < 300e6:
            shutil.copy2(p, dst / p.name)
    for p in (root / "samples").glob("*.json"):
        shutil.copy2(p, dst / p.name)
    # gridMET features of the Phase 1 California samples (ids < 10M): 4 km vs 9 km comparison
    f = root / "features"
    if (f / "tabular.parquet").exists() and not (dst / "phase1_gridmet_features.parquet").exists():
        t = pd.read_parquet(f / "tabular.parquet")
        t = t[t.sample_id < 10_000_000]
        if (f / "fire_danger.parquet").exists():
            t = t.merge(pd.read_parquet(f / "fire_danger.parquet"), on="sample_id", how="left")
        t.to_parquet(dst / "phase1_gridmet_features.parquet", index=False)


STEPS = [("models", step_models, ["fire_danger"])]
