"""E20: the 'when' task scored within pairs (review finding F1), and a
case-crossover analysis proper (conditional logistic regression).

Why: the pooled 'when' AUPRC (fires vs all controls of 2019 pooled) is not a
pure timing test. A same-place control is dropped when any California fire
lies in its 0.1-degree box within +-3 days, which happens more in busy
boxes, so 12% of 2019 fires have no control and 30% have one. The share of
fires among the rows then varies by place, and place inputs (terrain,
population, a fire-prone point) can raise the pooled score without saying
anything about the day.

(a) within-pair concordance: share of (fire, own control) pairs in which the
    fire scores higher (ties count 0.5); chance 0.5. Fires without a control
    drop out. 95% interval: cluster bootstrap over pair_id (a fire with its
    controls), 2,000 resamples; also over fire weeks (ISO week of the fire
    date). Paired differences vs the random forest on the same resamples.
(b) AUPRC / AUROC on fires with exactly 2 controls (and those controls):
    every place contributes 1 fire : 2 controls, so place cannot shift the
    positive share; chance 1/3 (AUROC 0.5).
(c) conditional logistic regression (statsmodels ConditionalLogit, strata =
    pair_id, i.e. each fire with its own d-7 / d+7 controls; strata without a
    control carry no information and drop out). Exposures: summary weather
    of the 10 days before the day (d-10 .. d-1) and, separately, the day
    before (d-1): maximum temperature, dewpoint, wind speed (from the daily
    mean u / v components), rain (log1p mm) and topsoil moisture.
    Standardised with the mean / sd of the fitting rows, so odds ratios are
    per 1 sd. Fitted on 2012-2018 (train) and, as a replication, on 2019.
    Place inputs are constant within a stratum and drop out by design; the
    bidirectional (d-7 and d+7) design also cancels a linear seasonal trend.
(d) the pooled numbers and the place diagnostics for comparison.
2020 is never loaded (data.load_task drops it).

python experiments/e20_when_within_pair.py -> results/when_within_pair.json, figures/when_within_pair.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire import longhist  # noqa: E402
from wildfire.config import COLOURS, ERA5, NAMES, set_style  # noqa: E402
from wildfire.data import load_task  # noqa: E402
from wildfire.evaluate import _members, fast_ap  # noqa: E402
from wildfire.io import load_json, load_preds, log_md, md_table, save_fig, save_json, stamp  # noqa: E402
from wildfire.preds import val_frame  # noqa: E402

B = 2000
# (label, model name in cache, tag)
MODELS = [("Logistic regression (10 d raw)", "LR", ""), ("Random forest (10 d raw)", "RF", ""),
          ("LightGBM (10 d raw)", "LightGBM", ""), ("LSTM (10 d)", "LSTM", ""), ("GRU (10 d)", "GRU", ""),
          ("Temporal CNN (10 d)", "TCN", ""), ("Transformer (10 d)", "Transformer", ""),
          ("Random forest (10 d summary)", "RF", "v3_RF_W10_chraw_repsummary_seed0"),
          ("LightGBM (10 d summary, E16 choice)", "LightGBM", "v3_LightGBM_W10_chraw_repsummary_seed0")]
REF = "Random forest (10 d raw)"
EXPOSURES = {"tmax": "max temperature (degC)", "dew": "dewpoint (degC)", "wind": "wind speed (m/s)",
             "rain": "rain, log1p(mm)", "soil": "topsoil moisture (m3/m3)"}


def colour(lab):
    for k in ("LR", "RF", "LightGBM", "LSTM", "GRU", "TCN", "Transformer"):
        if lab.startswith(NAMES[k]):
            return COLOURS[k]
    return COLOURS["text"]


def pair_table(va):
    """Fire rows and control rows of the 2019 'when' frame with n controls."""
    nctl = va[va.label == 0].groupby("pair_id").size()
    va = va.assign(nctl=va.pair_id.map(nctl).fillna(0).astype(int))
    return va


def concordance_parts(va, p):
    """Per control row: 1 / 0.5 / 0 (fire above / tie / below its own control),
    with the pair_id of the pair."""
    f = pd.Series(p[va.label.values == 1], index=va.pair_id.values[va.label.values == 1])
    c = va.label.values == 0
    pf = f.reindex(va.pair_id.values[c]).to_numpy()
    pc = p[c]
    return (pf > pc) + 0.5 * (pf == pc), va.pair_id.values[c]


def boot_concordance(scores, groups, clusters, seed=0):
    """scores: name -> per-control concordance values (same rows for all);
    clusters: cluster id per control row. Mean over resampled clusters."""
    mem = _members(clusters)
    rng = np.random.default_rng(seed)
    out = {k: np.empty(B) for k in scores}
    sums = {k: np.array([v[m].sum() for m in mem]) for k, v in scores.items()}
    cnt = np.array([len(m) for m in mem])
    for b in range(B):
        pick = rng.integers(0, len(mem), len(mem))
        n = cnt[pick].sum()
        for k in scores:
            out[k][b] = sums[k][pick].sum() / n
    return out


def boot_two_controls(y, P, groups, seed=0):
    mem = _members(groups)
    rng = np.random.default_rng(seed)
    out = {k: {"AUPRC": np.empty(B), "AUROC": np.empty(B)} for k in P}
    for b in range(B):
        idx = np.concatenate([mem[i] for i in rng.integers(0, len(mem), len(mem))])
        yb = y[idx]
        for k, p in P.items():
            out[k]["AUPRC"][b] = fast_ap(yb, p[idx])
            out[k]["AUROC"][b] = roc_auc_score(yb, p[idx])
    return out


def ci(a):
    return [float(x) for x in np.percentile(a, [2.5, 97.5])]


# ---------------------------------------------------------------- conditional logit
def exposures(df):
    """Per row: 10-day summaries and day-before values of the 5 exposures."""
    X, _, _ = longhist.load_long("when")
    X = X[:, -10:, :].astype(np.float64)        # d-10 .. d-1
    b = {n: X[:, :, ERA5.index(n)] for n in ERA5}
    tmax = b["temperature_2m_max"] - 273.15
    dew = b["dewpoint_temperature_2m"] - 273.15
    wind = np.sqrt(b["u_component_of_wind_10m"] ** 2 + b["v_component_of_wind_10m"] ** 2)
    rain = b["total_precipitation_sum"] * 1000.0
    soil = b["volumetric_soil_water_layer_1"]
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    with np.errstate(all="ignore"):
        ten = pd.DataFrame({"tmax": np.nanmean(tmax, 1), "dew": np.nanmean(dew, 1), "wind": np.nanmean(wind, 1),
                            "rain": np.log1p(np.nansum(np.where(np.isfinite(rain), rain, np.nan), 1)),
                            "soil": np.nanmean(soil, 1)})
        # rain: all 10 days missing -> missing (nansum would give 0)
        ten.loc[~np.isfinite(rain).any(1), "rain"] = np.nan
    last = pd.DataFrame({"tmax": tmax[:, -1], "dew": dew[:, -1], "wind": wind[:, -1],
                         "rain": np.log1p(rain[:, -1]), "soil": soil[:, -1]})
    return ten, last


def clogit(df, E, cols, label):
    """ConditionalLogit on rows of df (with E aligned); strata = pair_id with a
    fire and >= 1 control and complete exposures. Returns per-sd ORs."""
    from statsmodels.discrete.conditional_models import ConditionalLogit
    ok = E[cols].notna().all(axis=1).to_numpy()
    d = df[ok]
    g = d.groupby("pair_id").label.agg(["sum", "size"])
    keep = g.index[(g["sum"] == 1) & (g["size"] >= 2)]
    m = d.pair_id.isin(keep).to_numpy()
    d = d[m]
    Z = E[cols].to_numpy()[ok][m]
    mu, sd = Z.mean(0), Z.std(0)
    Zs = (Z - mu) / sd
    res = ConditionalLogit(d.label.to_numpy(), Zs, groups=d.pair_id.to_numpy()).fit(disp=0, method="bfgs",
                                                                                     maxiter=500)
    ci_ = res.conf_int()
    out = {"label": label, "n_strata": int(len(keep)), "n_rows": int(len(d)), "n_fires": int(d.label.sum()),
           "converged": bool(getattr(res, "converged", True)), "llf": float(res.llf), "terms": {}}
    for j, c in enumerate(cols):
        out["terms"][c] = {"OR_per_sd": float(np.exp(res.params[j])), "ci95": [float(np.exp(ci_[j, 0])),
                                                                                float(np.exp(ci_[j, 1]))],
                           "p": float(res.pvalues[j]), "sd": float(sd[j]), "mean": float(mu[j])}
    return out


def case_crossover():
    df = load_task("when")[["sample_id", "pair_id", "label", "split", "date"]].reset_index(drop=True)
    assert (df.split != "test").all()
    ten, last = exposures(df)
    out = {}
    cols = list(EXPOSURES)
    for split, years in (("train", "2012-2018"), ("val", "2019")):
        s = (df.split == split).to_numpy()
        d = df[s].reset_index(drop=True)
        for name, E in (("10d", ten), ("d1", last)):
            Es = E[s].reset_index(drop=True)
            out[f"{split}|{name}|multi"] = clogit(d, Es, cols, f"{years}, {name}, all 5 together")
            for c in cols:
                out[f"{split}|{name}|uni|{c}"] = clogit(d, Es, [c], f"{years}, {name}, {c} alone")
            print(split, name, {c: round(out[f"{split}|{name}|multi"]["terms"][c]["OR_per_sd"], 3) for c in cols},
                  flush=True)
    # correlation of the 10-day exposures among training rows (collinearity note)
    out["corr_10d_train"] = ten[(df.split == "train").to_numpy()].corr().round(3).to_dict()
    return out


# ---------------------------------------------------------------- main
def main():
    va = pair_table(val_frame("when"))
    y = va.label.values
    P = {}
    for lab, m, tag in MODELS:
        r = load_preds("when", m, tag=tag)
        if r is None:
            print("missing predictions:", lab, flush=True)
            continue
        s = dict(zip(r[0], r[1]))
        P[lab] = np.array([s[i] for i in va.sample_id])
    res = {"n_fires": int(y.sum()), "n_controls": int((y == 0).sum()),
           "fires_by_n_controls": {int(k): int(v) for k, v in va[va.label == 1].nctl.value_counts().sort_index().items()},
           "models": {}}
    # fire week of each control row's pair (for the week-cluster bootstrap)
    fd = va[va.label == 1].set_index("pair_id").date
    conc, grp = {}, None
    for lab, p in P.items():
        conc[lab], grp = concordance_parts(va, p)
    week = pd.to_datetime(pd.Series(grp).map(fd)).dt.isocalendar().week.to_numpy()
    bc_pair = boot_concordance(conc, grp, grp)
    bc_week = boot_concordance(conc, grp, week)
    two = va.nctl.values == 2
    v2 = va[two]
    P2 = {k: p[two] for k, p in P.items()}
    b2 = boot_two_controls(v2.label.values, P2, v2.pair_id.values)
    for lab, p in P.items():
        r = {"concordance": float(conc[lab].mean()), "concordance_ci95_pair": ci(bc_pair[lab]),
             "concordance_ci95_week": ci(bc_week[lab]),
             "pooled_AUPRC": fast_ap(y, p), "pooled_AUROC": float(roc_auc_score(y, p)),
             "pooled_chance": float(y.mean()),
             "two_controls_AUPRC": fast_ap(v2.label.values, P2[lab]), "two_controls_AUPRC_ci95": ci(b2[lab]["AUPRC"]),
             "two_controls_AUROC": float(roc_auc_score(v2.label.values, P2[lab])),
             "two_controls_AUROC_ci95": ci(b2[lab]["AUROC"]), "two_controls_chance": float(v2.label.mean()),
             "mean_score_fires_0_controls": float(p[(y == 1) & (va.nctl.values == 0)].mean()),
             "mean_score_fires_2_controls": float(p[(y == 1) & (va.nctl.values == 2)].mean()),
             "mean_score_controls": float(p[y == 0].mean())}
        if lab != REF and REF in P:
            d = bc_pair[lab] - bc_pair[REF]
            dw = bc_week[lab] - bc_week[REF]
            r["concordance_minus_RF"] = {"diff": float(conc[lab].mean() - conc[REF].mean()), "ci95_pair": ci(d),
                                         "ci95_week": ci(dw), "share_better": float((d > 0).mean())}
        res["models"][lab] = r
        print(lab, round(r["concordance"], 4), r["concordance_ci95_pair"], round(r["two_controls_AUPRC"], 4), flush=True)
    res["n_pairs_concordance"] = int(len(grp))
    res["n_fires_two_controls"] = int(v2.label.sum())
    res["case_crossover"] = case_crossover()
    save_json("when_within_pair", res)
    figure(res)
    report(res)


def figure(res):
    plt = set_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})
    labs = list(res["models"])
    for i, lab in enumerate(labs):
        r = res["models"][lab]
        c = r["concordance"]; lo, hi = r["concordance_ci95_pair"]; wlo, whi = r["concordance_ci95_week"]
        a1.plot([wlo, whi], [i, i], color=colour(lab), lw=1, alpha=0.5)
        a1.errorbar(c, i, xerr=[[c - lo], [hi - c]], fmt="o", color=colour(lab), capsize=3, ms=5,
                    mfc="white" if "summary" in lab else colour(lab))
        a1.text(hi + 0.002, i, f"{c:.3f}", va="center", fontsize=7)
    a1.axvline(0.5, color=COLOURS["chance"], ls="--", lw=1)
    a1.text(0.5005, -0.6, "chance 0.5", fontsize=7, color=COLOURS["chance"])
    a1.set_yticks(range(len(labs)), labs, fontsize=7.5)
    a1.invert_yaxis()
    a1.set_xlabel("Share of (fire, own control) pairs where the fire scores higher")
    a1.set_title(f"(a) Within-pair concordance, 2019 ({res['n_pairs_concordance']:,} pairs)\n"
                 "dark bar: 95% interval (pairs resampled); pale line: fire weeks resampled", fontsize=9)
    cc = res["case_crossover"]
    rows = []
    for split, col in (("train", COLOURS["text"]), ("val", COLOURS["RF"])):
        for name in ("10d", "d1"):
            rows.append((split, name, col))
    yl, yt = [], []
    k = 0
    for ji, e in enumerate(EXPOSURES):
        for j, (split, name, col) in enumerate(rows):
            t = cc[f"{split}|{name}|multi"]["terms"][e]
            yy = ji * (len(rows) + 1.5) + j
            a2.errorbar(t["OR_per_sd"], yy, xerr=[[t["OR_per_sd"] - t["ci95"][0]], [t["ci95"][1] - t["OR_per_sd"]]],
                        fmt="o" if name == "10d" else "s", color=col, mfc=col if name == "10d" else "white",
                        capsize=2, ms=4, lw=1)
            yt.append(yy)
            yl.append(f"{EXPOSURES[e]}: {'10-day mean' if name == '10d' else 'day before'}"
                      f" ({'2012-18' if split == 'train' else '2019'})")
            k += 1
    a2.axvline(1, color=COLOURS["chance"], ls="--", lw=1)
    a2.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    a2.xaxis.set_major_locator(FixedLocator([0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6]))
    a2.xaxis.set_major_formatter(ScalarFormatter()); a2.xaxis.set_minor_formatter(NullFormatter())
    a2.set_yticks(yt, yl, fontsize=6.5)
    a2.invert_yaxis()
    tr = cc["train|10d|multi"]
    a2.set_xlabel("Odds ratio of a fire start per 1 sd (95% CI, log scale)")
    a2.set_title(f"(b) Case-crossover conditional logistic regression, 5 exposures together\n"
                 f"black: 2012-18 ({tr['n_strata']:,} fires with own controls); orange: 2019 replication", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "when_within_pair")


def report(res):
    rows = []
    for lab, r in res["models"].items():
        d = r.get("concordance_minus_RF")
        rows.append({"model": lab, "concordance": r["concordance"],
                     "95% (pairs)": f"[{r['concordance_ci95_pair'][0]:.3f}, {r['concordance_ci95_pair'][1]:.3f}]",
                     "95% (fire weeks)": f"[{r['concordance_ci95_week'][0]:.3f}, {r['concordance_ci95_week'][1]:.3f}]",
                     "vs RF (pairs)": f"{d['diff']:+.4f} [{d['ci95_pair'][0]:+.4f}, {d['ci95_pair'][1]:+.4f}]" if d else "ref",
                     "AUPRC 2 ctl": f"{r['two_controls_AUPRC']:.4f} [{r['two_controls_AUPRC_ci95'][0]:.3f}, "
                                    f"{r['two_controls_AUPRC_ci95'][1]:.3f}]",
                     "AUROC 2 ctl": f"{r['two_controls_AUROC']:.4f} [{r['two_controls_AUROC_ci95'][0]:.3f}, "
                                    f"{r['two_controls_AUROC_ci95'][1]:.3f}]",
                     "pooled AUPRC": r["pooled_AUPRC"],
                     "mean score: fires 0 ctl / 2 ctl / controls": f"{r['mean_score_fires_0_controls']:.3f} / "
                     f"{r['mean_score_fires_2_controls']:.3f} / {r['mean_score_controls']:.3f}"})
    cc = res["case_crossover"]
    orows = []
    for key in ("train|10d|multi", "val|10d|multi", "train|d1|multi", "val|d1|multi"):
        r = cc[key]
        for e, t in r["terms"].items():
            uni = cc[key.replace("multi", f"uni|{e}")]["terms"][e]
            orows.append({"fit": r["label"].split(", all")[0], "exposure": EXPOSURES[e], "1 sd": f"{t['sd']:.3g}",
                          "OR per sd (together)": f"{t['OR_per_sd']:.3f} [{t['ci95'][0]:.3f}, {t['ci95'][1]:.3f}]",
                          "p": f"{t['p']:.1e}",
                          "OR per sd (alone)": f"{uni['OR_per_sd']:.3f} [{uni['ci95'][0]:.3f}, {uni['ci95'][1]:.3f}]",
                          "strata": r["n_strata"]})
    m = res["models"]
    rf = m.get(REF, {})
    log_md(
        f"## E20 'When' scored within pairs + case-crossover conditional logit ({stamp()}) -> "
        "results/when_within_pair.json, figures/when_within_pair.png\n\n"
        f"2019 val: {res['n_fires']} fires, {res['n_controls']} same-place controls; fires by number of controls "
        f"{res['fires_by_n_controls']}. Concordance = share of the {res['n_pairs_concordance']} (fire, own control) "
        "pairs where the fire scores higher (ties 0.5), chance 0.5; 95% intervals from 2,000 cluster-bootstrap "
        "resamples of pair_id (and of ISO fire weeks); 'vs RF' = paired difference on the same resamples. "
        f"'2 ctl' = only the {res['n_fires_two_controls']} fires with exactly 2 controls and their controls (chance "
        "AUPRC 1/3, AUROC 0.5).\n\n"
        + md_table(rows, ["model", "concordance", "95% (pairs)", "95% (fire weeks)", "vs RF (pairs)", "AUPRC 2 ctl",
                          "AUROC 2 ctl", "pooled AUPRC", "mean score: fires 0 ctl / 2 ctl / controls"])
        + "\n\nWhy the pooled AUPRC mixes in a place signal: a control is dropped when any California fire lies in its "
        "0.1-degree box within +-3 days of its date, which happens most in busy boxes. So fires in busy places have "
        f"fewer controls ({res['fires_by_n_controls'].get(0, 0)} fires have none, {res['fires_by_n_controls'].get(1, 0)} "
        "have one), the share of fires among the rows is higher there, and a model that scores busy *places* high "
        "gains pooled AUPRC without telling days apart (fires with 0 controls score "
        f"{rf.get('mean_score_fires_0_controls', float('nan')):.3f} vs {rf.get('mean_score_fires_2_controls', float('nan')):.3f} "
        "for fires with 2, RF). Within-pair concordance and the 2-control subset compare a fire only with its own "
        "place and remove that effect; the conditional logit does the same by design (strata = pairs).\n\n"
        "Case-crossover conditional logistic regression (statsmodels ConditionalLogit, strata = pair_id: a fire and "
        "its own d-7 / d+7 controls; place inputs drop out). Exposures standardised on the fitting rows; OR per 1 sd "
        "(sd in natural units: degC, m/s, log1p mm, m3/m3). Wind speed is from the daily-mean u / v components "
        "(an underestimate of mean wind speed). 'together' = all 5 in one model; 'alone' = one exposure at a time.\n\n"
        + md_table(orows, ["fit", "exposure", "1 sd", "OR per sd (together)", "p", "OR per sd (alone)", "strata"]))


if __name__ == "__main__":
    main()
