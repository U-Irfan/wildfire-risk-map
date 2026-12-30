"""Phase 2 (contiguous US) figures 34-41 from the PC exports in work/phase2_out."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
WORK = Path(os.environ.get("WILDFIRE_WORK", Path.home() / "wildfire_work"))
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORK / "report_src"))
from common import C, RISK, WIDTH, style, save, ygrid, xgrid
plt = style()
P = str(WORK / "phase2_out")
M = json.load(open(f"{P}/metrics.json")); G = json.load(open(f"{P}/grid_2019_eval.json"))
S = json.load(open(f"{P}/sample_summary.json")); I = json.load(open(f"{P}/importance.json"))
REG = {**{s: "West" for s in "WA OR CA NV ID MT WY UT CO AZ NM".split()},
       **{s: "Plains" for s in "ND SD NE KS OK TX".split()},
       **{s: "Midwest" for s in "MN IA MO WI IL IN MI OH".split()},
       **{s: "Southeast" for s in "AR LA MS AL GA FL SC NC TN KY VA WV".split()},
       **{s: "Northeast" for s in "PA NY NJ DE MD DC CT RI MA VT NH ME".split()}}
cells = pd.read_parquet(f"{P}/app_cells.parquet"); fires = pd.read_parquet(f"{P}/app_fires_2019.parquet")
lines = json.load(open(str(REPO / "code" / "app3" / "states_lines.json")))
TASKS = {"where": "Where (weather + place)", "where_hist": "Where + 10-year fire history", "when": "When (same place, ±7 days)"}
NAMES = {"lightgbm_tuned": "LightGBM (tuned)", "lightgbm": "LightGBM", "transformer": "Transformer (GPU)",
         "gru": "GRU (GPU)", "ensemble": "Ensemble", "logistic": "Logistic regression",
         "baseline_erc_pct_d1": "ERC percentile (operational)", "baseline_bi_pct_d1": "BI percentile"}
COLS = {"lightgbm_tuned": C["LightGBM"], "lightgbm": "#a99bff", "transformer": C["Transformer"], "gru": C["GRU"],
        "ensemble": "#444444", "logistic": C["LR"], "baseline_erc_pct_d1": "#9a9a9a", "baseline_bi_pct_d1": "#c4c4c4"}

def borders(ax):
    for l in lines:
        a = np.array(l); ax.plot(a[:, 0], a[:, 1], color="#9a9a9a", lw=0.35, zorder=1)
    ax.set_xlim(-125, -66.5); ax.set_ylim(24.3, 49.6); ax.set_aspect(1.25); ax.axis("off")

# 34 study area
fig = plt.figure(figsize=(WIDTH, 3.6))
ax = fig.add_axes([0, 0.08, 0.68, 0.9])
ax.scatter(cells.lon, cells.lat, s=0.05, c="#e9b48a", lw=0, rasterized=True, zorder=0)
ax.scatter(fires.longitude, fires.latitude, s=0.6, c="#b30000", lw=0, rasterized=True, zorder=2)
borders(ax)
ax.set_title("a  127,294 WUI cells of 4 km (orange) and the 20,481 WUI fires of 2019 (red)")
reg = pd.Series(S["fires_by_state"]).groupby(lambda s: REG.get(s, "Other")).sum().sort_values()
ax2 = fig.add_axes([0.82, 0.2, 0.17, 0.6])
ax2.barh(reg.index, reg.values / 1000, color=C["LightGBM"]); xgrid(ax2)
ax2.set_xlabel("WUI fires 2001–2020 (thousands)"); ax2.set_title("b  Fires by region")
save(fig, "fig34_phase2_study_area")

# 35 main results
fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 3.0), sharey=False)
order = ["lightgbm_tuned", "lightgbm", "ensemble", "transformer", "gru", "logistic", "baseline_erc_pct_d1", "baseline_bi_pct_d1"]
for ax, (t, name) in zip(axs, TASKS.items()):
    ms = M[t]["models"]; ks = [k for k in order if k in ms][::-1]
    v = [ms[k]["auprc"] for k in ks]; lo = [ms[k]["auprc"] - ms[k]["auprc_ci"][0] for k in ks]
    hi = [ms[k]["auprc_ci"][1] - ms[k]["auprc"] for k in ks]
    ax.barh(range(len(ks)), v, xerr=[lo, hi], color=[COLS[k] for k in ks], error_kw=dict(lw=0.7))
    ax.axvline(M[t]["chance"], color="#333", lw=0.9, ls="--")
    for i, x in enumerate(v): ax.text(x + 0.008, i, f"{x:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(ks))); ax.set_yticklabels([NAMES[k] for k in ks] if ax is axs[0] else [])
    ax.set_xlim(0.3, 0.72); ax.set_title(name, fontsize=8.5); ax.set_xlabel("AUPRC, 2019"); xgrid(ax)
fig.suptitle("Contiguous US, 2019 (never trained on): dashed = chance; bars ±95% cluster bootstrap", x=0.01, ha="left", fontsize=8.5, y=1.02)
save(fig, "fig35_phase2_results")

# 36 region gain over ERC
fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
regs = ["West", "Southeast", "Midwest", "Plains", "Northeast"]; w = 0.27
for j, (t, col) in enumerate([("where", "#a99bff"), ("where_hist", C["LightGBM"]), ("when", C["Transformer"])]):
    br = M[t]["by_region"]
    g = [br[r]["lightgbm_tuned"] - br[r]["baseline_erc_pct_d1"] for r in regs]
    ax.bar(np.arange(5) + (j - 1) * w, g, w, color=col, label=TASKS[t])
ax.set_xticks(range(5)); ax.set_xticklabels([f"{r}\n({M['where']['by_region'][r]['n_fires']:,} fires)" for r in regs])
ax.set_ylabel("AUPRC gain over ERC percentile"); ygrid(ax); ax.legend(fontsize=7.5, ncol=3, loc="upper right")
ax.set_title("Tuned LightGBM minus the operational ERC percentile, by region (2019)")
save(fig, "fig36_phase2_regions")

# 37 additions: same-day weather, fire-danger inputs
fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
keys = [("lightgbm", "Weather to D−1"), ("lightgbm_plus_firedanger", "+ ERC/BI percentiles"), ("lightgbm_tuned", "Tuned"), ("lightgbm_sameday", "+ same-day weather (D)")]
for j, (k, lab) in enumerate(keys):
    v = [M[t]["models"][k]["auprc"] for t in TASKS]
    ax.bar(np.arange(3) + (j - 1.5) * 0.2, v, 0.2, label=lab, color=["#c9c0ff", "#9a9a9a", C["LightGBM"], "#2d1a99"][j])
ax.set_xticks(range(3)); ax.set_xticklabels(list(TASKS.values())); ax.set_ylim(0.45, 0.72); ygrid(ax)
ax.set_ylabel("AUPRC, 2019"); ax.legend(fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
save(fig, "fig37_phase2_inputs")

# 38 grid capture
fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.55))
qs = ["top1%", "top5%", "top10%", "top20%"]; mm = [("lightgbm", "Map model (LightGBM)", C["LightGBM"]),
     ("baseline_climatology", "Climatology (place + season)", "#ee9b00"), ("baseline_erc_pct_d1", "ERC percentile", "#9a9a9a"), ("random", "Random", "#d0d0d0")]
for j, (k, lab, col) in enumerate(mm):
    v = [G["models"][k]["fires_captured"][q] * 100 for q in qs]
    axs[0].bar(np.arange(4) + (j - 1.5) * 0.2, v, 0.2, color=col, label=lab)
axs[0].set_xticks(range(4)); axs[0].set_xticklabels(["Top 1%", "Top 5%", "Top 10%", "Top 20%"]); ygrid(axs[0])
axs[0].set_ylabel("% of 2019 WUI fires captured"); axs[0].legend(fontsize=7, loc="upper left")
axs[0].set_title(f"a  {G['cell_days']/1e6:.1f} M cell-days, {G['fires']:,} fires")
v = [G["models"][k]["auroc"] for k, _, _ in mm]
axs[1].barh(range(4)[::-1], v, color=[c for _, _, c in mm]); axs[1].set_yticks(range(4)[::-1])
axs[1].set_yticklabels(["Map model", "Climatology", "ERC pct", "Random"]); axs[1].set_xlim(0.4, 1); xgrid(axs[1])
for i, x in zip(range(4)[::-1], v): axs[1].text(x + 0.01, i, f"{x:.3f}", va="center", fontsize=7.5)
axs[1].set_title("b  AUROC over all cell-days")
save(fig, "fig38_phase2_grid_capture")

# 39 weekly maps
R = np.load(f"{P}/app_risk_weekly_u8.npy"); meta = json.load(open(f"{P}/app_meta.json"))
fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 3.9))
wk0 = pd.Timestamp(meta["week_start"][:10]); fw = ((fires.date - wk0).dt.days // 7).clip(0, 51)
for ax, w in zip(axs.ravel(), [10, 22, 31, 44]):
    o = np.argsort(R[w]); ax.scatter(cells.lon.values[o], cells.lat.values[o], c=R[w][o], cmap=RISK, vmin=0, vmax=255, s=0.08, lw=0, rasterized=True)
    f = fires[fw == w]; ax.scatter(f.longitude, f.latitude, s=1.2, c="#1d6fd1", lw=0, zorder=3)
    borders(ax); ax.set_title(f"Week of {(wk0 + pd.Timedelta(days=7*w)):%d %b} 2019 — {len(f)} fires (blue)", fontsize=8)
save(fig, "fig39_phase2_weekly_maps")

# 40 importance
fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.0))
for ax, t in zip(axs, ["where_hist_shap", "when_shap"]):
    e = list(I[t].items())[:12][::-1]
    ax.barh([k for k, _ in e], [v for _, v in e], color=C["LightGBM"] if "where" in t else C["Transformer"]); xgrid(ax)
    ax.set_title(("a  Where + history" if "where" in t else "b  When") + ": mean |SHAP|", fontsize=8.5); ax.tick_params(labelsize=7.5)
save(fig, "fig40_phase2_importance")

# 41 weather source test (E23)
E = json.load(open(str(REPO / "code" / "results" / "e23_gridmet_vs_era5.json")))
fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
srcs = [("ERA5-Land 9 km", "#9a9a9a"), ("gridMET 4 km", C["LightGBM"]), ("both", "#2d1a99")]
tl = {"where": "Where", "where_hist": "Where + history", "when": "When"}
for j, (s, col) in enumerate(srcs):
    v = [E[t][s]["AUPRC"] for t in tl]; lo = [E[t][s]["AUPRC"] - E[t][s]["ci"][0] for t in tl]; hi = [E[t][s]["ci"][1] - E[t][s]["AUPRC"] for t in tl]
    ax.bar(np.arange(3) + (j - 1) * 0.26, v, 0.26, yerr=[lo, hi], color=col, label=s, error_kw=dict(lw=0.7))
for i, t in enumerate(tl):
    d = E[t]["gridMET_minus_ERA5"]; ax.text(i, 0.7, f"gridMET − ERA5: {d['diff']:+.3f}\n[{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]", ha="center", fontsize=7.5)
ax.set_xticks(range(3)); ax.set_xticklabels(list(tl.values())); ax.set_ylim(0.4, 0.76); ygrid(ax)
ax.set_ylabel("AUPRC, 2019 (California)"); ax.legend(fontsize=7.5, ncol=3, loc="upper left")
ax.set_title("Same Phase 1 California samples and model, two weather sources")
save(fig, "fig41_weather_source_test")
