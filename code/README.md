# Modelling code: predicting wildfire starts at California's WUI

Python code for the final-year project models and experiments. The website
(`index.html`) and its README at the repo root are separate.

One sample is one place on one day. The label says whether a recorded fire
started there that day. Inputs are the 10 days before the day (never the day
itself) plus fixed inputs:

- daily, global (default): ERA5-Land max/min temperature, dewpoint, rain, wind
  u/v, top-layer soil moisture
- daily, US only (comparison only): GRIDMET erc, bi, fm100, fm1000, vs, rmin, vpd
- fixed: MODIS NDVI/EVI, SRTM elevation/slope/aspect (as sine and cosine), GPWv4 population density
- fire history: FPA FOD fires 1992-2011 within 1, 5 and 10 km and the
  distance to the nearest one (log1p)
- WUI block features: SILVIS California WUI blocks (2020 census blocks). Each
  sample point is joined to its block (point in polygon): housing density
  (`HUDEN2010`, or `HUDEN2020` for 2020 samples), wildland vegetation share
  (`VEG2011PC` / `VEG2019PC`), WUI class (`WUIFLAG2010` / `WUIFLAG2020`: intermix
  or interface) and block area (km2, EPSG:5070). Built by
  `python -m wildfire.blocks` into `data/block_features.csv`. **But the models
  read `data/history_features.csv`, where every `samples_all` row (2012-2020,
  2020 test rows included) is copied from the original pipeline's file, which
  used the 2010 map (`HUDEN2010` / `VEG2011PC`) for every year.** So the 2020
  where-task rows carry 2010-map block values (they equal the rebuilt
  2020-map values for only about 25% of rows); only rows outside `samples_all`
  (same-place controls, map cells) dated 2020 would get the 2020 map. The
  'when' task does not use block inputs, so this mismatch cannot reach it.
  The 2020 test keeps the original (2010-map) values, as frozen in
  `results/test_protocol.json`.
- `python -m wildfire.history` then writes `data/history_features.csv`, the extra
  inputs the models read: `housing_density`, `block_area` (both log1p),
  `vegetation_pc`, `past_fires_1km/5km/10km`, `nearest_past_fire_km` (log1p), the
  same columns and transforms as the original pipeline. Rows covered by the
  original pipeline's file (`data/history_features_original.csv`, the 74,568
  `samples_all` rows) are copied from it unchanged; other samples (same-place
  controls, map cells) use the rebuilt values. WUI class flags (`wui_intermix`,
  `wui_interface`) are kept as an optional extra, not a default input
- excluded: `road_dist_m` (a shortcut: alone it gave AUPRC 0.81) and `landcover`

Tasks:

| name | question | samples | 2019 chance AUPRC |
|---|---|---|---|
| `where` | which places? each fire vs 2 matched no-fire places (same year, +-30 days, same housing-density band) | `samples_all.csv` | 0.333 |
| `where_hist` | same, plus fire history and WUI block inputs | `samples_all.csv` | 0.333 |
| `when` | which days? each fire vs the same place 7 days before and after | `samples_xover.csv` | 0.4065 |

Years: train 2012-2018, validate 2019. **2020 is the locked test year:
`data.load_task` drops those rows as soon as the files are read, so nothing here
can score, tune on or look at them.**

## Setup

```
pip install -r requirements.txt
```

Data are not in git. Put them in `$WILDFIRE_WORK/data/` (default
`/home/claude/work/data/`): `samples_all.csv`, `features_all.csv`,
`samples_xover.csv`, `features_xover.csv`, and the FOD sqlite at
`$WILDFIRE_WORK/fod/Data/FPA_FOD_20221014.sqlite` (or set `WILDFIRE_FOD`), and the
unzipped SILVIS geodatabase at `$WILDFIRE_WORK/wui/CA_wui_block_1990_2020_change_v4.gdb`
(or set `WILDFIRE_WUI`).
Outputs go to `$WILDFIRE_WORK/results` and `$WILDFIRE_WORK/figures` and are
copied into `code/results` and `code/figures` here.

## Package `wildfire/`

| file | what it does |
|---|---|
| `config.py` | paths, input lists, input groups, figure style and colours |
| `history.py` | fire-history inputs from FOD (BallTree, haversine); `python -m wildfire.history` |
| `blocks.py` | WUI block inputs from the SILVIS block geodatabase; `python -m wildfire.blocks` |
| `build_samples.py` | new sample files with the original sampling rules: CA 2001-2011 (decade-matched WUI map), season-long 2019 map cells, western states from `pc_run/export_blocks.py` outputs; rolling 10-year fire history (`history_rolling.csv`; same-place controls use their case fire's date) and block inputs for them. Tests: `python -m pytest -q tests/` |
| `data.py` | loading, 2020 lock, clip to 0.1-99.9 percentiles and standardise on training rows (one scaling per daily variable across its 10 days), missing -> 0, arrays for flat and sequence models |
| `models.py` | logistic regression, random forest, LightGBM, and LSTM / GRU / temporal CNN / Transformer (PyTorch) with a shared head and training loop |
| `evaluate.py` | AUPRC, AUROC, best-threshold F1, top-third recall, paired cluster bootstrap over `pair_id` groups |
| `settings.py` | the settings chosen on 2019 in E0-E2, reused later without re-tuning |
| `regions.py` | k-means (k = 5) regions and North/Central/South latitude bands |
| `calibration.py` | prior correction (Dal Pozzolo et al. 2015) and reliability bins |
| `preds.py` | loads the saved 2019 predictions |

## Experiments (`experiments/`, run from `code/`, in this order)

| script | experiment | outputs |
|---|---|---|
| `e0_reproduction.py` | reproduce the original LR / RF / LSTM 2019 results, three tasks | `results/reproduction.json` |
| `e1_lightgbm.py` | LightGBM baseline (grid + early stopping on 2019) | `results/lightgbm.json` |
| `e2_deep.py` | LSTM tuning, GRU, temporal CNN, Transformer; best config x 3 seeds | `results/deep.json` |
| `e3_significance.py` | paired cluster bootstrap of AUPRC differences (2,000 resamples) | `results/significance.json` |
| `e4_rolling_origin.py` | train 2012..k-1, score year k, k = 2015-2019 | `results/rolling_origin.json`, `figures/rolling_origin.png` |
| `e5_spatial.py` | spatial hold-out regions inside California | `results/spatial.json`, `figures/spatial.png`, `figures/spatial_regions.png` |
| `e6_learning_curves.py` | 1k-18.7k training fires | `results/learning_curves.json`, `figures/learning_curves.png` |
| `e7_importance.py` | permutation importance by input group; SHAP for LightGBM | `results/importance.json`, `figures/importance.png`, `figures/shap_*.png` |
| `e8_ablations.py` | inputs added one group at a time; GRIDMET comparison | `results/ablations.json`, `figures/ablations.png` |
| `e9_size_cause.py` | results by fire size and by FOD cause | `results/size_cause.json`, `figures/size_cause.png` |
| `e10_calibration.py` | reliability; real base rate per cell-day; prior-corrected October 2019 map and risk levels | `results/calibration.json`, `figures/calibration.png`, `figures/risk_levels.png` |
| `e11_errors.py` | which fires are missed (month, region, size); PR curves | `results/errors.json`, `figures/errors.png`, `figures/pr_curves.png` |
| `e12_repeat_locations.py` | how much fires at the exact spot of a past fire drive the where + history score | `results/repeat_locations.json` |
| `e13_check_data.py` | 60-day pull vs the old 10-day inputs (agreement per band) | `results/data_check60.json` |
| `e13_history_length.py` | 10 / 30 / 60 days of weather, raw columns vs summary features | `results/history_length.json`, `figures/history_length.png` |
| `e14_anomalies.py` | weather against the 1991-2020 normal (anomalies) | `results/anomalies.json`, `figures/anomalies.png` |
| `e15_significance_v3.py` | best inputs vs 10 days, LSTM vs LightGBM, 3-seed ensembles | `results/significance_v3.json`, `results/seeds.json` |
| `e16_model_choice.py` | final choice per task on 2019 (simplest within the bootstrap noise) | `results/model_choice.json`, `figures/model_choice.png`, `figures/pr_curves.png` |
| `e17_map_oct2019.py` | October 2019 daily maps, capture rates, calibration; `--sensitivity` RF check (map RF = E16 rule restricted to RF: simplest within the noise of the best 2019 RF); `--rf-csv` | `results/map_oct2019.json`, `results/map_oct2019_predictions*.csv.gz` (not in git), `figures/map_oct2019_*.png` |
| `e18_map_shap.py` | per-cell-day top-5 SHAP input groups for the app (LightGBM, log-odds) | `results/map_oct2019_shap.json`, `results/map_oct2019_shap_top5.csv.gz` (not in git) |
| `e19_map_shap_rf.py` | exact TreeSHAP of the random-forest map model (E17b) on all October 2019 cell-days, top-5 groups (probability units); resumable steps `--fit`, `--time`, `--reduce`, `--check-fast`, `--run`, `--assemble` | `results/map_oct2019_shap_rf.json`, `results/map_oct2019_shap_top5_rf.csv.gz` (not in git) |
| `e20_when_within_pair.py` | 'when' scored within pairs (fire vs its own controls): concordance, 2-control AUPRC / AUROC, case-crossover conditional logistic regression (odds ratios per sd) | `results/when_within_pair.json`, `figures/when_within_pair.png` |
| `e21_repeat_locations_v4.py` | 2019 scores without fires near an earlier fire (1992-2011 FOD / 2012-2018 training fires; 1-250 m; fires-only and symmetric removal vs random removal) and the fire-history gain on each subset | `results/repeat_locations_v4.json`, `figures/repeat_locations.png` |
| `e22_week_bootstrap.py` | key differences with a fire-week block bootstrap next to the pair bootstrap; map with 7-day blocks | `results/week_bootstrap.json` |
| `test_protocol.py` | freezes the 2020 test (models, training rows, metrics, strict de-duplication rule, prespecified comparisons) before any 2020 scoring | `results/test_protocol.json` |

## Web app (`app/`)

| file | what it does |
|---|---|
| `app/page.html` | the page source (`index.html` without its data) |
| `app/build_app_data.py` | packs the RF and LightGBM October 2019 predictions, both models' top-5 explanations, fire starts, per-cell inputs and per-day weather into one compact JSON (base64 typed arrays) and writes `index.html` with it inlined: `python app/build_app_data.py --html ../index.html`. `--score-season` adds the weekly 2019 season days once their features are pulled; `--selftest-season` checks that path on the October inputs |
| `app/test_app.py` | headless Playwright check of `index.html` from file:// (console errors, model switch, cell panel, zoom, keyboard) and screenshots |

E13-E15 run deep and tabular models in separate processes (`--models LSTM`, `--models LightGBM RF`, then
`--report`): in one process an LSTM epoch was about 3x slower after LightGBM / RF fits. They need
`data/extra/features60_*.csv` and `clim_*.csv` (60-day ERA5-Land history and 1991-2020 climatology,
pulled by `pc_run/pull_extra.py`); `wildfire/longhist.py` builds the windows, anomalies and summary
features and `wildfire/longrun.py` runs the resumable units.

Example:

```
cd code
python -m wildfire.history
python -m wildfire.blocks
python experiments/e0_reproduction.py
python experiments/e1_lightgbm.py
python experiments/e2_deep.py          # resumable
python experiments/e3_significance.py  # needs E0-E2 predictions
...
```

`run_all.sh` runs everything in order. Every experiment saves after each finished unit (model, config, seed, year or region) and skips finished units when run again, so an interrupted run can simply be restarted. E3, E9, E10 and E11 read the 2019
predictions that E0-E2 save in `$WILDFIRE_WORK/cache/preds`. E4-E8 read the
chosen settings from `results/reproduction.json`, `lightgbm.json` and
`deep.json`, so run E0-E2 first.

## Protocol notes

- Sampling rules of the existing 2012-2020 files (recovered from the files;
  see `wildfire/build_samples.py`), and two differences between the tasks:
  - where task (`samples_all.csv`): a no-fire place is rejected if a **WUI**
    fire (the sampled fires only) lies in the same 0.1-degree box keyed by
    `round(lat, 1), round(lon, 1)` within +-3 days. Non-WUI fires do not block
    it (5.4% of no-fire rows have a non-WUI California fire in the box +-3 d).
  - when task (`samples_xover.csv`): a d-7 / d+7 control is dropped if **any**
    California FOD fire lies in the box keyed by `floor(lat / 0.1), floor(lon / 0.1)`
    within +-3 days. This drops more controls in busy boxes, so the share of
    fires varies by place (see E20).
  - housing-density bands (10 bins, deciles of the housing density of the
    fires' blocks) were cut using **all 2012-2020 fires, 2020 included**. This
    touches only the sampling design (which band a no-fire place is drawn
    from), never a model input or a score, but it is a use of 2020 fire
    locations at design time.
  - 2 val controls are dated January 2020 and 16 train controls January 2019
    (a control keeps its fire's split across New Year).
- Weather summary features (`longhist.summary`): days run oldest -> newest;
  `rain_days_since_wet` = days since the most recent day with >= 1 mm (0 if
  day d-1 was wet, W if none). Before v4 it was reversed (review F6); every
  summary-feature result was re-run (RESULTS.md, "v4 fixes").
- Rolling 10-year fire history (`history_rolling.csv`, not used by any
  experiment yet): same-place controls take the history at their case fire's
  date, so a d+7 control cannot count its own fire (review F5).
- The 1991-2020 climatology used for the anomaly inputs (E14) includes 2019
  and 2020 days (also days on and after each sample date). Anomalies were not
  chosen, so no headline uses it; use a 1991-2018 normal if they are revisited.

- Model selection uses 2019 everywhere: C for LR, depth for RF, config and
  number of trees for LightGBM, config and best epoch for the deep models. The
  2019 numbers are therefore slightly optimistic; the locked 2020 year is the
  unbiased check.
- Where the scored data must not choose anything (rolling-origin E4, spatial
  hold-out E5), the LSTM trains for the E0 best epoch and LightGBM for the E1
  number of trees, with no early stopping.
- F1 is the best F1 over thresholds (as in the original results).
- The flattened matrix is day-major (all variables of day -10, then day -9, ...),
  as in the original pipeline; this reproduces the original LR and RF results to
  4 decimals.
- `samples_mapmonth.csv`, `features_mapmonth.csv` and `fires_wui.csv` are needed for
  the October 2019 map scoring in E10.
