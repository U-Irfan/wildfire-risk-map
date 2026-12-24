"""Freeze the 2020 test protocol (written before any 2020 scoring).

Everything here is decided on 2012-2019 only. The 2020 test is to be run
ONCE, exactly as written in results/test_protocol.json; nothing in it may be
changed after 2020 predictions or labels have been looked at. This script
reads only 2019-based results (model_choice.json, map_oct2019.json,
repeat_locations_v4.json, when_within_pair.json); it never loads 2020.

python experiments/test_protocol.py -> results/test_protocol.json
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import BLOCK, ERA5, FIXED, HISTORY, RESULTS  # noqa: E402
from wildfire.io import load_json, save_json, stamp  # noqa: E402

STRICT_M = 100


def main():
    mc = load_json("model_choice")
    mp = load_json("map_oct2019")
    rl = load_json("repeat_locations_v4")
    ww = load_json("when_within_pair")
    rf = mp["models"]["RF_best_v3"]["config"]
    g = rl["gains"]
    k = f"sym:either|{STRICT_M}"
    frozen = {}
    for var, c in mc.items():
        frozen[var] = {kk: c[kk] for kk in ("model", "history_length_days", "channels", "anomalies", "config",
                                            "best_iteration", "best_epoch", "unit_key", "members", "AUPRC_2019",
                                            "AUPRC_2019_ci95", "AUROC_2019")}
        frozen[var]["inputs"] = c["inputs"]
    proto = {
        "written": stamp(),
        "status": "FROZEN before any 2020 scoring. Run once; do not change after looking at 2020 output.",
        "data": {
            "test_rows": "split == 'test' (fire year 2020) of samples_all.csv (where tasks) and samples_xover.csv (when)",
            "inputs": "as in validation: ERA5-Land daily bands " + ", ".join(ERA5) + "; fixed " + ", ".join(FIXED)
                      + "; where_hist adds " + ", ".join(HISTORY + BLOCK),
            "block_values_2020": "keep data/history_features.csv as is: 2020 samples_all rows carry the original "
                                 "pipeline's 2010-map block values (HUDEN2010 / VEG2011PC), the same map as every "
                                 "training row; do NOT switch to HUDEN2020 / VEG2019PC. 'when' uses no block inputs.",
            "fire_history": "FOD 1992-2011 only (unchanged); rolling history is not used",
            "summary_features": "longhist.summary after the v4 fix (rain_days_since_wet: 0 = wet on d-1)",
        },
        "training": {
            "rows": "2012-2018 (split == 'train') only, exactly the rows used for the 2019 validation; 2019 is not "
                    "added (so the test measures the validated models, not a refit)",
            "procedure": "experiments/e17_map_oct2019.fit_fixed: LightGBM with n_estimators = best_iteration and "
                         "no early stopping; RF with the stated depth, 300 trees, min_samples_leaf 5; seed 0; "
                         "scaling statistics from the training rows",
        },
        "frozen_models": frozen,
        "map_model": {"model": "RF", "key": rf["key"], "desc": rf["desc"], "rf_config": rf.get("rf_config"),
                      "n_trees": 300, "min_samples_leaf": 5, "n_inputs": rf.get("n_inputs"),
                      "selection": rf.get("selection"),
                      "note": "October 2019 map metrics are selection-optimistic (the map RF was compared with other "
                              "map models on the same month). A 2020 map, if built, uses this RF unchanged."},
        "metrics": {
            "where, where_hist": {
                "primary": "AUPRC and AUROC on all 2020 rows of the task, with chance (= fire share); 95% interval "
                           "from a cluster bootstrap over pair_id (2,000 resamples, seed 0) AND a fire-week block "
                           "bootstrap (ISO week of the fire date); report both",
                "secondary_strict": {
                    "rule": f"symmetric de-duplication at {STRICT_M} m: drop every 2020 fire (with its whole pair_id "
                            f"group) and every 2020 no-fire sample that lies within {STRICT_M} m (haversine) of an "
                            "earlier fire, where earlier fire = any California FPA FOD fire of 1992-2011 (the "
                            "fire-history source) OR any 2012-2018 training fire sample (samples_all, split train, "
                            "label 1). Score the same metrics on what is left; report chance (it moves slightly "
                            "from 1/3).",
                    "why": (f"On 2019 (E21), fires within {STRICT_M} m of an earlier fire are "
                            f"{rl['share_within'][f'either|{STRICT_M}']['fires']:.1%} of fires but "
                            f"{rl['share_within'][f'either|{STRICT_M}']['no_fire']:.1%} of no-fire samples: near-exact "
                            "recurrence or repeat geocoding that the fire-history inputs, and the fixed inputs "
                            "fingerprinting training points, can recognise. Removing only the fires selects fires "
                            "that the history inputs mark as 'no past fire', which inverts that input (history "
                            "gain < 0 at 250 m), so the rule is symmetric. At 100 m most of the recurrence is gone "
                            "(fires-only gain falls from "
                            f"{g['RF']['all']['hist_block_minus_where']:+.3f} to "
                            f"{g['RF'][f'either|{STRICT_M}']['hist_block_minus_where']:+.3f} for RF) while "
                            f"{rl['subsets'][k]['n_fires']} of {rl['n_fires']} 2019 fires remain; at 250 m the "
                            "no-fire share near earlier fires reaches 25%, i.e. it measures fire density, not "
                            f"repeats. 2019 strict values for reference: RF where_hist gain "
                            f"{g['RF'][k]['hist_block_minus_where']:+.4f} "
                            f"[{g['RF'][k]['hist_block_minus_where_ci95'][0]:+.4f}, "
                            f"{g['RF'][k]['hist_block_minus_where_ci95'][1]:+.4f}], LightGBM "
                            f"{g['LightGBM'][k]['hist_block_minus_where']:+.4f}."),
                },
                "diagnostic": "fires-only removal (pair groups) at 1/50/100/250 m, as in E21, reported as a "
                              "diagnostic only",
            },
            "when": {
                "primary": "within-pair concordance (share of (fire, own control) pairs where the fire scores "
                           "higher, ties 0.5; chance 0.5) with pair_id and fire-week bootstrap intervals; AUPRC / "
                           "AUROC restricted to fires with exactly 2 controls (chance 1/3, 0.5)",
                "secondary": "pooled AUPRC / AUROC (comparable with earlier tables; mixes in a place signal, E20)",
                "strict": f"the same within-pair metrics after dropping pairs whose fire is within {STRICT_M} m of an "
                          "earlier fire (controls are the same point, so this is symmetric by construction)",
                "case_crossover": "ConditionalLogit (strata = pair_id) on the same 5 exposures (10-day means and day "
                                  "before), standardised with the 2012-2018 mean / sd stored in "
                                  "results/when_within_pair.json; report odds ratios per sd with 95% CI",
                "2019_reference": {lab: {"concordance": r["concordance"], "ci95": r["concordance_ci95_pair"]}
                                   for lab, r in ww.get("models", {}).items()},
            },
        },
        "comparisons_prespecified": [
            "where_hist: frozen LightGBM - RF (10 d raw) and frozen LightGBM - map RF, AUPRC difference (paired "
            "pair_id and fire-week bootstrap)",
            "where_hist: LSTM (best 2019 config) - frozen LightGBM",
            "where_hist minus where (fire-history + block gain), on all rows and on the strict subset",
            "when: LSTM - RF within-pair concordance",
        ],
        "multiplicity": "Only the comparisons listed above are tested on 2020; all other 2020 numbers are "
                        "descriptive. Intervals are 95% per comparison, no correction; say so in the report.",
        "reporting": "Report every number above once, whatever its direction; no re-tuning, no feature or threshold "
                     "changes, no second run. If a bug is found after the run, report the original numbers and "
                     "the corrected ones side by side.",
    }
    txt = json.dumps(proto, indent=2, sort_keys=True)
    proto["sha256_of_content"] = hashlib.sha256(txt.encode()).hexdigest()
    save_json("test_protocol", proto)
    print(json.dumps(proto["metrics"]["where, where_hist"]["secondary_strict"], indent=1))


if __name__ == "__main__":
    main()
