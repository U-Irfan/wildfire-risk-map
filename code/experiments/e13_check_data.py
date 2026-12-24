"""E13 step 0: check the 60-day pull against the old 10-day inputs.

For every sample in features60_{all,xover,mapmonth}.csv, d50-d59 of each
band should equal d0-d9 of the old features file (same ERA5-Land band and
days; the new pull is rounded to ~4 significant figures). Reports max abs
difference per band, the share of exact matches and of matches within the
rounding (relative 5e-4 or absolute 1e-6), missing shares, and checks that
the climatology files cover every sample. Feature files carry no labels,
so the 2020 rows can be compared without touching the locked labels.

python experiments/e13_check_data.py -> results/data_check60.json
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import DATA, ERA5  # noqa: E402
from wildfire.io import log_md, md_table, save_json, stamp  # noqa: E402
from wildfire.longhist import EXTRA, FILES, load_long  # noqa: E402

# rounding unit of the new pull per band (half a unit = largest expected difference)
UNIT = {b: 1e-3 for b in ERA5}
UNIT.update({"total_precipitation_sum": 1e-7, "volumetric_soil_water_layer_1": 1e-4})
OLD = {"where": "features_all.csv", "when": "features_xover.csv", "mapmonth": "features_mapmonth.csv"}


def main():
    out, rows = {}, []
    for kind, tag in FILES.items():
        new_cols = [f"{b}_d{50 + i}" for b in ERA5 for i in range(10)]
        old_cols = [f"{b}_d{i}" for b in ERA5 for i in range(10)]
        n = pd.read_csv(EXTRA / f"features60_{tag}.csv", usecols=["sample_id"] + new_cols).set_index("sample_id")
        o = pd.read_csv(DATA / OLD[kind], usecols=["sample_id"] + old_cols).set_index("sample_id")
        common = n.index.intersection(o.index)
        n, o = n.loc[common], o.loc[common]
        all60 = pd.read_csv(EXTRA / f"features60_{tag}.csv", usecols=lambda c: c != "sample_id")
        res = {"n_new": int(len(all60)), "n_old": int(len(o)), "n_common": int(len(common)),
               "missing_share_60": float(all60.isna().to_numpy().mean()), "bands": {}}
        del all60
        for b in ERA5:
            a = n[[f"{b}_d{50 + i}" for i in range(10)]].to_numpy(float)
            c = o[[f"{b}_d{i}" for i in range(10)]].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(c)
            d = np.abs(a - c)[ok]
            tol = 0.5 * UNIT[b] * (1 + 1e-6)
            r = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                 "share_exact": float((d == 0).mean()), "share_within_rounding": float((d <= tol).mean()),
                 "share_both_missing": float((~np.isfinite(a) & ~np.isfinite(c)).mean()),
                 "share_missing_mismatch": float((np.isfinite(a) != np.isfinite(c)).mean())}
            res["bands"][b] = r
            rows.append({"set": kind, "band": b, "max abs diff": r["max_abs_diff"], "mean abs diff": r["mean_abs_diff"],
                         "exact": r["share_exact"], "within rounding": r["share_within_rounding"],
                         "missing mismatch": r["share_missing_mismatch"]})
            print(rows[-1], flush=True)
        cl = pd.read_csv(EXTRA / f"clim_{tag}.csv")
        res["clim_rows"] = int(len(cl))
        res["clim_missing_share"] = float(cl.drop(columns="sample_id").isna().to_numpy().mean())
        res["clim_sd_zero_share"] = {b: float((cl[f"{b}_clim_sd"] <= 0).mean()) for b in ERA5}
        out[kind] = res
        save_json("data_check60", out)
        load_long(kind)  # build the aligned cache (2020 rows dropped for where / when)
    log_md(f"## E13 step 0: 60-day pull vs old 10-day inputs ({stamp()}) -> results/data_check60.json\n\n"
           "d50-d59 of the new pull compared with d0-d9 of the old features, every sample in the feature files "
           "(feature files carry no labels). 'within rounding' = |diff| <= half the rounding unit of the new pull (0.001 K and m/s for temperature, dewpoint and wind; 1e-4 m3/m3 for soil moisture; 1e-7 m for rain).\n\n"
           + md_table(rows, ["set", "band", "max abs diff", "mean abs diff", "exact", "within rounding",
                             "missing mismatch"],
                      fmt={"max abs diff": ".3g", "mean abs diff": ".3g"})
           + "\n\n" + "\n".join(f"- {k}: {v['n_new']} samples in 60-day file, {v['n_common']} matched to old file; "
                                f"missing share (60 days) {v['missing_share_60']:.4f}; clim rows {v['clim_rows']}, "
                                f"clim missing share {v['clim_missing_share']:.4f}; clim sd <= 0 share "
                                + ", ".join(f"{b.split('_')[0]}{'' if b != 'total_precipitation_sum' else '(rain)'} "
                                            f"{s:.4f}" for b, s in v["clim_sd_zero_share"].items())
                                for k, v in out.items()))


if __name__ == "__main__":
    main()
