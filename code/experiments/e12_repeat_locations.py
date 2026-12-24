"""E12: check on repeat locations in the fire-history inputs.

SHAP (E7) shows that a nearest past fire at almost zero distance pushes the
score up strongly. Some 1992-2011 FOD fires sit at exactly the same
coordinates as a later fire (repeat ignition spots, or records geocoded to
the same point). This script reports how often that happens for fires and
for no-fire samples, and re-scores the saved 2019 where + history
predictions with those fires (and their matched no-fire samples) removed.

python experiments/e12_repeat_locations.py -> results/repeat_locations.json
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.config import CACHE  # noqa: E402
from wildfire.data import load_task  # noqa: E402
from wildfire.evaluate import metrics  # noqa: E402
from wildfire.io import log_md, md_table, save_json, stamp  # noqa: E402
from wildfire.preds import aligned  # noqa: E402

import pandas as pd  # noqa: E402

THRESHOLDS_KM = [0.001, 0.05, 0.1]


def main():
    h = pd.read_csv(CACHE / "history_where.csv")[["sample_id", "hist_nearest_km"]]
    df = load_task("where").merge(h, on="sample_id")
    out = {"share_with_past_fire_within": {}}
    for t in THRESHOLDS_KM:
        out["share_with_past_fire_within"][f"{t * 1000:g} m"] = {
            "fires": float((df[df.label == 1].hist_nearest_km < t).mean()),
            "no_fire": float((df[df.label == 0].hist_nearest_km < t).mean())}
    va, preds = aligned("where_hist")
    va = va.merge(h, on="sample_id", how="left")
    fire_near = va[va.label == 1].set_index("pair_id").hist_nearest_km
    near = va.pair_id.map(fire_near).values
    rows = []
    out["rescored"] = {}
    for t in [None] + THRESHOLDS_KM:
        keep = np.ones(len(va), bool) if t is None else near >= t
        lab = "all 2019 fires" if t is None else f"drop fires with a past fire < {t * 1000:g} m"
        out["rescored"][lab] = {}
        for m, p in preds.items():
            r = metrics(va.label.values[keep], p[keep])
            out["rescored"][lab][m] = r
            rows.append({"subset": lab, "model": m, "n fires": int(va.label.values[keep].sum()),
                         "AUPRC": r["AUPRC"], "AUROC": r["AUROC"]})
    save_json("repeat_locations", out)
    srows = [{"distance": k, "fires": v["fires"], "no-fire": v["no_fire"]}
             for k, v in out["share_with_past_fire_within"].items()]
    log_md(f"## E12 Repeat locations in fire history ({stamp()}) -> results/repeat_locations.json\n\n"
           "Share of 2012-2019 samples with a 1992-2011 FOD fire within the distance:\n\n"
           + md_table(srows, ["distance", "fires", "no-fire"])
           + "\n\n2019 where + history AUPRC with those fires (and their matched no-fire samples) removed:\n\n"
           + md_table(rows, ["subset", "model", "n fires", "AUPRC", "AUROC"]))


if __name__ == "__main__":
    main()
