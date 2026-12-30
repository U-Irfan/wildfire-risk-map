"""Build the Phase 2 app (national weekly WUI risk map) from the PC exports.

    python build_app3.py <export_dir> <site_dir>

export_dir holds what the PC copies to phase2/logs/out:
  app_cells.parquet, app_risk_weekly_u8.npy, app_erc_weekly_u8.npy,
  app_fires_2019.parquet, app_meta.json, grid_2019_eval.json, metrics.json,
  importance.json (optional), sample_summary.json (optional), phase1_compare.json (optional)
site_dir gets index.html (copied) and data/*.
"""
import base64
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STEP = 1 / 24


def main(src, dst):
    src, dst = Path(src), Path(dst)
    (dst / "data").mkdir(parents=True, exist_ok=True)
    cells = pd.read_parquet(src / "app_cells.parquet")
    risk = np.load(src / "app_risk_weekly_u8.npy")
    erc = np.load(src / "app_erc_weekly_u8.npy")
    meta = json.loads((src / "app_meta.json").read_text())
    assert risk.shape == erc.shape == (meta["weeks"], len(cells))
    # grid geometry from the cells themselves
    lat0 = float(np.median(cells.lat + cells.iy * STEP))
    lon0 = float(np.median(cells.lon - cells.ix * STEP))
    states = sorted(cells.state.dropna().unique())
    sidx = cells.state.map({s: i for i, s in enumerate(states)}).fillna(255).astype(np.uint8).to_numpy()
    wui = np.clip(np.round(cells.wui_km2_2010.fillna(0).to_numpy() * 15), 0, 255).astype(np.uint8)
    hud = np.clip(np.round(cells.huden_2010.fillna(0).to_numpy()), 0, 65535).astype(np.uint16)
    iy, ix = cells.iy.to_numpy().astype(np.uint16), cells.ix.to_numpy().astype(np.uint16)
    n = len(cells)
    buf = iy.tobytes() + ix.tobytes() + hud.tobytes() + sidx.tobytes() + wui.tobytes()
    # binary arrays go out as base64 inside JSON: artifact hosts serve .bin files as
    # downloads that public-link visitors cannot fetch
    b64 = lambda b: json.dumps({"b64": base64.b64encode(b).decode()})
    (dst / "data" / "cells.json").write_text(b64(buf))
    for name, arr in (("risk", risk), ("erc", erc)):
        (dst / "data" / ("%s.json" % name)).write_text(b64(gzip.compress(arr.tobytes(), 9)))
    f = pd.read_parquet(src / "app_fires_2019.parquet")
    wk0 = np.datetime64(meta["week_start"][:10])
    f["week"] = np.clip(((f.date.values.astype("datetime64[D]") - wk0).astype(int)) // 7, 0, meta["weeks"] - 1)
    fires = [[round(a, 3), round(b, 3), int(w), round(float(s), 1)]
             for a, b, w, s in zip(f.latitude, f.longitude, f.week, f.fire_size)]
    (dst / "data" / "fires.json").write_text(json.dumps(fires, separators=(",", ":")))
    summary = {"n": n, "weeks": meta["weeks"], "week_start": meta["week_start"][:10],
               "risk_log10_range": meta["risk_log10_range"], "lat0": lat0, "lon0": lon0, "step": STEP,
               "width": int(ix.max()) + 2, "height": int(iy.max()) + 2, "states": states,
               "n_fires": len(fires)}
    for k in ("grid_2019_eval", "metrics", "importance", "sample_summary", "phase1_compare", "grid_model"):
        p = src / (k + ".json")
        if p.exists():
            summary[k] = json.loads(p.read_text())
    m = summary.get("metrics", {})
    for t in m.values():                      # keep only what the page shows
        for key in ("features", "tuning_trials"):
            t.pop(key, None)
    (dst / "data" / "summary.json").write_text(json.dumps(summary, separators=(",", ":")))
    shutil.copy(HERE / "states_lines.json", dst / "data" / "lines.json")
    shutil.copy(HERE / "index.html", dst / "index.html")
    print("built", dst, "cells", n, "weeks", meta["weeks"], "fires", len(fires),
          {p.name: p.stat().st_size for p in (dst / "data").iterdir()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
