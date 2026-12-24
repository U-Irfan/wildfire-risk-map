"""WUI block inputs from the SILVIS California WUI block data
(CA_wui_block_1990_2020_change_v4, 2020 census blocks, NAD83 Albers =
EPSG:5070).

Each sample point is joined to the block that contains it (point in
polygon). The decade matches the sample year: the 2010 map for samples
dated before 2020 (2011-2019), the 2020 map for 2020 onwards.
Note: history.build_extra overwrites these values with the original
pipeline's for every samples_all row (2010 map for all years, 2020
included), so the models see 2010-map values for 2020 where-task rows.

Fields used (per decade):
  housing density  HUDEN2010 / HUDEN2020   (housing units per km2)
  vegetation share VEG2011PC / VEG2019PC   (% wildland vegetation in block)
  WUI class        WUIFLAG2010 / WUIFLAG2020 (1 = intermix, 2 = interface, 0 = not WUI)
  block area       geometry area in EPSG:5070, km2 (same for both decades)

Output columns: blk_huden, blk_area_km2, blk_veg_pc, blk_intermix,
blk_interface. Written to data/block_features.csv keyed by sample_id
(all sample files stacked; sample_ids are unique across them).

Run:  python -m wildfire.blocks
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BLOCK_FILE, DATA, TASK_FILES, WORK

GDB = Path(os.environ.get("WILDFIRE_WUI", WORK / "wui" / "CA_wui_block_1990_2020_change_v4.gdb"))
BLOCK_COLS = ["blk_huden", "blk_area_km2", "blk_veg_pc", "blk_intermix", "blk_interface"]
FIELDS = {2010: ("HUDEN2010", "VEG2011PC", "WUIFLAG2010"),
          2020: ("HUDEN2020", "VEG2019PC", "WUIFLAG2020")}


def load_blocks():
    import geopandas as gpd  # noqa: F401
    import pyogrio
    cols = [c for f in FIELDS.values() for c in f] + ["BLK20"]
    g = pyogrio.read_dataframe(GDB, columns=cols)
    g = g.to_crs(5070)
    g["blk_area_km2"] = g.geometry.area / 1e6
    return g


def join(samples, blocks):
    import geopandas as gpd
    pts = gpd.GeoDataFrame(samples[["sample_id", "date"]].copy(),
                           geometry=gpd.points_from_xy(samples.lon, samples.lat), crs=4326).to_crs(5070)
    j = gpd.sjoin(pts, blocks, how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]  # a point on a shared edge: keep one block
    year = pd.to_datetime(j.date).dt.year.values
    out = pd.DataFrame({"sample_id": j.sample_id.values})
    for dec, (hu, veg, flag) in FIELDS.items():
        m = (year >= 2020) if dec == 2020 else (year < 2020)
        out.loc[m, "blk_huden"] = j.loc[m, hu].values
        out.loc[m, "blk_veg_pc"] = j.loc[m, veg].values
        out.loc[m, "_flag"] = j.loc[m, flag].values
    out["blk_area_km2"] = j.blk_area_km2.values
    out["blk_intermix"] = np.where(out._flag.isna(), np.nan, (out._flag == 1).astype(float))
    out["blk_interface"] = np.where(out._flag.isna(), np.nan, (out._flag == 2).astype(float))
    out["blk_id"] = j.BLK20.values
    return out.drop(columns="_flag")


def build():
    blocks = load_blocks()
    print(f"{len(blocks)} blocks read from {GDB.name}")
    files = [sf for sf, _ in TASK_FILES.values()]
    if (DATA / "samples_mapmonth.csv").exists():
        files.append("samples_mapmonth.csv")
    parts = []
    for sf in files:
        s = pd.read_csv(DATA / sf)
        b = join(s, blocks)
        print(f"{sf}: {len(b)} samples, {b.blk_huden.notna().mean():.4%} inside a block")
        parts.append(b)
    out = pd.concat(parts).drop_duplicates("sample_id")
    out[["sample_id"] + BLOCK_COLS].to_csv(BLOCK_FILE, index=False)
    out.to_csv(DATA / "block_features_with_ids.csv", index=False)
    print(f"-> {BLOCK_FILE}")
    return out


if __name__ == "__main__":
    build()
