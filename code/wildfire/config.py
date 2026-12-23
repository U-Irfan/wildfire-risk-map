"""Paths, input lists and plotting style shared by every experiment."""
import os
from pathlib import Path

# Data live outside the repo (large CSVs). Override with WILDFIRE_WORK.
WORK = Path(os.environ.get("WILDFIRE_WORK", Path.home() / "wildfire_work"))
DATA = WORK / "data"
CACHE = WORK / "cache"
RESULTS = WORK / "results"
FIGURES = WORK / "figures"
FOD_SQLITE = Path(os.environ.get(
    "WILDFIRE_FOD", WORK / "fod" / "Data" / "FPA_FOD_20221014.sqlite"))

for _p in (CACHE, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

N_DAYS = 10  # d0 = day -10 (oldest) ... d9 = day -1. The day itself is never used.

# ERA5-Land daily variables: the default (global) inputs.
ERA5 = [
    "temperature_2m_max", "temperature_2m_min", "dewpoint_temperature_2m",
    "total_precipitation_sum", "u_component_of_wind_10m",
    "v_component_of_wind_10m", "volumetric_soil_water_layer_1",
]
# GRIDMET daily variables: US-only, comparison only.
GRIDMET = ["erc", "bi", "fm100", "fm1000", "vs", "rmin", "vpd"]
# Fixed (single-value) default inputs.
# Aspect is an angle, so it enters as sine and cosine (as in the original pipeline).
FIXED = ["NDVI", "EVI", "elevation", "slope", "aspect_sin", "aspect_cos", "population_density"]
# Excluded: road_dist_m (shortcut), landcover (check only).
# Extra per-sample inputs (history_features.csv, same columns and transforms
# as the original pipeline; all already log1p-transformed except vegetation_pc):
BLOCK = ["housing_density", "block_area", "vegetation_pc"]          # SILVIS WUI block
HISTORY = ["past_fires_1km", "past_fires_5km", "past_fires_10km",
           "nearest_past_fire_km"]                                   # FOD 1992-2011
WUI_CLASS = ["wui_intermix", "wui_interface"]                        # optional, not default
EXTRA_FILE = DATA / "history_features.csv"           # combined file used by the models
ORIGINAL_EXTRA = DATA / "history_features_original.csv"  # from the original pipeline
BLOCK_FILE = DATA / "block_features.csv"             # rebuilt block join (blocks.py)

TASK_FILES = {
    "where": ("samples_all.csv", "features_all.csv"),
    "when": ("samples_xover.csv", "features_xover.csv"),
}

# Input groups for importance / ablation.
GROUPS = {
    "temperature": ["temperature_2m_max", "temperature_2m_min"],
    "humidity/dewpoint": ["dewpoint_temperature_2m"],
    "rain": ["total_precipitation_sum"],
    "wind": ["u_component_of_wind_10m", "v_component_of_wind_10m"],
    "soil moisture": ["volumetric_soil_water_layer_1"],
    "vegetation": ["NDVI", "EVI"],
    "terrain": ["elevation", "slope", "aspect_sin", "aspect_cos"],
    "population": ["population_density"],
    "fire history": HISTORY,
    "WUI block": BLOCK,
}

COLOURS = {
    "LR": "#257de0", "RF": "#f47230", "LSTM": "#00b894", "LightGBM": "#7b61ff",
    "GRU": "#0a9396", "TCN": "#ee9b00", "Transformer": "#9b2226",
    "chance": "#888888", "text": "#191919",
}
NAMES = {"LR": "Logistic regression", "RF": "Random forest", "LSTM": "LSTM",
         "LightGBM": "LightGBM", "GRU": "GRU", "TCN": "Temporal CNN",
         "Transformer": "Transformer"}


def set_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "Liberation Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "text.color": COLOURS["text"], "axes.labelcolor": COLOURS["text"],
        "xtick.color": COLOURS["text"], "ytick.color": COLOURS["text"],
        "axes.edgecolor": COLOURS["text"], "legend.frameon": False,
        "figure.figsize": (8, 4.5), "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    return plt
