"""Shared helpers for the phase 2 steps."""
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
LOGS.mkdir(exist_ok=True)
LOGFILE = LOGS / "phase2.log"
STATUS = LOGS / "status.json"

GRIDMET_URL = "https://www.northwestknowledge.net/metdata/data/{name}"
# 13 daily variables: weather + the NFDRS fire-danger outputs
GRIDMET_VARS = ["tmmx", "tmmn", "rmax", "rmin", "vpd", "pr", "srad", "vs", "th",
                "erc", "bi", "fm100", "fm1000"]
GRIDMET_YEARS = list(range(2000, 2022))   # 2000: 60-day history for Jan 2001; 2021: "when" controls up to 7 Jan 2021
# static extras: name -> URL (THREDDS file server of the same archive)
GRIDMET_EXTRA = {"gridmet_elevation.nc":
                 "http://www.reacchpna.org/thredds/fileServer/MET/elev/gridmet_elevation.nc"}
ELEV_FILE = "gridmet_elevation.nc"


class Waiting(Exception):
    """Inputs for a step are not there yet."""


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOGFILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def set_status(step, **kw):
    try:
        st = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    except Exception:
        st = {}
    st.setdefault(step, {}).update(kw, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, STATUS)


