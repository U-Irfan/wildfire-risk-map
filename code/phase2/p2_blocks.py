"""Phase 2 step "wui_export": national WUI census blocks + FOD fires (contiguous US).

Looks for the SILVIS WUI geodatabase (4th or 5th edition) in, in order:
  <root>\\wui, this folder, ..\\job_a, %USERPROFILE%\\Downloads
as an unzipped .gdb folder, or as the RDS-2015-0012-4/-5 zip (then unzipped to
<root>\\wui).  Runs export_blocks.py (same code as job A) for the 48 states + DC.
Output: <root>\\blocks\\blocks_west.csv.gz, fires_in_wui_west.csv,
grid_points_west.csv.gz (the "west" names are kept from job A).
"""
import os
import sys
import zipfile
from pathlib import Path

from p2_common import HERE, LOGS, Waiting, log

CONUS = ("AL,AZ,AR,CA,CO,CT,DE,DC,FL,GA,ID,IL,IN,IA,KS,KY,LA,ME,MD,MA,MI,MN,MS,MO,"
         "MT,NE,NV,NH,NJ,NM,NY,NC,ND,OH,OK,OR,PA,RI,SC,SD,TN,TX,UT,VT,VA,WA,WV,WI,WY")


def _places(root):
    home = Path(os.environ.get("USERPROFILE", str(Path.home())))
    return [root / "wui", HERE, HERE.parent / "job_a", home / "Downloads", home / "Desktop"]


def _is_national(p):
    n = p.name.upper()
    return n.endswith(".GDB") and ("CONUS" in n or "US_STATES" in n)


def find_gdb(root):
    for d in _places(root):
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.gdb")) if d == root / "wui" else sorted(d.glob("*.gdb")):
            if p.is_dir() and _is_national(p):
                return p
        for p in d.glob("*/*.gdb"):            # one folder down (e.g. Data\)
            if p.is_dir() and _is_national(p):
                return p
    return None


def find_zip(root):
    for d in _places(root):
        if d.exists():
            for p in sorted(d.glob("RDS-2015-0012-[45]*.zip")):
                if p.stat().st_size > 1e9:
                    return p
    return None


def unzip_gdb(z, root):
    out = root / "wui"
    out.mkdir(parents=True, exist_ok=True)
    log("unzipping %s (%.1f GB) to %s" % (z, z.stat().st_size / 1e9, out))
    with zipfile.ZipFile(z) as zf:
        members = [m for m in zf.namelist()
                   if ".gdb/" in m and ("CONUS" in m.upper() or "US_STATES" in m.upper())]
        if not members:
            raise RuntimeError("no national .gdb inside %s; members e.g. %s" % (z, zf.namelist()[:10]))
        for i, m in enumerate(members):
            zf.extract(m, out)
    return find_gdb(root)


def step_wui_export(root):
    out = root / "blocks"
    need = [out / "blocks_west.csv.gz", out / "fires_in_wui_west.csv"]
    if all(p.exists() for p in need):
        return
    gdb = find_gdb(root)
    if gdb is None:
        z = find_zip(root)
        if z is None:
            raise Waiting("national WUI .gdb not found - download RDS-2015-0012-4 (or -5) "
                          "and put the zip or the unzipped .gdb in D:\\wildfire_data\\wui "
                          "or in your Downloads folder")
        gdb = unzip_gdb(z, root)
    fod = root / "fod" / "FPA_FOD_20221014.sqlite"
    if not fod.exists():
        raise Waiting("FOD sqlite not extracted yet")
    log("WUI geodatabase: %s" % gdb)
    sys.path.insert(0, str(HERE))
    sys.path.insert(1, str(HERE.parent / "pc_run"))       # repo layout
    import export_blocks
    rc = export_blocks.main(["--wui", str(gdb), "--fod", str(fod), "--out-dir", str(out),
                             "--states", CONUS, "--all-states", "--no-zip"])
    src = out / "blocks_export_log.txt"
    if src.exists():
        (LOGS / "blocks_export_log.txt").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    if rc not in (0, None):
        raise RuntimeError("export_blocks returned %s - see logs/blocks_export_log.txt" % rc)


STEPS = [("wui_export", step_wui_export, ["fod"])]
