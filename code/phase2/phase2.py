"""Phase 2 pipeline (contiguous US, gridMET).  Run through run_phase2.bat.

    python phase2.py run  --root D:\\wildfire_data      every step, in order
    python phase2.py step <name> --root ...            one step

Every step writes a marker in <root>/markers when it has finished, and is
skipped after that (delete the marker to redo it).  A step whose inputs are
missing is reported as WAITING and the run carries on with the next one.
Logs: logs/phase2.log and logs/status.json next to this file.
"""
import argparse
import json
import os
import platform
import shutil
import sys
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from p2_common import (HERE, LOGS, LOGFILE, STATUS, GRIDMET_URL, GRIDMET_VARS,
                       GRIDMET_YEARS, GRIDMET_EXTRA, ELEV_FILE, Waiting, log, set_status)


# ------------------------------------------------------------------ steps
def step_sysinfo(root):
    info = {"python": sys.version, "platform": platform.platform(),
            "cpu_count": os.cpu_count()}
    try:
        import psutil
        vm = psutil.virtual_memory()
        info["ram_gb"] = round(vm.total / 2**30, 1)
        info["ram_free_gb"] = round(vm.available / 2**30, 1)
    except Exception as e:
        info["ram_err"] = repr(e)
    du = shutil.disk_usage(root)
    info["disk_free_gb"] = round(du.free / 2**30, 1)
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = p.name
            info["gpu_mem_gb"] = round(p.total_memory / 2**30, 1)
            x = torch.randn(2048, 2048, device="cuda")
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(20):
                x @ x
            torch.cuda.synchronize()
            info["gpu_matmul_ms"] = round((time.time() - t) / 20 * 1000, 2)
    except Exception as e:
        info["torch_err"] = repr(e)
    for mod in ("numpy", "pandas", "xarray", "netCDF4", "lightgbm", "geopandas", "pyogrio"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception as e:
            info[mod] = "ERR " + repr(e)
    (LOGS / "sysinfo.json").write_text(json.dumps(info, indent=1))
    log("sysinfo: " + json.dumps(info))


def step_fod(root):
    dst = root / "fod" / "FPA_FOD_20221014.sqlite"
    if dst.exists() and dst.stat().st_size > 900e6:
        return
    src = HERE / "inputs" / "fod.zip"
    if not src.exists():
        raise Waiting("inputs/fod.zip not found")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        z.extract("FPA_FOD_20221014.sqlite", dst.parent)
    log("FOD sqlite extracted: %.0f MB" % (dst.stat().st_size / 1e6))


def _download(url, dst, session, retries=6):
    """Resumable download; returns bytes on disk.  Verifies Content-Length."""
    part = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {"Range": "bytes=%d-" % have} if have else {}
            with session.get(url, stream=True, timeout=60, headers=headers) as r:
                if r.status_code == 416:          # already complete
                    os.replace(part, dst)
                    return dst.stat().st_size
                r.raise_for_status()
                if have and r.status_code != 206:  # server ignored Range
                    have = 0
                total = int(r.headers.get("Content-Length", 0)) + have
                with open(part, "ab" if have else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            size = part.stat().st_size
            if total and size != total:
                raise IOError("short file %d of %d" % (size, total))
            os.replace(part, dst)
            return size
        except Exception as e:
            log("  retry %d %s: %r" % (attempt + 1, dst.name, e))
            time.sleep(min(60, 5 * 2 ** attempt))
    raise IOError("download failed: " + url)


def _check_nc(path):
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        dims = {k: len(v) for k, v in ds.dimensions.items()}
        data_vars = [v for v in ds.variables if v not in ds.dimensions and v != "crs"]
    return dims, data_vars


def step_gridmet(root, workers=4):
    import requests
    d = root / "gridmet"
    d.mkdir(parents=True, exist_ok=True)
    names = ["%s_%d.nc" % (v, y) for y in GRIDMET_YEARS for v in GRIDMET_VARS]
    for n, url in GRIDMET_EXTRA.items():            # optional static files: never fail the step
        p = d / n
        if not p.exists():
            try:
                import requests as _rq
                _download(url, p, _rq.Session(), retries=3)
                log("  %s downloaded" % n)
            except Exception as e:
                log("  %s not available (%r) - elevation will be left out" % (n, e))
    ok_file = d / "verified.json"
    verified = json.loads(ok_file.read_text()) if ok_file.exists() else {}
    todo = [n for n in names if n not in verified]
    log("gridMET: %d files, %d still to fetch/verify" % (len(names), len(todo)))
    sess = requests.Session()
    sess.headers["User-Agent"] = "wildfire-final-year-project/1.0 (university research)"
    t0, done_bytes, fails = time.time(), 0, []

    def one(n):
        p = d / n
        if not p.exists():
            _download(GRIDMET_URL.format(name=n), p, sess)
        try:
            dims, dv = _check_nc(p)
        except Exception as e:           # corrupt -> delete, fetch again once
            log("  %s unreadable (%r) - downloading again" % (n, e))
            p.unlink()
            _download(GRIDMET_URL.format(name=n), p, sess)
            dims, dv = _check_nc(p)
        return n, p.stat().st_size, dims, dv

    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one, n): n for n in todo}
        for i, f in enumerate(as_completed(futs), 1):
            n = futs[f]
            try:
                n, size, dims, dv = f.result()
                verified[n] = {"bytes": size, "dims": dims, "vars": dv}
                done_bytes += size
                ok_file.write_text(json.dumps(verified, indent=0))
            except Exception as e:
                fails.append(n)
                log("  FAILED %s: %r" % (n, e))
            el = time.time() - t0
            rate = done_bytes / max(el, 1) / 1e6
            set_status("gridmet", files_done=len(verified), files_total=len(names),
                       mb_per_s=round(rate, 1), failed=fails)
            if i % 10 == 0 or i == len(todo):
                log("  gridMET %d/%d files this run, %.1f GB, %.1f MB/s"
                    % (i, len(todo), done_bytes / 1e9, rate))
    (LOGS / "gridmet_verified.json").write_text(json.dumps(verified, indent=0))
    if fails:
        raise RuntimeError("%d gridMET files failed; run again to retry" % len(fails))


STEPS = [
    ("sysinfo", step_sysinfo, []),
    ("fod", step_fod, []),
]


def _add(mod):
    try:
        m = __import__(mod)
        STEPS.extend(m.STEPS)
    except ModuleNotFoundError as e:
        if e.name != mod:
            raise


# later steps live in their own modules and register themselves here
for _mod in ("p2_blocks", "p2_samples"):
    _add(_mod)
STEPS.append(("gridmet", step_gridmet, []))
for _mod in ("p2_features", "p2_models", "p2_grid", "p2_cnn", "p2_export"):
    _add(_mod)


def _busy_elsewhere(name, root):
    """True if another window is running this step right now."""
    lk = root / "markers" / (name + ".lock")
    if lk.exists():
        try:
            import psutil
            pid = int(lk.read_text().strip() or 0)
            if pid and pid != os.getpid() and psutil.pid_exists(pid):
                return True
        except Exception:
            pass
    if name == "gridmet":       # a window started before locks existed
        parts = list((root / "gridmet").glob("*.part"))
        if any(time.time() - p.stat().st_mtime < 300 for p in parts):
            return True
    return False


def run_step(name, fn, root, force=False):
    try:
        return _run_step(name, fn, root, force)
    finally:
        lk = root / "markers" / (name + ".lock")
        try:
            if lk.exists() and lk.read_text().strip() == str(os.getpid()):
                lk.unlink()
        except Exception:
            pass


def _run_step(name, fn, root, force=False):
    mk = root / "markers" / (name + ".done")
    if mk.exists() and not force:
        log("%-12s already done" % name)
        set_status(name, state="done")
        return "done"
    if _busy_elsewhere(name, root):
        log("%-12s running in another window - skipped here" % name)
        return "busy"
    lk = root / "markers" / (name + ".lock")
    lk.parent.mkdir(parents=True, exist_ok=True)
    lk.write_text(str(os.getpid()))
    log("%-12s START" % name)
    set_status(name, state="running")
    t = time.time()
    try:
        fn(root)
    except Waiting as w:
        log("%-12s WAITING: %s" % (name, w))
        set_status(name, state="waiting", why=str(w))
        return "waiting"
    except (Exception, SystemExit) as e:
        log("%-12s FAILED: %r\n%s" % (name, e, traceback.format_exc()))
        set_status(name, state="failed", error=repr(e))
        return "failed"
    mk.parent.mkdir(parents=True, exist_ok=True)
    mk.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("%-12s DONE in %.1f min" % (name, (time.time() - t) / 60))
    set_status(name, state="done", minutes=round((time.time() - t) / 60, 1))
    return "done"


def _repair_empty_runs(root):
    """30 Dec: the first national export read the Puerto Rico geodatabase and
    produced empty tables that later steps marked as done.  Undo that once."""
    import shutil as _sh
    b = root / "blocks" / "blocks_west.csv.gz"
    if b.exists() and b.stat().st_size < 50e6:
        log("repair: blocks table from the wrong geodatabase found - removing it and the steps built on it")
        for f in (root / "blocks").glob("*"):
            f.unlink()
        for m in ("wui_export", "samples", "grid_cells", "grid_train", "grid_model", "grid_2019"):
            (root / "markers" / (m + ".done")).unlink(missing_ok=True)
        if (root / "grid").exists():
            _sh.rmtree(root / "grid", ignore_errors=True)
        if (root / "samples").exists():
            _sh.rmtree(root / "samples", ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "step", "list"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--root", default=r"D:\wildfire_data")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wait-hours", type=float, default=12.0,
                    help="keep checking for missing inputs (e.g. the WUI download) this long")
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    if a.cmd == "list":
        for n, _, deps in STEPS:
            print(n, deps)
        return
    if a.cmd == "step":
        fn = dict((n, f) for n, f, _ in STEPS)[a.name]
        run_step(a.name, fn, root, force=a.force)
        return
    _repair_empty_runs(root)
    t_start = time.time()
    while True:
        log("=" * 60)
        log("phase2 run, root %s, steps: %s" % (root, [n for n, _, _ in STEPS]))
        state = {}
        for name, fn, deps in STEPS:
            if any(state.get(d) != "done" for d in deps):
                log("%-12s skipped: needs %s" % (name, [d for d in deps if state.get(d) != "done"]))
                set_status(name, state="blocked", needs=deps)
                state[name] = "blocked"
                continue
            state[name] = run_step(name, fn, root)
        log("run finished: " + json.dumps(state))
        waiting = [n for n, v in state.items() if v == "waiting"]
        if not waiting or "failed" in state.values() or time.time() - t_start > a.wait_hours * 3600:
            break
        log("waiting for inputs (%s) - checking again in 5 minutes (close the window to stop)" % waiting)
        time.sleep(300)


if __name__ == "__main__":
    main()
