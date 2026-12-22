#!/usr/bin/env python3
"""
pull_extra.py - Earth Engine feature pulls for the wildfire project.
Runs on the student's PC (needs: pip install earthengine-api numpy; and a
one-off `earthengine authenticate`).  Every pull is resumable: run it again
and it carries on where it stopped.

Subcommands
  check      auth + dataset/band check + 3-sample dry run per samples file,
             measures time and EECU per request and prints run estimates
  history60  ERA5-Land daily, 7 bands, the 60 days before the sample date
             -> <band>_d0 .. <band>_d59 (d0 = date-60, d59 = date-1)
  clim       ERA5-Land 1991-2020 climatology for the sample's day of year
             (+-15 days) -> <band>_clim_mean, <band>_clim_sd
  static     NDVI, EVI (MOD13A1), elevation, slope, aspect (SRTM),
             population_density (GPWv4.11)
  patch      15x15 px 1 km patches (NDVI, EVI, elevation, slope, population
             density) + 10 days of MODIS LST, saved as .npz shards
  stage2     history60 + clim for samples_all / samples_xover / samples_mapmonth
  stage3     history60 + static + clim for every new_samples_*.csv
  stage4     patch for every new_samples_*.csv (needs --yes)
  all        stage2 + stage3 (+ stage4 with --patches --yes)
  estimate   print run-time / EECU estimates only
  zip        zip finished outputs per stage and samples file

Examples
  python -u pull_extra.py check
  python -u pull_extra.py history60 --samples samples_all.csv --out features60_all.csv --limit 200
  python -u pull_extra.py all
"""
import argparse
import collections
import csv
import datetime as dt
import glob
import io
import json
import math
import os
import random
import re
import sys
import threading
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

ee = None                                   # imported in init_ee()

HERE = os.path.dirname(os.path.abspath(__file__))
ERA5 = 'ECMWF/ERA5_LAND/DAILY_AGGR'
ERA5_SCALE = 11132
BANDS = ['temperature_2m_max', 'temperature_2m_min', 'dewpoint_temperature_2m',
         'total_precipitation_sum', 'u_component_of_wind_10m',
         'v_component_of_wind_10m', 'volumetric_soil_water_layer_1']
HIST_DAYS = 60
CLIM_START, CLIM_END = '1991-01-01', '2021-01-01'      # 1991..2020
CLIM_HALF = 15
MOD13 = 'MODIS/061/MOD13A1'
MOD11 = 'MODIS/061/MOD11A1'
SRTM = 'USGS/SRTMGL1_003'
GPW = 'CIESIN/GPWv411/GPW_Population_Density'
GPW_YEARS = [2000, 2005, 2010, 2015, 2020]
STATIC_COLS = ['NDVI', 'EVI', 'elevation', 'slope', 'aspect',
               'population_density']
STATIC_SCALE = 30
PATCH_STATIC = ['NDVI', 'EVI', 'elevation', 'slope', 'population_density']
PATCH_RADIUS = 7                           # 15 x 15 pixels
PATCH_DAYS = 10
PATCH_SCALE = 1000
PATCH_FILL = -9999
LST_BAND = 'LST_Day_1km'
DECIMALS = {'temperature_2m_max': 3, 'temperature_2m_min': 3,
            'dewpoint_temperature_2m': 3, 'total_precipitation_sum': 7,
            'u_component_of_wind_10m': 3, 'v_component_of_wind_10m': 3,
            'volumetric_soil_water_layer_1': 4,
            'NDVI': 0, 'EVI': 0, 'elevation': 1, 'slope': 4, 'aspect': 3,
            'population_density': 4}
OLD_FILES = [('all', 'samples_all.csv'), ('xover', 'samples_xover.csv'),
             ('mapmonth', 'samples_mapmonth.csv')]
# assumed cost per request (EECU-seconds) when `check` has not measured it
DEFAULT_EECU = {'history60': 2.0, 'clim': 30.0, 'static': 2.0, 'patch': 10.0}
DEFAULT_SEC = {'history60': 1.5, 'clim': 15.0, 'static': 1.5, 'patch': 5.0}
CALIB_FILE = 'eecu_calibration.json'
QUOTA_EECU_H = 150.0

NATIVE_PROJ = None                         # ERA5-Land native projection


# ---------------------------------------------------------------- logging --
class Log:
    def __init__(self):
        self.f = None
        self.lock = threading.Lock()

    def open(self, path):
        if self.f:
            self.f.close()
        self.f = open(path, 'a', encoding='utf-8')

    def __call__(self, msg=''):
        line = '[%s] %s' % (time.strftime('%Y-%m-%d %H:%M:%S'), msg)
        with self.lock:
            try:
                print(line, flush=True)
            except UnicodeEncodeError:
                print(line.encode('ascii', 'replace').decode(), flush=True)
            if self.f:
                self.f.write(line + '\n')
                self.f.flush()


log = Log()


class Abort(Exception):
    """Stop the whole run (auth failure, too many consecutive errors...)."""


# ---------------------------------------------------------------- samples --
Sample = collections.namedtuple('Sample', 'sid lat lon date')


def read_samples(path):
    out, seen, bad, dup = [], set(), 0, 0
    with open(path, newline='', encoding='utf-8-sig') as f:
        r = csv.DictReader(f)
        need = {'sample_id', 'lat', 'lon', 'date'}
        if not r.fieldnames or not need <= set(r.fieldnames):
            raise SystemExit('ERROR: %s needs columns %s, has %s'
                             % (path, sorted(need), r.fieldnames))
        for row in r:
            try:
                sid = row['sample_id'].strip()
                s = Sample(sid, float(row['lat']), float(row['lon']),
                           dt.date.fromisoformat(row['date'].strip()[:10]))
                if not (math.isfinite(s.lat) and math.isfinite(s.lon)):
                    raise ValueError
            except (ValueError, KeyError, AttributeError):
                bad += 1
                continue
            if sid in seen:
                dup += 1
                continue
            seen.add(sid)
            out.append(s)
    if bad or dup:
        log('  %s: skipped %d unreadable rows and %d duplicate sample_ids'
            % (os.path.basename(path), bad, dup))
    return out


def tag_of(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem.startswith('new_samples_'):
        return 'new_' + stem[len('new_samples_'):]
    if stem.startswith('samples_'):
        return stem[len('samples_'):]
    return stem


def doy_window(doy, half=CLIM_HALF):
    """Inclusive day-of-year range for ee.Filter.calendarRange; when lo > hi
    the filter wraps across the new year."""
    lo, hi = doy - half, doy + half
    if lo < 1:
        lo += 365
    if hi > 365:
        hi -= 365
    return lo, hi


def gpw_year(year):
    return min(GPW_YEARS, key=lambda y: (abs(y - year), -y))


# --------------------------------------------------------------- ee setup --
def init_ee(args):
    global ee, NATIVE_PROJ
    if ee is None:
        try:
            import ee as _ee
        except ImportError:
            raise Abort('earthengine-api is not installed: '
                        'python -m pip install earthengine-api')
        ee = _ee
    urls = [('high-volume', 'https://earthengine-highvolume.googleapis.com'),
            ('standard', None)]
    if args.endpoint == 'standard':
        urls = urls[1:]
    last = None
    for name, url in urls:
        try:
            if url:
                try:
                    ee.Initialize(project=args.project, url=url)
                except TypeError:            # older earthengine-api
                    ee.Initialize(project=args.project, opt_url=url)
            else:
                ee.Initialize(project=args.project)
            ee.Number(1).getInfo()
            log('Earth Engine ready (project %s, %s endpoint)'
                % (args.project, name))
            break
        except Exception as e:           # noqa: BLE001
            last = e
            log('  could not use the %s endpoint: %s' % (name, short(e)))
    else:
        raise Abort('Earth Engine login failed: %s\nFix: open a command '
                    'prompt and run  earthengine authenticate  (or python -c '
                    '"import ee; ee.Authenticate()"), then run this again. '
                    'Also check the project id (--project %s).'
                    % (short(last), args.project))
    if NATIVE_PROJ is None:
        try:
            p = with_retries(lambda: ee.Image(ee.ImageCollection(ERA5).first())
                             .select(0).projection().getInfo(), args)
            NATIVE_PROJ = ee.Projection(p['crs'], p.get('transform'))
        except Exception as e:           # noqa: BLE001
            log('  WARNING: could not read the ERA5-Land projection (%s); '
                'climatology uses the default grid' % short(e))


def short(e, n=300):
    s = ('%s: %s' % (type(e).__name__, e)).replace('\n', ' ')
    return s if len(s) <= n else s[:n] + '...'


def with_retries(fn, args, label='request', stats=None):
    """Call fn() (which ends in .getInfo()) with exponential backoff."""
    tries = max(1, args.tries)
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:           # noqa: BLE001
            if attempt == tries:
                raise
            wait_s = min(60.0, args.backoff_base * 2 ** (attempt - 1)) \
                * (0.5 + random.random())
            if stats is not None:
                stats['retries'] += 1
                if stats['retries'] <= 30 or stats['retries'] % 100 == 0:
                    log('  retry %d/%d in %.0fs (%s): %s'
                        % (attempt, tries - 1, wait_s, label, short(e, 160)))
            time.sleep(wait_s)


def points_fc(samples):
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([s.lon, s.lat]), {'sid': s.sid})
        for s in samples])


def _suffix_date(img):
    img = ee.Image(img)
    d = img.date().format('YYYYMMdd')
    names = img.bandNames().map(lambda b: ee.String(b).cat('_').cat(d))
    return img.rename(names)


def _date_index(name, bands, start):
    """'20120101_temperature_2m_max_20111102' -> (band, day offset)."""
    m = re.search(r'(?:^|_)(%s)_(\d{8})$' % '|'.join(map(re.escape, bands)),
                  name)
    if not m:
        return None, None
    d = dt.date(int(m.group(2)[:4]), int(m.group(2)[4:6]),
                int(m.group(2)[6:]))
    return m.group(1), (d - start).days


def modis_vi(date):
    c = ee.ImageCollection(MOD13).filterDate(
        (date - dt.timedelta(days=64)).isoformat(),
        (date - dt.timedelta(days=15)).isoformat()) \
        .sort('system:time_start', False)
    empty = ee.Image.constant([0, 0]).rename(['NDVI', 'EVI']) \
        .updateMask(ee.Image.constant(0))
    return ee.Image(ee.Algorithms.If(c.size().gt(0), c.first(), empty)) \
        .select(['NDVI', 'EVI'])


def gpw_image(year):
    y = gpw_year(year)
    return ee.Image(ee.ImageCollection(GPW).filterDate(
        '%d-01-01' % y, '%d-01-01' % (y + 1)).first()) \
        .select('population_density')


# ------------------------------------------------------------------ pulls --
def fmt(v, nd, full):
    if v is None:
        return ''
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ''
    if not math.isfinite(v):
        return ''
    if full or nd is None:
        return repr(v)
    if nd == 0:
        return str(int(round(v)))
    return repr(round(v, nd))


class HistoryPull:
    kind = 'history60'

    def __init__(self, args):
        self.args = args
        self.cols = ['%s_d%d' % (b, i) for b in BANDS for i in range(HIST_DAYS)]
        self.nd = [DECIMALS[b] for b in BANDS for _ in range(HIST_DAYS)]

    def key(self, s):
        return s.date

    def batch(self):
        return self.args.batch

    def build(self, key, samples):
        start = key - dt.timedelta(days=HIST_DAYS)
        img = ee.ImageCollection(ERA5).filterDate(start.isoformat(),
                                                  key.isoformat()) \
            .select(BANDS).map(_suffix_date).toBands()
        return img.reduceRegions(collection=points_fc(samples),
                                 reducer=ee.Reducer.first(), scale=ERA5_SCALE)

    def parse(self, key, samples, info):
        start = key - dt.timedelta(days=HIST_DAYS)
        bi = {b: i for i, b in enumerate(BANDS)}
        out = {}
        for f in info.get('features', []):
            p = f.get('properties') or {}
            sid = str(p.get('sid'))
            row = [None] * len(self.cols)
            for k, v in p.items():
                b, d = _date_index(k, BANDS, start)
                if b is not None and 0 <= d < HIST_DAYS:
                    row[bi[b] * HIST_DAYS + d] = v
            out[sid] = row
        return out


class ClimPull:
    kind = 'clim'

    def __init__(self, args):
        self.args = args
        self.cols = []
        self.nd = []
        for b in BANDS:
            self.cols += ['%s_clim_mean' % b, '%s_clim_sd' % b]
            self.nd += [DECIMALS[b] + 1, DECIMALS[b] + 1]

    def key(self, s):
        return s.date.timetuple().tm_yday

    def batch(self):
        return self.args.clim_batch

    def build(self, key, samples):
        lo, hi = doy_window(key)
        col = ee.ImageCollection(ERA5).filterDate(CLIM_START, CLIM_END) \
            .filter(ee.Filter.calendarRange(lo, hi, 'day_of_year')) \
            .select(BANDS)
        red = ee.Reducer.mean().combine(reducer2=ee.Reducer.stdDev(),
                                        sharedInputs=True)
        img = col.reduce(red)
        if NATIVE_PROJ is not None:
            img = img.setDefaultProjection(NATIVE_PROJ)
        return img.reduceRegions(collection=points_fc(samples),
                                 reducer=ee.Reducer.first(), scale=ERA5_SCALE)

    def parse(self, key, samples, info):
        out = {}
        for f in info.get('features', []):
            p = f.get('properties') or {}
            row = []
            for b in BANDS:
                row += [p.get(b + '_mean'), p.get(b + '_stdDev')]
            out[str(p.get('sid'))] = row
        return out


class StaticPull:
    kind = 'static'

    def __init__(self, args):
        self.args = args
        self.cols = list(STATIC_COLS)
        self.nd = [DECIMALS[c] for c in STATIC_COLS]

    def key(self, s):
        return s.date

    def batch(self):
        return self.args.static_batch

    def build(self, key, samples):
        dem = ee.Image(SRTM).select('elevation')
        img = ee.Image.cat(modis_vi(key), dem, ee.Terrain.slope(dem),
                           ee.Terrain.aspect(dem), gpw_image(key.year))
        return img.reduceRegions(collection=points_fc(samples),
                                 reducer=ee.Reducer.first(),
                                 scale=STATIC_SCALE)

    def parse(self, key, samples, info):
        out = {}
        for f in info.get('features', []):
            p = f.get('properties') or {}
            out[str(p.get('sid'))] = [p.get(c) for c in STATIC_COLS]
        return out


class PatchPull:
    kind = 'patch'

    def __init__(self, args):
        self.args = args

    def key(self, s):
        return s.date

    def batch(self):
        return self.args.patch_batch

    def build(self, key, samples):
        proj = ee.Projection('EPSG:5070').atScale(PATCH_SCALE)
        dem = ee.Image(SRTM).select('elevation')
        static = ee.Image.cat(modis_vi(key), dem, ee.Terrain.slope(dem),
                              gpw_image(key.year)).toFloat()
        start = key - dt.timedelta(days=PATCH_DAYS)
        lst = ee.ImageCollection(MOD11).filterDate(start.isoformat(),
                                                   key.isoformat()) \
            .select([LST_BAND]).map(_suffix_date).toBands().toFloat()
        stack = static.addBands(lst).reproject(proj)
        arr = stack.neighborhoodToArray(
            ee.Kernel.square(PATCH_RADIUS, 'pixels'), PATCH_FILL)
        return arr.reduceRegions(collection=points_fc(samples),
                                 reducer=ee.Reducer.first(), crs=proj,
                                 scale=PATCH_SCALE)

    def parse(self, key, samples, info):
        import numpy as np
        w = 2 * PATCH_RADIUS + 1
        start = key - dt.timedelta(days=PATCH_DAYS)
        out = {}
        for f in info.get('features', []):
            p = f.get('properties') or {}
            st = np.full((w, w, len(PATCH_STATIC)), np.nan, np.float32)
            ls = np.full((PATCH_DAYS, w, w), np.nan, np.float32)
            for ci, c in enumerate(PATCH_STATIC):
                st[:, :, ci] = _arr(p.get(c), w)
            for k, v in p.items():
                b, d = _date_index(k, [LST_BAND], start)
                if b and 0 <= d < PATCH_DAYS:
                    ls[d] = _arr(v, w)
            out[str(p.get('sid'))] = (st, ls)
        return out


def _arr(v, w):
    import numpy as np
    if v is None:
        return np.full((w, w), np.nan, np.float32)
    a = np.array(v, dtype=np.float64)
    if a.shape != (w, w):
        raise ValueError('patch has shape %s, expected %dx%d' % (a.shape, w, w))
    a[a <= PATCH_FILL + 0.5] = np.nan
    return a.astype(np.float32)


PULLS = {'history60': HistoryPull, 'clim': ClimPull, 'static': StaticPull,
         'patch': PatchPull}
OUT_PREFIX = {'history60': 'features60', 'clim': 'clim', 'static': 'static',
              'patch': 'patches'}


def make_tasks(pull, samples):
    groups = collections.OrderedDict()
    for s in sorted(samples, key=lambda s: (pull.key(s), s.sid)):
        groups.setdefault(pull.key(s), []).append(s)
    tasks = []
    n = max(1, pull.batch())
    for k, ss in groups.items():
        for i in range(0, len(ss), n):
            tasks.append((k, ss[i:i + n]))
    return tasks


# ----------------------------------------------------------- task runner --
def run_tasks(pull, tasks, args, label, on_ok, on_fail, total):
    """Run tasks in a thread pool.  A task = (key, [samples]) -> one
    .getInfo().  Retries with backoff; a batch that still fails is split in
    two and retried; a single sample that fails is passed to on_fail.
    on_ok(key, samples, parsed) runs in this (main) thread."""
    stats = {'retries': 0, 'ok': 0, 'failed': 0}
    queue = collections.deque(tasks)
    t0 = time.time()
    done = [0]
    next_report = [1000]
    last_report = [t0]
    consec = [0]

    def worker(key, samples):
        try:
            info = with_retries(lambda: pull.build(key, samples).getInfo(),
                                args, '%s %s, %d pts' % (label, key,
                                                         len(samples)), stats)
        except Exception as e:           # noqa: BLE001
            return 'fail', short(e)
        try:
            return 'ok', pull.parse(key, samples, info)
        except Exception:                # noqa: BLE001
            return 'fail', 'parse error: ' + traceback.format_exc(limit=3)

    def report(force=False):
        now = time.time()
        if not force and done[0] < next_report[0] and now - last_report[0] < 120:
            return
        while next_report[0] <= done[0]:
            next_report[0] += 1000
        last_report[0] = now
        mins = max(1e-9, (now - t0) / 60)
        rate = done[0] / mins
        left = total - done[0]
        eta = left / rate if rate > 0 else float('inf')
        log('[%s] %d/%d (%.1f%%)  %.0f samples/min  ETA %s  requests ok=%d '
            'retries=%d failed=%d' % (label, done[0], total,
                                      100.0 * done[0] / max(1, total), rate,
                                      fmt_min(eta), stats['ok'],
                                      stats['retries'], stats['failed']))

    ex = ThreadPoolExecutor(max_workers=args.workers)
    inflight = {}
    try:
        while queue or inflight:
            while queue and len(inflight) < args.workers * 2:
                key, ss = queue.popleft()
                inflight[ex.submit(worker, key, ss)] = (key, ss)
            fin, _ = wait(list(inflight), timeout=30,
                          return_when=FIRST_COMPLETED)
            for fut in fin:
                key, ss = inflight.pop(fut)
                status, payload = fut.result()
                if status == 'ok':
                    consec[0] = 0
                    stats['ok'] += 1
                    on_ok(key, ss, payload)
                    done[0] += len(ss)
                else:
                    consec[0] += 1
                    if consec[0] >= args.max_consecutive_failures:
                        raise Abort('%d requests in a row failed; last error:'
                                    ' %s' % (consec[0], payload))
                    if len(ss) > 1:
                        h = len(ss) // 2
                        log('  request failed for %s %s (%d pts), splitting:'
                            ' %s' % (label, key, len(ss), payload[:200]))
                        queue.appendleft((key, ss[h:]))
                        queue.appendleft((key, ss[:h]))
                    else:
                        stats['failed'] += 1
                        log('  FAILED %s sample %s: %s' % (label, ss[0].sid,
                                                           payload[:300]))
                        on_fail(key, ss[0], payload)
                        done[0] += 1
            report()
        report(force=True)
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    return stats


def fmt_min(m):
    if m == float('inf'):
        return '?'
    if m < 60:
        return '%.1f min' % m
    return '%dh%02dm' % (m // 60, m % 60)


# ------------------------------------------------------ CSV pull + resume --
def prepare_output(path, header):
    """Make sure `path` holds a valid CSV with `header`; drop a half-written
    last line and malformed rows; return the set of finished sample_ids."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        with open(path, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(header)
        return set()
    with open(path, 'rb+') as f:                 # cut a partial last line
        f.seek(0, 2)
        size = f.tell()
        if size:
            f.seek(size - 1)
            if f.read(1) != b'\n':
                pos = size - 1
                while pos > 0:
                    step = min(65536, pos)
                    f.seek(pos - step)
                    chunk = f.read(step)
                    i = chunk.rfind(b'\n')
                    if i >= 0:
                        pos = pos - step + i + 1
                        break
                    pos -= step
                f.truncate(pos)
                log('  %s: removed a half-written last line'
                    % os.path.basename(path))
    done, bad = set(), 0
    with open(path, newline='', encoding='utf-8') as f:
        r = csv.reader(f)
        h = next(r, None)
        if h is None:
            with open(path, 'w', newline='', encoding='utf-8') as g:
                csv.writer(g).writerow(header)
            return set()
        if h != header:
            raise Abort('%s exists but has different columns. Rename or '
                        'delete it and run again.' % path)
        for row in r:
            if len(row) == len(header) and row[0]:
                done.add(row[0])
            else:
                bad += 1
    if bad:
        tmp = path + '.fix'
        with open(path, newline='', encoding='utf-8') as f, \
                open(tmp, 'w', newline='', encoding='utf-8') as g:
            w = csv.writer(g)
            seen = set()
            for i, row in enumerate(csv.reader(f)):
                if i == 0 or (len(row) == len(header) and row[0]
                              and row[0] not in seen):
                    w.writerow(row)
                    if i:
                        seen.add(row[0])
        os.replace(tmp, path)
        log('  %s: dropped %d malformed rows' % (os.path.basename(path), bad))
    return done


def run_csv_pull(kind, samples_path, out_path, args):
    pull = PULLS[kind](args)
    label = '%s %s' % (kind, tag_of(samples_path))
    samples = read_samples(samples_path)
    header = ['sample_id'] + pull.cols
    done = prepare_output(out_path, header)
    todo = [s for s in samples if s.sid not in done]
    log('%s: %d samples, %d already done, %d to do -> %s'
        % (label, len(samples), len(done & {s.sid for s in samples}),
           len(todo), os.path.basename(out_path)))
    if args.limit and len(todo) > args.limit:
        todo = todo[:args.limit]
        log('  --limit: doing %d this run' % len(todo))
    failed_path = os.path.splitext(out_path)[0] + '_failed.csv'
    if not todo:
        if os.path.exists(failed_path):
            os.remove(failed_path)
        return {'total': len(samples), 'missing': 0, 'failed': 0}
    tasks = make_tasks(pull, todo)
    log('  %d requests (about %.1f samples each)'
        % (len(tasks), len(todo) / max(1, len(tasks))))
    f = open(out_path, 'a', newline='', encoding='utf-8')
    w = csv.writer(f)
    buf = []
    last = [time.time()]
    failed = []

    def flush(force=False):
        if buf and (force or len(buf) >= args.chunk or
                    time.time() - last[0] > 20):
            w.writerows(buf)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
            buf.clear()
            last[0] = time.time()

    def on_ok(key, ss, parsed):
        for s in ss:
            vals = parsed.get(s.sid)
            if vals is None:                # point not returned: all empty
                vals = [None] * len(pull.cols)
            buf.append([s.sid] + [fmt(v, nd, args.full_precision)
                                  for v, nd in zip(vals, pull.nd)])
        flush()

    def on_fail(key, s, err):
        failed.append([s.sid, s.date.isoformat(), s.lat, s.lon, err])

    try:
        stats = run_tasks(pull, tasks, args, label, on_ok, on_fail, len(todo))
    finally:
        flush(force=True)
        f.close()
        if failed:
            with open(failed_path, 'w', newline='', encoding='utf-8') as g:
                cw = csv.writer(g)
                cw.writerow(['sample_id', 'date', 'lat', 'lon', 'error'])
                cw.writerows(failed)
    done = prepare_output(out_path, header)
    missing = sum(1 for s in samples if s.sid not in done)
    if not failed and os.path.exists(failed_path) and missing == 0:
        os.remove(failed_path)
    log('%s finished: %d/%d samples in %s, %d failed this run, %d still '
        'missing' % (label, len(samples) - missing, len(samples),
                     os.path.basename(out_path), stats['failed'], missing))
    return {'total': len(samples), 'missing': missing,
            'failed': stats['failed']}


# ------------------------------------------------------------ patch pull --
def run_patch_pull(samples_path, out_dir, args):
    import numpy as np
    pull = PatchPull(args)
    tag = tag_of(samples_path)
    label = 'patch %s' % tag
    samples = sorted(read_samples(samples_path), key=lambda s: (s.date, s.sid))
    os.makedirs(out_dir, exist_ok=True)
    n_sh = (len(samples) + args.shard - 1) // args.shard
    todo_sh = [k for k in range(n_sh) if not os.path.exists(
        os.path.join(out_dir, 'shard_%05d.npz' % k))]
    n_todo = sum(len(samples[k * args.shard:(k + 1) * args.shard])
                 for k in todo_sh)
    log('%s: %d samples in %d shards of %d, %d shards (%d samples) to do'
        % (label, len(samples), n_sh, args.shard, len(todo_sh), n_todo))
    if not todo_sh:
        return {'total': len(samples), 'missing': 0, 'failed': 0}
    limit = args.limit if args.limit else n_todo
    budget = limit
    w = 2 * PATCH_RADIUS + 1
    nfail = 0
    for k in todo_sh:
        ss = samples[k * args.shard:(k + 1) * args.shard]
        if budget <= 0:
            log('  --limit reached; run again to continue with shard %d' % k)
            break
        budget -= len(ss)
        idx = {s.sid: i for i, s in enumerate(ss)}
        n = len(ss)
        st = np.full((n, w, w, len(PATCH_STATIC)), np.nan, np.float16)
        ls = np.zeros((n, PATCH_DAYS, w, w), np.uint16)
        ok = np.zeros(n, bool)
        failed = []

        def on_ok(key, batch, parsed):
            for s in batch:
                if s.sid in parsed:
                    a, b = parsed[s.sid]
                    i = idx[s.sid]
                    st[i] = np.clip(a, -65000, 65000).astype(np.float16)
                    raw = np.where(np.isfinite(b), np.round(b), 0)
                    ls[i] = np.clip(raw, 0, 65535).astype(np.uint16)
                    ok[i] = True

        def on_fail(key, s, err):
            failed.append([s.sid, s.date.isoformat(), s.lat, s.lon, err])

        tasks = make_tasks(pull, ss)
        stats = run_tasks(pull, tasks, args, '%s shard %d/%d' % (label, k + 1,
                                                                  n_sh),
                          on_ok, on_fail, n)
        nfail += stats['failed']
        final = os.path.join(out_dir, 'shard_%05d.npz' % k)
        tmp = os.path.join(out_dir, 'shard_%05d.tmp.npz' % k)
        np.savez_compressed(
            tmp, sample_id=np.array([s.sid for s in ss]),
            date=np.array([s.date.isoformat() for s in ss]),
            lat=np.array([s.lat for s in ss]), lon=np.array([s.lon for s in ss]),
            static=st, static_channels=np.array(PATCH_STATIC),
            lst_raw=ls, ok=ok,
            info=np.array(json.dumps({
                'static': 'float16 [n,15,15,5] NaN=missing; NDVI/EVI raw '
                          '(x0.0001), elevation m, slope deg, people/km2',
                'lst_raw': 'uint16 [n,10,15,15] MOD11A1 LST_Day_1km raw, '
                           'K = raw*0.02, 0 = missing; day 0 = date-10, '
                           'day 9 = date-1',
                'grid': 'EPSG:5070 at 1000 m, centred on the sample pixel, '
                        'row 0 = north'})))
        os.replace(tmp, final)
        if failed:
            with open(os.path.join(out_dir, 'shard_%05d_failed.csv' % k), 'w',
                      newline='', encoding='utf-8') as g:
                cw = csv.writer(g)
                cw.writerow(['sample_id', 'date', 'lat', 'lon', 'error'])
                cw.writerows(failed)
        log('  wrote %s (%d samples, %d ok)' % (os.path.basename(final), n,
                                                int(ok.sum())))
    left = sum(1 for k in range(n_sh) if not os.path.exists(
        os.path.join(out_dir, 'shard_%05d.npz' % k)))
    return {'total': len(samples), 'missing': left * args.shard if left else 0,
            'failed': nfail}


# ------------------------------------------------------ estimates / check --
def load_calib(args):
    p = os.path.join(args.dir, CALIB_FILE)
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except ValueError:
            pass
    return {}


def estimate(kind, samples_path, args, calib=None, quiet=False):
    calib = calib if calib is not None else load_calib(args)
    pull = PULLS[kind](args)
    samples = read_samples(samples_path)
    if kind == 'patch':
        samples = samples[:args.limit] if args.limit else samples
    n_tasks = len(make_tasks(pull, samples))
    c = calib.get(kind, {})
    eecu = c.get('eecu_per_request') or DEFAULT_EECU[kind]
    sec = c.get('sec_per_request') or DEFAULT_SEC[kind]
    src = 'measured' if c.get('eecu_per_request') else 'assumed'
    e_h = n_tasks * eecu / 3600.0
    t_min = n_tasks * sec / max(1, args.workers) / 60.0
    if not quiet:
        log('  estimate %-9s %-22s %7d samples %6d requests  ~%s  ~%.1f '
            'EECU-h (%s %.1f EECU-s/request)'
            % (kind, os.path.basename(samples_path), len(samples), n_tasks,
               fmt_min(t_min), e_h, src, eecu))
    return n_tasks, e_h, t_min


def parse_profile(text):
    """Sum the EECU column of an ee.profilePrinting() table."""
    total, col, found = 0.0, None, False
    for line in text.splitlines():
        cells = [c for c in re.split(r'\s{2,}|\t|,', line.strip()) if c]
        if not cells:
            continue
        if col is None:
            for i, c in enumerate(cells):
                if 'EECU' in c.upper():
                    col = i
                    break
            continue
        try:
            total += float(cells[col])
            found = True
        except (ValueError, IndexError):
            pass
    return total if found else None


def measure(pull, key, ss, args):
    t = time.time()
    prof = None
    buf = io.StringIO()
    if hasattr(ee, 'profilePrinting') and not args.no_profile:
        try:
            with ee.profilePrinting(destination=buf):
                info = with_retries(lambda: pull.build(key, ss).getInfo(),
                                    args)
            prof = parse_profile(buf.getvalue())
        except TypeError:
            info = with_retries(lambda: pull.build(key, ss).getInfo(), args)
        except Exception as e:           # noqa: BLE001
            if 'profil' not in str(e).lower():
                raise
            info = with_retries(lambda: pull.build(key, ss).getInfo(), args)
    else:
        info = with_retries(lambda: pull.build(key, ss).getInfo(), args)
    return pull.parse(key, ss, info), time.time() - t, prof, buf.getvalue()


def sample_files(args):
    d = args.dir
    old = [(t, os.path.join(d, f)) for t, f in OLD_FILES
           if os.path.exists(os.path.join(d, f))]
    new = [(tag_of(p), p) for p in sorted(glob.glob(os.path.join(
        d, 'new_samples_*.csv')))]
    return old, new


def cmd_check(args):
    init_ee(args)
    ok = True
    log('--- datasets')
    col = ee.ImageCollection(ERA5)
    first = ee.Image(col.limit(1, 'system:time_start', True).first())
    last = ee.Image(col.limit(1, 'system:time_start', False).first())
    info = with_retries(lambda: ee.Dictionary({
        'first': first.date().format('YYYY-MM-dd'),
        'last': last.date().format('YYYY-MM-dd'),
        'index': first.get('system:index'),
        'bands': first.bandNames()}).getInfo(), args)
    log('ERA5-Land daily: %s .. %s  (system:index e.g. %s)'
        % (info['first'], info['last'], info['index']))
    log('  bands (%d): %s' % (len(info['bands']), ', '.join(info['bands'])))
    miss = [b for b in BANDS if b not in info['bands']]
    if miss:
        log('ERROR: these ERA5-Land bands are missing: %s' % miss)
        ok = False
    for name, cid, want, is_col in [
            ('MOD13A1', MOD13, ['NDVI', 'EVI'], True),
            ('MOD11A1', MOD11, [LST_BAND], True),
            ('SRTM', SRTM, ['elevation'], False),
            ('GPWv4.11', GPW, ['population_density'], True)]:
        try:
            img = ee.Image(ee.ImageCollection(cid).first()) if is_col \
                else ee.Image(cid)
            bands = with_retries(lambda: img.bandNames().getInfo(), args)
            m = [b for b in want if b not in bands]
            log('%-9s %s bands ok' % (name, cid) if not m else
                'ERROR: %s %s lacks %s (has %s)' % (name, cid, m, bands))
            ok = ok and not m
        except Exception as e:           # noqa: BLE001
            log('ERROR: cannot open %s: %s' % (cid, short(e)))
            ok = False
    old, new = sample_files(args)
    files = old + new
    if not files:
        log('WARNING: no samples_*.csv / new_samples_*.csv in %s' % args.dir)
    calib = {}
    kinds_for = {}
    for t, p in old:
        kinds_for[p] = ['history60', 'clim']
    for t, p in new:
        kinds_for[p] = ['history60', 'clim', 'static'] + \
            (['patch'] if args.patches else [])
    for t, p in files:
        ss_all = read_samples(p)
        if not ss_all:
            continue
        ss = ss_all[:3]
        dmin = min(s.date for s in ss_all)
        dmax = max(s.date for s in ss_all)
        log('--- dry run %s (%d samples, %s .. %s)' % (os.path.basename(p),
                                                       len(ss_all), dmin, dmax))
        if dmin - dt.timedelta(days=HIST_DAYS) < \
                dt.date.fromisoformat(info['first']) or \
                dmax > dt.date.fromisoformat(info['last']):
            log('WARNING: some sample dates are outside ERA5-Land coverage')
        for kind in kinds_for[p]:
            pull = PULLS[kind](args)
            # one request the size of a typical real one (spread-out points,
            # all given the first sample's date) so the cost is realistic
            tasks = make_tasks(pull, ss_all)
            typical = max(1, min(pull.batch(), int(math.ceil(
                len(ss_all) / float(len(tasks))))))
            step = max(1, len(ss_all) // typical)
            cal = [ss[0]] + [s for s in ss_all[step::step]
                             if s.sid != ss[0].sid][:typical - 1]
            key0 = pull.key(ss[0])
            for key, batch in [(key0, [Sample(s.sid, s.lat, s.lon, ss[0].date)
                                       for s in cal])]:
                try:
                    res, secs, prof, ptxt = measure(pull, key, batch, args)
                except Exception as e:   # noqa: BLE001
                    log('ERROR: %s request failed: %s' % (kind, short(e)))
                    ok = False
                    continue
                log('  %-9s 1 request, %d pts, %.1fs, EECU-s=%s'
                    % (kind, len(batch), secs,
                       '%.2f' % prof if prof is not None else 'n/a'))
                if ptxt and args.verbose:
                    log(ptxt)
                c = calib.setdefault(kind, {'n': 0, 'sec': 0.0, 'eecu': 0.0,
                                            'eecu_n': 0})
                c['n'] += 1
                c['sec'] += secs
                if prof is not None:
                    c['eecu'] += prof
                    c['eecu_n'] += 1
                ok = show_result(kind, pull, batch[:3], res) and ok
    out = {}
    for k, c in calib.items():
        out[k] = {'sec_per_request': c['sec'] / c['n'],
                  'eecu_per_request': (c['eecu'] / c['eecu_n'])
                  if c['eecu_n'] else None}
    if out:
        with open(os.path.join(args.dir, CALIB_FILE), 'w') as f:
            json.dump(out, f, indent=1)
    log('--- estimates for the full run (%d workers)' % args.workers)
    print_estimates(args, out)
    log('CHECK %s' % ('PASSED' if ok else 'FAILED'))
    return 0 if ok else 1


def show_result(kind, pull, batch, res):
    good = True
    for s in batch:
        r = res.get(s.sid)
        if r is None:
            log('    %s: no result returned' % s.sid)
            good = False
            continue
        if kind == 'patch':
            import numpy as np
            a, b = r
            log('    %s %s: static finite %d/%d, LST finite %d/%d, '
                'centre NDVI=%s elev=%s' % (
                    s.sid, s.date, int(np.isfinite(a).sum()), a.size,
                    int(np.isfinite(b).sum()), b.size,
                    a[PATCH_RADIUS, PATCH_RADIUS, 0],
                    a[PATCH_RADIUS, PATCH_RADIUS, 2]))
            continue
        nn = sum(v is not None for v in r)
        if kind == 'history60':
            t0, t59 = r[0], r[HIST_DAYS - 1]
            log('    %s %s (%.3f,%.3f): %d/%d values, tmax d0=%s d59=%s, '
                'precip d59=%s, soil d59=%s' % (
                    s.sid, s.date, s.lat, s.lon, nn, len(r), t0, t59,
                    r[3 * HIST_DAYS + 59], r[6 * HIST_DAYS + 59]))
            vals = [v for v in r[:2 * HIST_DAYS] if v is not None]
            if vals and not all(180 < v < 340 for v in vals):
                log('    WARNING: temperatures outside 180-340 K')
                good = False
        elif kind == 'clim':
            log('    %s doy %d: %d/%d values, tmax mean=%s sd=%s, soil mean=%s'
                % (s.sid, s.date.timetuple().tm_yday, nn, len(r), r[0], r[1],
                   r[12]))
        else:
            log('    %s: %s' % (s.sid, dict(zip(pull.cols, r))))
        if nn == 0:
            log('    (all empty: sea/no-data pixel, or a problem)')
    return good


def print_estimates(args, calib=None):
    old, new = sample_files(args)
    tot_e, tot_t = 0.0, 0.0
    rows = []
    for t, p in old:
        for k in ('history60', 'clim'):
            rows.append(('2', k, p))
    for t, p in new:
        for k in ('history60', 'static', 'clim'):
            rows.append(('3', k, p))
    if args.patches:
        for t, p in new:
            rows.append(('4', 'patch', p))
    for st, k, p in rows:
        _, e, tm = estimate(k, p, args, calib)
        tot_e += e
        tot_t += tm
    log('  TOTAL ~%s, ~%.1f EECU-hours (Community quota %.0f / month)'
        % (fmt_min(tot_t), tot_e, QUOTA_EECU_H))
    return tot_e


# ----------------------------------------------------------------- stages --
def out_path(kind, tag, args):
    return os.path.join(args.dir, '%s_%s.csv' % (OUT_PREFIX[kind], tag))


def run_stage(stage, args):
    old, new = sample_files(args)
    jobs = []
    if stage == 2:
        for t, p in old:
            jobs += [('history60', t, p), ('clim', t, p)]
    elif stage == 3:
        for t, p in new:
            jobs += [('history60', t, p), ('static', t, p), ('clim', t, p)]
    elif stage == 4:
        for t, p in new:
            jobs.append(('patch', t, p))
    if not jobs:
        log('stage %d: nothing to do (no matching samples files in %s)'
            % (stage, args.dir))
        return 0
    if stage == 4:
        tot = 0.0
        log('stage 4 patch estimate (limit %s samples per file):'
            % (args.limit or 'none'))
        for k, t, p in jobs:
            tot += estimate(k, p, args)[1]
        log('  total ~%.1f EECU-hours (guard --max-eecu-hours %.0f)'
            % (tot, args.max_eecu_hours))
        if tot > args.max_eecu_hours:
            log('REFUSED: estimate is above --max-eecu-hours. Lower --limit '
                'or raise --max-eecu-hours.')
            return 3
        if not args.yes:
            log('Not started: add --yes to run the patch pull.')
            return 3
    init_ee(args)
    rc = 0
    for attempt in range(1, args.passes + 1):
        incomplete = 0
        for k, t, p in jobs:
            try:
                if k == 'patch':
                    r = run_patch_pull(p, os.path.join(
                        args.dir, 'patches_%s' % t), args)
                else:
                    r = run_csv_pull(k, p, out_path(k, t, args), args)
            except Abort as e:
                log('ABORTED %s %s: %s' % (k, t, e))
                rc = 2
                incomplete += 1
                break
            if r['missing']:
                incomplete += 1
        if not incomplete or args.limit:
            rc = 0 if not incomplete else rc
            break
        if attempt < args.passes:
            log('stage %d pass %d left %d pulls incomplete; waiting %d s, '
                'then retrying the missing samples' % (stage, attempt,
                                                       incomplete,
                                                       args.pass_wait))
            time.sleep(args.pass_wait)
            rc = 0
        else:
            rc = rc or 1
    make_zips(stage, args)
    return rc


def make_zips(stage, args):
    old, new = sample_files(args)
    files = old if stage == 2 else new
    logp = os.path.join(args.dir, 'run_extra_log.txt')
    made = []
    for t, p in files:
        if stage == 4:
            d = os.path.join(args.dir, 'patches_%s' % t)
            shards = sorted(glob.glob(os.path.join(d, 'shard_*.npz')))
            shards = [s for s in shards if '.tmp.' not in s]
            extra = sorted(glob.glob(os.path.join(d, 'shard_*_failed.csv')))
            per = max(1, args.zip_shards)
            for i in range(0, len(shards), per):
                zp = os.path.join(args.dir, 'extra_stage4_%s_part%02d.zip'
                                  % (t, i // per + 1))
                with zipfile.ZipFile(zp, 'w', zipfile.ZIP_STORED,
                                     allowZip64=True) as z:
                    for s in shards[i:i + per] + (extra if i == 0 else []):
                        z.write(s, 'patches_%s/%s' % (t, os.path.basename(s)))
                    if os.path.exists(logp):
                        z.write(logp, 'run_extra_log.txt')
                made.append(zp)
            continue
        kinds = ['history60', 'clim'] if stage == 2 else \
            ['history60', 'static', 'clim']
        names = []
        for k in kinds:
            op = out_path(k, t, args)
            for q in (op, os.path.splitext(op)[0] + '_failed.csv'):
                if os.path.exists(q):
                    names.append(q)
        if not names:
            continue
        lim = args.zip_split_mb * 1e6
        if not lim or sum(os.path.getsize(q) for q in names) <= lim:
            groups = [('', names)]
        else:                            # one zip per file, big files split
            groups = [('_' + os.path.splitext(os.path.basename(q))[0]
                       .replace('_%s' % t, ''), [q]) for q in names]
        for suffix, group in groups:
            parts = [[]]
            for q in group:
                if lim and os.path.getsize(q) > lim:
                    parts = split_csv_parts(q, lim)
                else:
                    parts[0].append((q, os.path.basename(q)))
            for pi, members in enumerate(parts):
                zp = os.path.join(args.dir, 'extra_stage%d_%s%s%s.zip' % (
                    stage, t, suffix,
                    '_part%02d' % (pi + 1) if len(parts) > 1 else ''))
                with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED,
                                     allowZip64=True) as z:
                    for item in members:
                        if isinstance(item[0], str):
                            z.write(item[0], item[1])
                        else:
                            z.writestr(item[1], item[0])
                    for q in (logp, os.path.join(args.dir, CALIB_FILE)):
                        if os.path.exists(q):
                            z.write(q, os.path.basename(q))
                made.append(zp)
    for zp in made:
        log('zipped %s (%.1f MB)' % (os.path.basename(zp),
                                     os.path.getsize(zp) / 1e6))
    return made


def split_csv_parts(path, lim):
    """Split a CSV into parts of about `lim` bytes, each with the header.
    Returns [[(bytes, name)], ...] (one list per zip)."""
    base = os.path.splitext(os.path.basename(path))[0]
    parts = []
    with open(path, 'rb') as f:
        header = f.readline()
        buf, size = [header], len(header)
        for line in f:
            buf.append(line)
            size += len(line)
            if size >= lim:
                parts.append([(b''.join(buf), '%s.part%02d.csv'
                               % (base, len(parts) + 1))])
                buf, size = [header], len(header)
        if len(buf) > 1 or not parts:
            parts.append([(b''.join(buf), '%s.part%02d.csv'
                           % (base, len(parts) + 1))])
    return parts


# ------------------------------------------------------------------- main --
def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--project', default='wildfire-final-year')
    common.add_argument('--workers', type=int, default=8)
    common.add_argument('--limit', type=int, default=None,
                        help='at most N samples this run (quick test); for '
                             'patch the default is 100000')
    common.add_argument('--chunk', type=int, default=500,
                        help='rows buffered before each write to the CSV')
    common.add_argument('--batch', type=int, default=40,
                        help='history60: points (same date) per request')
    common.add_argument('--clim-batch', type=int, default=1000,
                        help='clim: points (same day of year) per request')
    common.add_argument('--static-batch', type=int, default=100)
    common.add_argument('--patch-batch', type=int, default=25)
    common.add_argument('--shard', type=int, default=5000,
                        help='patch: samples per .npz shard')
    common.add_argument('--zip-shards', type=int, default=20,
                        help='patch: shards per upload zip')
    common.add_argument('--zip-split-mb', type=float, default=0,
                        help='zip: if a samples file\'s outputs exceed this, '
                             'make one zip per file and split big CSVs')
    common.add_argument('--tries', type=int, default=6)
    common.add_argument('--backoff-base', type=float, default=2.0)
    common.add_argument('--max-consecutive-failures', type=int, default=12)
    common.add_argument('--passes', type=int, default=3,
                        help='stage: re-run incomplete pulls up to N times')
    common.add_argument('--pass-wait', type=int, default=600)
    common.add_argument('--endpoint', choices=['highvolume', 'standard'],
                        default='highvolume')
    common.add_argument('--dir', default=HERE,
                        help='folder with the samples files and outputs')
    common.add_argument('--full-precision', action='store_true')
    common.add_argument('--patches', action='store_true',
                        help='include the patch pull (stage 4)')
    common.add_argument('--yes', action='store_true',
                        help='confirm the patch pull after the estimate')
    common.add_argument('--max-eecu-hours', type=float, default=40.0,
                        help='refuse a patch pull estimated above this')
    common.add_argument('--no-profile', action='store_true')
    common.add_argument('--verbose', action='store_true')
    common.add_argument('--log', default=None)
    ap = argparse.ArgumentParser(
        description='Earth Engine pulls for the wildfire project '
                    '(see the top of this file).')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check', parents=[common])
    for k, prefix in (('history60', 'features60'), ('clim', 'clim'),
                      ('static', 'static')):
        p = sub.add_parser(k, parents=[common])
        p.add_argument('--samples', required=True)
        p.add_argument('--out', help='default: %s_<tag>.csv' % prefix)
    p = sub.add_parser('patch', parents=[common])
    p.add_argument('--samples', required=True)
    p.add_argument('--out', help='output folder (default patches_<tag>)')
    for k in ('stage2', 'stage3', 'stage4', 'all', 'estimate', 'zip'):
        sub.add_parser(k, parents=[common])
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.dir = os.path.abspath(args.dir)
    log.open(args.log or os.path.join(args.dir, 'run_extra_log.txt'))
    if os.name == 'nt':                  # keep Windows awake while running
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        except Exception:                # noqa: BLE001
            pass
    log('=== pull_extra.py %s  (python %s)' % (' '.join(argv if argv is not None
                                                        else sys.argv[1:]),
                                               sys.version.split()[0]))
    try:
        return dispatch(args)
    except Abort as e:
        log('STOPPED: %s' % e)
        return 2
    except KeyboardInterrupt:
        log('Interrupted (Ctrl+C). Finished rows are saved; run again to '
            'resume.')
        os._exit(130)
    except Exception:                    # noqa: BLE001
        log('UNEXPECTED ERROR:\n' + traceback.format_exc())
        return 1


def resolve(p, args):
    if os.path.isabs(p):
        return p
    if os.path.exists(p):
        return os.path.abspath(p)
    return os.path.join(args.dir, p)


def dispatch(args):
    c = args.cmd
    if c == 'check':
        return cmd_check(args)
    if c == 'estimate':
        print_estimates(args)
        return 0
    if c == 'zip':
        for st in (2, 3, 4):
            make_zips(st, args)
        return 0
    if c in ('history60', 'clim', 'static'):
        sp = resolve(args.samples, args)
        op = resolve(args.out, args) if args.out else \
            out_path(c, tag_of(sp), args)
        init_ee(args)
        r = run_csv_pull(c, sp, op, args)
        return 0 if not r['missing'] else 1
    if c == 'patch':
        if args.limit is None:
            args.limit = 100000
        sp = resolve(args.samples, args)
        od = resolve(args.out, args) if args.out else \
            os.path.join(args.dir, 'patches_%s' % tag_of(sp))
        tot = estimate('patch', sp, args)[1]
        if tot > args.max_eecu_hours:
            log('REFUSED: ~%.1f EECU-h is above --max-eecu-hours %.0f'
                % (tot, args.max_eecu_hours))
            return 3
        if not args.yes:
            log('Not started: add --yes to run the patch pull.')
            return 3
        init_ee(args)
        r = run_patch_pull(sp, od, args)
        return 0 if not r['missing'] else 1
    if c in ('stage2', 'stage3', 'stage4'):
        if c == 'stage4' and args.limit is None:
            args.limit = 100000
        return run_stage(int(c[-1]), args)
    if c == 'all':
        rc = 0
        for st in (2, 3) + ((4,) if args.patches else ()):
            if st == 4 and args.limit is None:
                args.limit = 100000
            rc = max(rc, run_stage(st, args))
        return rc
    raise SystemExit('unknown command %s' % c)


if __name__ == '__main__':
    sys.exit(main())
