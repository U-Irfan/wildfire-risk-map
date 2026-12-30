#!/usr/bin/env python3
"""
export_blocks.py - export SILVIS WUI census blocks, FPA FOD fires and a 5 km
map grid for the 11 western US states.  Runs locally (no Earth Engine).

Needs:  pip install geopandas pyogrio
Inputs:
  --wui  the SILVIS WUI change 1990-2020 block data (Radeloff et al., USFS
         RDS-2015-0012-4): the national .gdb folder, one .gpkg, or a folder
         that contains several per-state .gdb folders / .gpkg files.
  --fod  FPA_FOD_20221014.sqlite (table Fires).
Outputs (in --out-dir):
  blocks_west.csv.gz        one row per census block in the selected states
  fires_in_wui_west.csv     every FOD fire 2001-2020 in those states, with the
                            block it falls in (point-in-polygon) and the
                            block's attributes (empty if in no block)
  grid_points_west.csv.gz   5 km grid cell centres (EPSG:5070) whose centre is
                            in a block that is WUI in 2010 or 2020
  blocks_fields_matched.json  which source field fed which output column
  blocks_export_log.txt     the log
  blocks_outputs.zip        all of the above, ready to upload

Usage:
  python export_blocks.py --inspect            (list layers + fields, ~1 min)
  python export_blocks.py                      (full export, auto-finds inputs)
  python export_blocks.py --wui X.gdb --fod Y.sqlite --out-dir out
"""
import argparse
import csv
import datetime as dt
import gzip
import json
import os
import re
import sqlite3
import sys
import time
import traceback
import zipfile

WEST_FIPS = {'53': 'WA', '41': 'OR', '06': 'CA', '32': 'NV', '16': 'ID',
             '30': 'MT', '56': 'WY', '49': 'UT', '08': 'CO', '04': 'AZ',
             '35': 'NM'}
ALL_FIPS = {
    '01': 'AL', '02': 'AK', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO',
    '09': 'CT', '10': 'DE', '11': 'DC', '12': 'FL', '13': 'GA', '15': 'HI',
    '16': 'ID', '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY',
    '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA', '26': 'MI', '27': 'MN',
    '28': 'MS', '29': 'MO', '30': 'MT', '31': 'NE', '32': 'NV', '33': 'NH',
    '34': 'NJ', '35': 'NM', '36': 'NY', '37': 'NC', '38': 'ND', '39': 'OH',
    '40': 'OK', '41': 'OR', '42': 'PA', '44': 'RI', '45': 'SC', '46': 'SD',
    '47': 'TN', '48': 'TX', '49': 'UT', '50': 'VT', '51': 'VA', '53': 'WA',
    '54': 'WV', '55': 'WI', '56': 'WY', '72': 'PR'}
ABBR_TO_FIPS = {v: k for k, v in ALL_FIPS.items()}
STATE_NAMES = {
    'washington': 'WA', 'oregon': 'OR', 'california': 'CA', 'nevada': 'NV',
    'idaho': 'ID', 'montana': 'MT', 'wyoming': 'WY', 'utah': 'UT',
    'colorado': 'CO', 'arizona': 'AZ', 'new mexico': 'NM', 'texas': 'TX'}
# lon/lat boxes of the western states (padded), used only to lay out the grid
STATE_BBOX = {
    'WA': (-124.9, 45.5, -116.9, 49.1), 'OR': (-124.7, 41.9, -116.4, 46.3),
    'CA': (-124.5, 32.5, -114.1, 42.1), 'NV': (-120.1, 35.0, -114.0, 42.1),
    'ID': (-117.3, 41.9, -111.0, 49.1), 'MT': (-116.1, 44.3, -104.0, 49.1),
    'WY': (-111.1, 40.9, -104.0, 45.1), 'UT': (-114.1, 36.9, -109.0, 42.1),
    'CO': (-109.1, 36.9, -102.0, 41.1), 'AZ': (-114.9, 31.3, -109.0, 37.1),
    'NM': (-109.1, 31.3, -103.0, 37.1)}

# ---- field matching (case-insensitive regexes, first match wins) ----------
ID_PATTERNS = [r'^BLK20$', r'^GEOID20$', r'^BLK_?ID20$', r'^BLOCKID20$',
               r'^BLK10$', r'^GEOID10$', r'^BLOCKID10$', r'^GEOID$',
               r'^BLOCK_?ID$', r'^BLK_?ID$', r'^BLK\d*$', r'^GISJOIN$']
STATE_PATTERNS = [r'^STATEFP\d*$', r'^STATE_?FIPS$', r'^STFIPS\d*$',
                  r'^STATE_?FP$', r'^STATE$', r'^STATE_?ABBR$', r'^STATE_?ABBREV$', r'^STUSPS\d*$',
                  r'^ST_?ABBR$', r'^ST$', r'^STATE_?NAME$']
_YR = r'_?((?:19|20)\d{2}|\d{2})$'
YEAR_PATTERNS = {
    'huden': [r'^HUDEN' + _YR, r'^HU_?DEN' + _YR, r'^HDEN' + _YR,
              r'^HOUSING_?DEN(?:SITY)?' + _YR, r'^HU_?DENS(?:ITY)?' + _YR],
    'veg': [r'^VEG((?:19|20)\d{2})_?PC$', r'^VEG' + _YR, r'^WVEG' + _YR, r'^WILD_?VEG' + _YR,
            r'^VEG_?PCT' + _YR, r'^PCT_?VEG' + _YR, r'^PVEG' + _YR,
            r'^VEG_?P' + _YR, r'^WILDLAND_?VEG(?:_?PCT)?' + _YR],
    'wuiflag': [r'^WUIFLAG' + _YR, r'^WUI_?FLAG' + _YR, r'^WUI_?CODE' + _YR],
    'wuiclass': [r'^WUICLASS' + _YR, r'^WUI_?CLASS' + _YR, r'^WUI_?CLS' + _YR,
                 r'^WUI' + _YR],
}
FOD_COLUMNS = ['FOD_ID', 'LATITUDE', 'LONGITUDE', 'DISCOVERY_DATE',
               'FIRE_YEAR', 'FIRE_SIZE', 'STATE', 'NWCG_GENERAL_CAUSE',
               'NWCG_CAUSE_CLASSIFICATION']

LOGF = None


def log(msg=''):
    line = '[%s] %s' % (time.strftime('%Y-%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    if LOGF:
        LOGF.write(line + '\n')
        LOGF.flush()


class FieldError(Exception):
    pass


def _year4(s):
    y = int(s)
    if y < 100:
        y += 1900 if y >= 50 else 2000
    return y


def match_fields(fields, overrides=None):
    """Map logical names to source fields.  Returns dict with keys
    block_id, state (or None), huden/veg/wuiflag/wuiclass -> {year: field}."""
    overrides = overrides or {}
    upper = {f.upper(): f for f in fields}
    out = {'block_id': None, 'state': None,
           'huden': {}, 'veg': {}, 'wuiflag': {}, 'wuiclass': {}}
    for key, pats in (('block_id', ID_PATTERNS), ('state', STATE_PATTERNS)):
        for p in pats:
            hit = [f for f in fields if re.match(p, f, re.I)]
            if hit:
                out[key] = hit[0]
                break
    used = {out['block_id'], out['state']}
    for kind in ('wuiflag', 'wuiclass', 'huden', 'veg'):
        for p in YEAR_PATTERNS[kind]:
            for f in fields:
                if f in used:
                    continue
                m = re.match(p, f, re.I)
                if m:
                    y = _year4(m.group(1))
                    if 1985 <= y <= 2030 and y not in out[kind]:
                        out[kind][y] = f
                        used.add(f)
    for k, f in overrides.items():           # --map key=FIELD
        if f.upper() not in upper:
            raise FieldError('--map %s=%s: no such field. Fields are:\n  %s'
                             % (k, f, '\n  '.join(fields)))
        f = upper[f.upper()]
        m = re.match(r'^(huden|veg|wuiflag|wuiclass)_?(\d{4})$', k, re.I)
        if m:
            out[m.group(1).lower()][int(m.group(2))] = f
        elif k in ('block_id', 'state'):
            out[k] = f
        else:
            raise FieldError('--map key must be block_id, state or '
                             'huden_YYYY/veg_YYYY/wuiflag_YYYY/wuiclass_YYYY')
    missing = []
    if not out['block_id']:
        missing.append('block id (tried %s)' % ', '.join(ID_PATTERNS))
    if not out['huden']:
        missing.append('housing density per year (tried %s)'
                       % ', '.join(YEAR_PATTERNS['huden']))
    if not out['wuiflag'] and not out['wuiclass']:
        missing.append('WUI flag/class per year (tried %s)'
                       % ', '.join(YEAR_PATTERNS['wuiflag']
                                   + YEAR_PATTERNS['wuiclass']))
    if missing:
        raise FieldError(
            'Could not find these fields:\n  - ' + '\n  - '.join(missing)
            + '\nAll fields in the layer:\n  ' + '\n  '.join(fields)
            + '\nFix: rerun with e.g. --map block_id=MYFIELD '
              '--map huden_2020=MYFIELD2 (one --map per field).')
    return out


def output_columns(fm):
    cols = ['block_id', 'state', 'lat', 'lon', 'area_km2']
    cols += ['huden_%d' % y for y in sorted(fm['huden'])]
    cols += ['veg_%d' % y for y in sorted(fm['veg'])]
    wy = sorted(set(fm['wuiflag']) | set(fm['wuiclass']))
    cols += ['wui_flag_%d' % y for y in wy]
    cols += ['wui_class_%d' % y for y in sorted(fm['wuiclass'])]
    cols += ['is_wui_%d' % y for y in wy]
    return cols


def wui_years(fm):
    return sorted(set(fm['wuiflag']) | set(fm['wuiclass']))


# ---- state handling --------------------------------------------------------
def state_abbr_series(values, from_block_id):
    """Turn a pandas Series of state codes (FIPS / abbreviations / names) or
    block ids (GEOID, first 2 digits = state FIPS) into 2-letter abbreviations
    (None if unknown)."""
    import pandas as pd
    s = values.astype('string').str.strip()
    if from_block_id:
        s = s.str.replace(r'\.0$', '', regex=True)
        s = s.where(~s.str.fullmatch(r'\d{14}').fillna(False), '0' + s)
        code = s.str.slice(0, 2)
        return code.map(ALL_FIPS)
    num = s.str.fullmatch(r'\d{1,2}(\.0)?').fillna(False)
    out = pd.Series([None] * len(s), index=s.index, dtype='object')
    if num.any():
        code = s[num].str.replace(r'\.0$', '', regex=True).str.zfill(2)
        out[num] = code.map(ALL_FIPS)
    rest = ~num
    if rest.any():
        up = s[rest].str.upper()
        ab = up.where(up.isin(list(ABBR_TO_FIPS)), None)
        nm = s[rest].str.lower().map(STATE_NAMES)
        out[rest] = ab.fillna(nm)
    return out


# ---- dataset discovery -----------------------------------------------------
def find_datasets(path):
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise SystemExit('ERROR: %s does not exist' % path)
    if path.lower().endswith('.gdb') or os.path.isfile(path):
        return [path]
    found = []
    for root, dirs, files in os.walk(path):
        for d in list(dirs):
            if d.lower().endswith('.gdb'):
                found.append(os.path.join(root, d))
                dirs.remove(d)
        for f in files:
            if f.lower().endswith(('.gpkg', '.shp', '.fgb')):
                found.append(os.path.join(root, f))
    if not found:
        raise SystemExit('ERROR: no .gdb / .gpkg / .shp found in %s' % path)
    return sorted(found)


def autodetect(here):
    wui = fod = None
    cands = []
    for root, dirs, files in os.walk(here):
        depth = root[len(here):].count(os.sep)
        if depth > 3:
            dirs[:] = []
            continue
        for d in dirs:
            if d.lower().endswith('.gdb') and 'wui' in d.lower():
                cands.append(os.path.join(root, d))
        for f in files:
            fl = f.lower()
            if fl.startswith('fpa_fod') and fl.endswith('.sqlite') and not fod:
                fod = os.path.join(root, f)
            if fl.endswith('.gpkg') and 'wui' in fl:
                cands.append(os.path.join(root, f))
    cands.sort(key=lambda p: ('conus' not in p.lower(), p))
    if cands:
        nat = [c for c in cands if 'conus' in os.path.basename(c).lower()]
        if nat:
            wui = nat[0]
        else:   # several per-state files: use their common folder
            wui = os.path.commonpath(cands) if len(cands) > 1 else cands[0]
    return wui, fod


def pick_layer(path, want=None):
    import pyogrio
    layers = pyogrio.list_layers(path)
    if want:
        if want not in [l[0] for l in layers]:
            raise SystemExit('ERROR: layer %s not in %s; layers: %s'
                             % (want, path, [l[0] for l in layers]))
        return want
    polys = [l[0] for l in layers if l[1] and 'POLYGON' in str(l[1]).upper()]
    if not polys:
        raise SystemExit('ERROR: no polygon layer in %s; layers: %s'
                         % (path, layers.tolist()))
    if len(polys) == 1:
        return polys[0]
    named = [l for l in polys if re.search(r'block|wui|blk', l, re.I)]
    pool = named or polys
    best, bestn = pool[0], -1
    for l in pool:
        n = pyogrio.read_info(path, layer=l).get('features', 0) or 0
        if n > bestn:
            best, bestn = l, n
    return best


def inspect(datasets, args):
    import pyogrio
    ok = True
    for ds in datasets:
        log('=== %s' % ds)
        for name, gt in pyogrio.list_layers(ds):
            log('  layer %-40s geometry=%s' % (name, gt))
        layer = pick_layer(ds, args.layer)
        info = pyogrio.read_info(ds, layer=layer)
        log('  using layer: %s   features=%s   crs=%s'
            % (layer, info.get('features'), info.get('crs')))
        fields = list(info['fields'])
        dtypes = list(info.get('dtypes', [''] * len(fields)))
        log('  fields (%d):' % len(fields))
        for f, t in zip(fields, dtypes):
            log('    %-28s %s' % (f, t))
        try:
            fm = match_fields(fields, parse_maps(args.map))
        except FieldError as e:
            log('  FIELD MATCHING FAILED:\n' + str(e))
            ok = False
            continue
        log('  matched: block_id=%s  state=%s' % (fm['block_id'], fm['state']))
        for k in ('huden', 'veg', 'wuiflag', 'wuiclass'):
            log('    %-9s %s' % (k, {y: fm[k][y] for y in sorted(fm[k])}))
        cols = [c for c in [fm['block_id'], fm['state']] if c]
        for k in ('huden', 'veg', 'wuiflag', 'wuiclass'):
            cols += [fm[k][y] for y in sorted(fm[k])]
        df = pyogrio.read_dataframe(ds, layer=layer, columns=cols,
                                    read_geometry=False, max_features=3)
        log('  first rows:\n' + df.to_string())
    return ok


def parse_maps(items):
    out = {}
    for it in items or []:
        if '=' not in it:
            raise SystemExit('--map needs key=FIELD, got %r' % it)
        k, v = it.split('=', 1)
        out[k.strip()] = v.strip()
    return out


# ---- per-chunk processing --------------------------------------------------
def is_wui_from(flag, cls):
    """flag: Series (codes 0 non-WUI, 1 intermix, 2 interface; may be text);
    cls: Series of class names.  Returns (flag_code Series, bool Series)."""
    import pandas as pd
    code = None
    if flag is not None:
        num = pd.to_numeric(flag, errors='coerce')
        txt = flag.astype('string').str.lower()
        code = num.copy()
        code[num.isna() & txt.str.contains('intermix', na=False)] = 1
        code[num.isna() & txt.str.contains('interface', na=False)] = 2
        code[num.isna() & txt.notna() & ~txt.str.contains(
            'intermix|interface', na=False)] = 0
    if cls is not None:
        t = cls.astype('string').str.lower()
        c2 = pd.Series(0.0, index=cls.index)
        c2[t.str.contains('intermix', na=False)] = 1
        c2[t.str.contains('interface', na=False)] = 2
        c2[t.isna()] = float('nan')
        code = c2 if code is None else code.fillna(c2)
    isw = code.isin([1, 2])
    isw = isw.where(code.notna(), None)
    return code.astype('Int64'), isw


def blocks_table(gdf, fm, cols):
    import pandas as pd
    import geopandas as gpd
    g = gdf.to_crs(5070)
    out = pd.DataFrame(index=g.index)
    bid = g[fm['block_id']].astype('string').str.replace(r'\.0$', '', regex=True)
    out['block_id'] = bid
    out['state'] = g['_state']
    area = g.geometry.area
    cen = g.geometry.centroid
    cen_ll = gpd.GeoSeries(cen, crs=5070).to_crs(4326)
    out['lat'] = cen_ll.y.round(6)
    out['lon'] = cen_ll.x.round(6)
    out['area_km2'] = (area / 1e6).round(6)
    for y, f in sorted(fm['huden'].items()):
        out['huden_%d' % y] = pd.to_numeric(g[f], errors='coerce')
    for y, f in sorted(fm['veg'].items()):
        out['veg_%d' % y] = pd.to_numeric(g[f], errors='coerce')
    isw = {}
    for y in wui_years(fm):
        flag = g[fm['wuiflag'][y]] if y in fm['wuiflag'] else None
        cls = g[fm['wuiclass'][y]] if y in fm['wuiclass'] else None
        code, w = is_wui_from(flag, cls)
        out['wui_flag_%d' % y] = code
        isw[y] = w
    for y, f in sorted(fm['wuiclass'].items()):
        out['wui_class_%d' % y] = g[f].astype('string')
    for y in wui_years(fm):
        out['is_wui_%d' % y] = isw[y].map(
            {True: 1, False: 0}).astype('Int64')
    out = out.reindex(columns=cols)
    return out, g.geometry


def make_grid(states, km, extra_bounds_5070=None):
    """5 km grid cell centres (EPSG:5070) inside the lon/lat boxes of states."""
    import numpy as np
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 5070, always_xy=True)
    tri = Transformer.from_crs(5070, 4326, always_xy=True)
    step = km * 1000.0
    xs_all, ys_all = [], []
    boxes = []
    for st in states:
        if st in STATE_BBOX:
            boxes.append(STATE_BBOX[st])
    seen = set()
    for (x0, y0, x1, y1) in boxes:
        lon = np.concatenate([np.linspace(x0, x1, 50), np.full(50, x1),
                              np.linspace(x1, x0, 50), np.full(50, x0)])
        lat = np.concatenate([np.full(50, y0), np.linspace(y0, y1, 50),
                              np.full(50, y1), np.linspace(y1, y0, 50)])
        X, Y = tr.transform(lon, lat)
        ix0, ix1 = int(np.floor(X.min() / step)), int(np.ceil(X.max() / step))
        iy0, iy1 = int(np.floor(Y.min() / step)), int(np.ceil(Y.max() / step))
        gx, gy = np.meshgrid(np.arange(ix0, ix1), np.arange(iy0, iy1))
        gx, gy = gx.ravel(), gy.ravel()
        cx, cy = (gx + 0.5) * step, (gy + 0.5) * step
        lo, la = tri.transform(cx, cy)
        keep = (lo >= x0) & (lo <= x1) & (la >= y0) & (la <= y1)
        for a, b in zip(gx[keep], gy[keep]):
            if (a, b) not in seen:
                seen.add((a, b))
                xs_all.append(a)
                ys_all.append(b)
    if extra_bounds_5070 is not None:   # --all-states: whole layer extent
        x0, y0, x1, y1 = extra_bounds_5070
        for a in range(int(x0 // step), int(x1 // step) + 1):
            for b in range(int(y0 // step), int(y1 // step) + 1):
                if (a, b) not in seen:
                    seen.add((a, b))
                    xs_all.append(a)
                    ys_all.append(b)
    gx = np.array(xs_all, dtype='int64')
    gy = np.array(ys_all, dtype='int64')
    return gx, gy, (gx + 0.5) * step, (gy + 0.5) * step


def read_fires(fod, states, y0, y1):
    import pandas as pd
    if not os.path.isfile(fod):
        raise SystemExit('ERROR: FOD sqlite not found: %s' % fod)
    con = sqlite3.connect(fod)
    try:
        tabs = [r[0] for r in con.execute(
            "select name from sqlite_master where type in ('table','view')")]
        if 'Fires' not in tabs:
            raise SystemExit('ERROR: no table Fires in %s; tables: %s'
                             % (fod, tabs))
        have = [r[1] for r in con.execute('pragma table_info(Fires)')]
        miss = [c for c in FOD_COLUMNS if c not in have]
        if miss:
            raise SystemExit('ERROR: Fires is missing %s. Columns are: %s'
                             % (miss, have))
        q = ('SELECT %s FROM Fires WHERE FIRE_YEAR BETWEEN ? AND ? '
             'AND STATE IN (%s)' % (', '.join(FOD_COLUMNS),
                                    ','.join('?' * len(states))))
        df = pd.read_sql_query(q, con, params=[y0, y1] + list(states))
    finally:
        con.close()
    df['DISCOVERY_DATE'] = parse_fod_dates(df['DISCOVERY_DATE'])
    df.columns = [c.lower() for c in df.columns]
    return df


def parse_fod_dates(s):
    """FOD 2022: 'M/D/YYYY' text; older editions: Julian day numbers."""
    import pandas as pd
    num = pd.to_numeric(s, errors='coerce')
    out = pd.Series([None] * len(s), index=s.index, dtype='object')
    jul = num.notna() & (num > 2000000)
    if jul.any():
        out[jul] = pd.to_datetime(num[jul] - 2440587.5, unit='D') \
            .dt.strftime('%Y-%m-%d')
    rest = ~jul & s.notna()
    if rest.any():
        txt = s[rest].astype(str).str.strip().str.slice(0, 10)
        d = pd.to_datetime(txt, format='%m/%d/%Y', errors='coerce')
        d2 = pd.to_datetime(txt, format='%Y-%m-%d', errors='coerce')
        d = d.fillna(d2)
        out[rest] = d.dt.strftime('%Y-%m-%d')
    return out


def decade_for(year, years):
    prior = [y for y in years if y <= year]
    return max(prior) if prior else min(years)


# ---- main export -----------------------------------------------------------
def export(datasets, args):
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import pyogrio
    t0 = time.time()
    states = sorted(WEST_FIPS.values()) if not args.states else \
        [s.strip().upper() for s in args.states.split(',')]
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    p_blocks = os.path.join(out_dir, 'blocks_west.csv.gz')
    p_fires = os.path.join(out_dir, 'fires_in_wui_west.csv')
    p_grid = os.path.join(out_dir, 'grid_points_west.csv.gz')
    p_json = os.path.join(out_dir, 'blocks_fields_matched.json')

    # fires (points, EPSG:5070)
    fires = None
    if args.fod:
        fires = read_fires(args.fod, states, args.fire_years[0],
                           args.fire_years[1])
        fires = fires.dropna(subset=['latitude', 'longitude']) \
            .reset_index(drop=True)
        fpts = gpd.GeoDataFrame(
            {'fi': np.arange(len(fires))},
            geometry=gpd.points_from_xy(fires['longitude'], fires['latitude']),
            crs=4269).to_crs(5070)
        fx, fy = fpts.geometry.x.values, fpts.geometry.y.values
        log('fires %d-%d in %s: %d' % (args.fire_years[0], args.fire_years[1],
                                       ','.join(states), len(fires)))
    else:
        log('no --fod given: skipping fires_in_wui_west.csv')

    gx, gy, gcx, gcy = make_grid(states if not args.all_states else [],
                                 args.grid_km,
                                 None if not args.all_states else
                                 layer_bounds_5070(datasets, args))
    log('grid: %d candidate %g km cells' % (len(gx), args.grid_km))

    master_cols = None
    fire_parts, grid_parts = [], []
    n_blocks = 0
    matched_info = {}
    tmp_blocks = p_blocks + '.part'
    bf = gzip.open(tmp_blocks, 'wt', newline='', encoding='utf-8')
    try:
        for ds in datasets:
            layer = pick_layer(ds, args.layer)
            info = pyogrio.read_info(ds, layer=layer)
            fields = list(info['fields'])
            fm = match_fields(fields, parse_maps(args.map))
            cols = output_columns(fm)
            if master_cols is None:
                master_cols = cols
                bf.write(','.join(cols) + '\n')
            elif cols != master_cols:
                log('WARNING: %s has different fields; aligning to the first '
                    'dataset (missing columns left empty, extras dropped)' % ds)
            matched_info[ds] = {'layer': layer, 'block_id': fm['block_id'],
                                'state': fm['state'],
                                **{k: {str(y): f for y, f in fm[k].items()}
                                   for k in ('huden', 'veg', 'wuiflag',
                                             'wuiclass')}}
            nfeat = info.get('features') or 0
            log('%s  layer=%s  features=%d' % (os.path.basename(ds), layer,
                                                nfeat))
            # pass 1: attributes only -> FIDs of blocks in the chosen states
            fids, st_all = scan_states(ds, layer, fm, states, args, nfeat)
            log('  %d blocks in selected states' % len(fids))
            if len(fids) == 0:
                continue
            st_map = pd.Series(st_all, index=fids)
            need = [f for f in dict.fromkeys(
                [fm['block_id']] + [fm[k][y] for k in
                                    ('huden', 'veg', 'wuiflag', 'wuiclass')
                                    for y in fm[k]]) if f]
            # pass 2: geometry + attributes in chunks of FIDs
            for c0 in range(0, len(fids), args.chunk):
                cf = fids[c0:c0 + args.chunk]
                gdf = pyogrio.read_dataframe(ds, layer=layer, columns=need,
                                             fids=cf, fid_as_index=True)
                gdf['_state'] = st_map.reindex(gdf.index).values
                gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
                if gdf.crs is None:
                    raise SystemExit('ERROR: layer has no CRS')
                tab, geom = blocks_table(gdf, fm, master_cols)
                tab.to_csv(bf, header=False, index=False)
                n_blocks += len(tab)
                polys = gpd.GeoDataFrame({'bi': np.arange(len(tab))},
                                         geometry=geom.values, crs=5070)
                xmin, ymin, xmax, ymax = polys.total_bounds
                attrs = tab.drop(columns=['lat', 'lon']).reset_index(drop=True)
                attrs = attrs.rename(columns={'area_km2': 'block_area_km2',
                                              'state': 'block_state'})
                # fires
                if fires is not None:
                    sel = np.nonzero((fx >= xmin) & (fx <= xmax) &
                                     (fy >= ymin) & (fy <= ymax))[0]
                    if len(sel):
                        j = gpd.sjoin(fpts.iloc[sel], polys, how='inner',
                                      predicate='within')
                        if len(j):
                            part = attrs.iloc[j['bi'].values].copy()
                            part.insert(0, 'fi', j['fi'].values)
                            fire_parts.append(part)
                # grid
                sel = np.nonzero((gcx >= xmin) & (gcx <= xmax) &
                                 (gcy >= ymin) & (gcy <= ymax))[0]
                if len(sel):
                    gp = gpd.GeoDataFrame(
                        {'gi': sel}, geometry=gpd.points_from_xy(
                            gcx[sel], gcy[sel]), crs=5070)
                    j = gpd.sjoin(gp, polys, how='inner', predicate='within')
                    if len(j):
                        part = attrs.iloc[j['bi'].values].copy()
                        part.insert(0, 'gi', j['gi'].values)
                        grid_parts.append(part)
                log('  blocks %d/%d   fires matched so far %d   grid cells %d'
                    '   (%.1f min)'
                    % (min(c0 + args.chunk, len(fids)), len(fids),
                       sum(len(p) for p in fire_parts),
                       sum(len(p) for p in grid_parts),
                       (time.time() - t0) / 60))
    finally:
        bf.close()
    if master_cols is None:
        raise SystemExit('ERROR: no usable dataset')
    os.replace(tmp_blocks, p_blocks)
    log('wrote %s (%d blocks)' % (p_blocks, n_blocks))

    fm_years = [int(c.split('_')[-1]) for c in master_cols
                if c.startswith('is_wui_')]
    attr_cols = [c for c in master_cols if c not in ('lat', 'lon')]
    attr_cols = ['block_state' if c == 'state' else
                 'block_area_km2' if c == 'area_km2' else c for c in attr_cols]

    if fires is not None:
        if fire_parts:
            fp = pd.concat(fire_parts, ignore_index=True)
            fp = fp.drop_duplicates('fi', keep='first').set_index('fi')
        else:
            fp = pd.DataFrame(columns=attr_cols).rename_axis('fi')
        fp = fp.reindex(columns=attr_cols)
        res = fires.join(fp, how='left')
        if fm_years:
            dec = res['fire_year'].map(lambda y: decade_for(int(y), fm_years))
            isw = pd.Series(pd.NA, index=res.index, dtype='Int64')
            for y in fm_years:
                m = dec == y
                isw[m] = res.loc[m, 'is_wui_%d' % y].astype('Int64')
            res['wui_decade'] = dec
            res['is_wui_at_fire'] = isw
        res.to_csv(p_fires + '.part', index=False)
        os.replace(p_fires + '.part', p_fires)
        nin = res['block_id'].notna().sum()
        nw = int((res.get('is_wui_at_fire') == 1).sum()) if fm_years else 0
        log('wrote %s (%d fires, %d inside a block, %d in WUI at fire time)'
            % (p_fires, len(res), nin, nw))

    if grid_parts:
        gpart = pd.concat(grid_parts, ignore_index=True)
        gpart = gpart.drop_duplicates('gi', keep='first')
    else:
        gpart = pd.DataFrame(columns=['gi'] + attr_cols)
    keep_years = [y for y in args.grid_wui_years if 'is_wui_%d' % y in gpart]
    if not keep_years:
        keep_years = sorted(fm_years)[-2:]
        log('WARNING: grid WUI years %s not in data; using %s'
            % (args.grid_wui_years, keep_years))
    mask = pd.Series(False, index=gpart.index)
    for y in keep_years:
        mask |= gpart['is_wui_%d' % y].fillna(0).astype(int) == 1
    gpart = gpart[mask]
    from pyproj import Transformer
    tri = Transformer.from_crs(5070, 4326, always_xy=True)
    gi = gpart['gi'].values
    lo, la = tri.transform(gcx[gi], gcy[gi])
    grid = pd.DataFrame({
        'grid_id': ['g%d_%d' % (a, b) for a, b in zip(gx[gi], gy[gi])],
        'x_5070': gcx[gi], 'y_5070': gcy[gi],
        'lat': np.round(la, 6), 'lon': np.round(lo, 6)})
    grid = pd.concat([grid, gpart.drop(columns=['gi']).reset_index(drop=True)],
                     axis=1)
    grid = grid.rename(columns={'block_state': 'state'})
    grid.to_csv(p_grid + '.part', index=False, compression='gzip')
    os.replace(p_grid + '.part', p_grid)
    log('wrote %s (%d WUI grid cells, WUI in %s)' % (p_grid, len(grid),
                                                      keep_years))
    with open(p_json, 'w') as f:
        json.dump({'datasets': matched_info, 'states': states,
                   'output_columns': master_cols,
                   'grid_km': args.grid_km, 'grid_wui_years': keep_years,
                   'fire_years': args.fire_years}, f, indent=1)
    log('done in %.1f min' % ((time.time() - t0) / 60))


def scan_states(ds, layer, fm, states, args, nfeat):
    """Read only the state (or block id) column, in big chunks, and return
    the FIDs of the blocks in the chosen states plus their abbreviations."""
    import numpy as np
    import pyogrio
    tries = []
    if fm['state']:
        tries.append((fm['state'], False))
    tries.append((fm['block_id'], True))
    for sfield, from_id in tries:
        fids, st_all = [], []
        step, skip = 2000000, 0
        while True:
            df = pyogrio.read_dataframe(
                ds, layer=layer, columns=[sfield], read_geometry=False,
                fid_as_index=True, skip_features=skip, max_features=step)
            if len(df) == 0:
                break
            ab = state_abbr_series(df[sfield], from_id)
            keep = ab.notna() if args.all_states else ab.isin(states)
            fids.append(np.asarray(df.index.values)[keep.values])
            st_all.append(np.asarray(ab[keep].values, dtype=object))
            skip += len(df)
            log('  scanned %d/%d features (state from %s)'
                % (skip, nfeat, sfield))
            if len(df) < step:
                break
        fids = np.concatenate(fids) if fids else np.array([], 'int64')
        st_all = np.concatenate(st_all) if st_all else np.array([], object)
        if len(fids):
            return fids, st_all
        log('  no blocks in %s using field %s' % (','.join(states), sfield))
    return fids, st_all


def layer_bounds_5070(datasets, args):
    import pyogrio
    from pyproj import Transformer
    xs, ys = [], []
    for ds in datasets:
        layer = pick_layer(ds, args.layer)
        info = pyogrio.read_info(ds, layer=layer, force_total_bounds=True)
        b = info.get('total_bounds')
        tr = Transformer.from_crs(info['crs'], 5070, always_xy=True)
        X, Y = tr.transform([b[0], b[2], b[0], b[2]], [b[1], b[1], b[3], b[3]])
        xs += list(X)
        ys += list(Y)
    return min(xs), min(ys), max(xs), max(ys)


def make_zip(out_dir):
    names = ['blocks_west.csv.gz', 'fires_in_wui_west.csv',
             'grid_points_west.csv.gz', 'blocks_fields_matched.json',
             'blocks_export_log.txt']
    zp = os.path.join(out_dir, 'blocks_outputs.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for n in names:
            p = os.path.join(out_dir, n)
            if os.path.exists(p):
                z.write(p, n)
    log('wrote %s (%.1f MB)' % (zp, os.path.getsize(zp) / 1e6))


def main(argv=None):
    global LOGF
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--wui', help='WUI .gdb / .gpkg / folder (default: auto)')
    ap.add_argument('--fod', help='FPA_FOD_*.sqlite (default: auto)')
    ap.add_argument('--out-dir', default=here)
    ap.add_argument('--inspect', action='store_true',
                    help='list layers and fields, test matching, then stop')
    ap.add_argument('--layer', help='layer name (default: auto)')
    ap.add_argument('--map', action='append', metavar='KEY=FIELD',
                    help='force a field, e.g. --map huden_2020=HUDEN2020')
    ap.add_argument('--states', help='comma list (default: 11 western)')
    ap.add_argument('--all-states', action='store_true')
    ap.add_argument('--chunk', type=int, default=100000)
    ap.add_argument('--grid-km', type=float, default=5.0)
    ap.add_argument('--grid-wui-years', type=int, nargs='+',
                    default=[2010, 2020])
    ap.add_argument('--fire-years', type=int, nargs=2, default=[2001, 2020])
    ap.add_argument('--no-zip', action='store_true')
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    LOGF = open(os.path.join(args.out_dir, 'blocks_export_log.txt'), 'a',
                encoding='utf-8')
    try:
        log('export_blocks.py  python %s' % sys.version.split()[0])
        if not args.wui or (not args.fod and not args.inspect):
            aw, af = autodetect(here)
            args.wui = args.wui or aw
            args.fod = args.fod or af
        if not args.wui:
            log('ERROR: could not find the WUI data. Put the unzipped '
                'CONUS_WUI_block_1990-2020_change_v4.gdb folder (or a folder '
                'of per-state .gdb) next to this script, or pass --wui PATH.')
            return 2
        datasets = find_datasets(args.wui)
        log('WUI datasets: %s' % datasets)
        log('FOD: %s' % args.fod)
        if args.inspect:
            return 0 if inspect(datasets, args) else 3
        if not args.fod:
            log('WARNING: FPA_FOD sqlite not found - fires file will be '
                'skipped (pass --fod PATH)')
        export(datasets, args)
        if not args.no_zip:
            make_zip(args.out_dir)
        return 0
    except FieldError as e:
        log('ERROR: ' + str(e))
        return 3
    except SystemExit as e:
        if e.code not in (None, 0):
            log(str(e.code))
        raise
    except Exception:
        log('ERROR (unexpected):\n' + traceback.format_exc())
        return 1
    finally:
        LOGF.close()
        LOGF = None


if __name__ == '__main__':
    sys.exit(main())
