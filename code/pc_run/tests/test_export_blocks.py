"""Offline test for export_blocks.py on small synthetic WUI block layers
(GeoPackage and, where GDAL can write it, File Geodatabase) and a synthetic
FPA FOD sqlite.  Run:  python -m pytest -q tests/test_export_blocks.py"""
import gzip
import json
import os
import sqlite3
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

gpd = pytest.importorskip('geopandas')
pyogrio = pytest.importorskip('pyogrio')
from shapely.geometry import box  # noqa: E402
from pyproj import Transformer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import export_blocks as eb  # noqa: E402

TO5070 = Transformer.from_crs(4326, 5070, always_xy=True)
SITES = {'CA': ('06', (-120.0, 37.0)), 'NV': ('32', (-117.0, 39.0)),
         'TX': ('48', (-99.0, 31.0))}
N, SIDE = 10, 2000.0          # 10 x 10 blocks of 2 km per site


def site_origin(st):
    x, y = TO5070.transform(*SITES[st][1])
    return np.floor(x / 5000) * 5000, np.floor(y / 5000) * 5000


def wui_code(i, j, year):
    v = (i * 3 + j + year // 10) % 4          # 0..3
    return {0: 0, 1: 1, 2: 2, 3: 0}[v]


CLASS = {0: 'Low_Dens_NoVeg', 1: 'Med_Dens_Intermix', 2: 'High_Dens_Interface'}


def make_blocks(style='v4'):
    rows, geoms = [], []
    for st, (fips, _) in SITES.items():
        x0, y0 = site_origin(st)
        for i in range(N):
            for j in range(N):
                bid = '%s%013d' % (fips, i * 100 + j)
                g = box(x0 + i * SIDE, y0 + j * SIDE, x0 + (i + 1) * SIDE,
                        y0 + (j + 1) * SIDE)
                r = {}
                if style == 'v4':
                    r.update(BLK20=bid, STATE=st)
                    for y in (1990, 2000, 2010, 2020):
                        r['HUDEN%d' % y] = float(i + j + (y - 1990) / 10)
                        r['WUIFLAG%d' % y] = wui_code(i, j, y)
                        r['WUICLASS%d' % y] = CLASS[wui_code(i, j, y)]
                    for y in (1992, 2001, 2011, 2019):
                        r['VEG%d' % y] = float(10 * i + j) / 2
                    r['Shape_Area'] = SIDE * SIDE
                else:    # alternative naming: GEOID, numeric FIPS, text WUI
                    r.update(GEOID=bid, STATEFP=int(fips))
                    for y in (2010, 2020):
                        r['HUDEN_%d' % y] = float(i + j)
                        r['WUI%d' % y] = CLASS[wui_code(i, j, y)]
                rows.append(r)
                geoms.append(g)
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=5070)


def make_fod(path):
    recs = []
    fid = 1
    tri = Transformer.from_crs(5070, 4326, always_xy=True)
    expect = {}
    for st, (fips, _) in SITES.items():
        x0, y0 = site_origin(st)
        for k, (i, j) in enumerate([(0, 0), (3, 4), (9, 9), (5, 1)]):
            lon, lat = tri.transform(x0 + (i + 0.37) * SIDE,
                                     y0 + (j + 0.61) * SIDE)
            year = 2005 + 5 * k if k < 3 else 1995
            recs.append((fid, lat, lon, '7/%d/%d' % (k + 3, year), year,
                         1.5 * fid, st, 'Natural', 'Natural'))
            if st != 'TX' and year >= 2001:
                expect[fid] = ('%s%013d' % (fips, i * 100 + j), year, i, j)
            fid += 1
        # outside every block but in the state
        lon, lat = tri.transform(x0 - 30000, y0 - 30000)
        recs.append((fid, lat, lon, '8/1/2015', 2015, 3.0, st, 'Arson',
                     'Human'))
        if st != 'TX':
            expect[fid] = (None, 2015, None, None)
        fid += 1
    con = sqlite3.connect(path)
    con.execute('CREATE TABLE Fires (OBJECTID INTEGER, FOD_ID int, LATITUDE '
                'float, LONGITUDE float, DISCOVERY_DATE text, FIRE_YEAR int,'
                ' FIRE_SIZE float, STATE text, NWCG_GENERAL_CAUSE text, '
                'NWCG_CAUSE_CLASSIFICATION text, OTHER text)')
    con.executemany('INSERT INTO Fires VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                    [(r[0],) + r + ('x',) for r in recs])
    con.commit()
    con.close()
    return expect


def expected_grid(years=(2010, 2020)):
    out = {}
    for st in ('CA', 'NV'):
        x0, y0 = site_origin(st)
        for a in range(int(x0 // 5000) - 1, int(x0 // 5000) + 6):
            for b in range(int(y0 // 5000) - 1, int(y0 // 5000) + 6):
                cx, cy = (a + 0.5) * 5000, (b + 0.5) * 5000
                i, j = int((cx - x0) // SIDE), int((cy - y0) // SIDE)
                if 0 <= i < N and 0 <= j < N and \
                        any(wui_code(i, j, y) in (1, 2) for y in years):
                    out['g%d_%d' % (a, b)] = '%s%013d' % (SITES[st][0],
                                                          i * 100 + j)
    return out


def run(tmp, wui, extra=()):
    out = os.path.join(tmp, 'out')
    rc = eb.main(['--wui', wui, '--fod', os.path.join(tmp, 'fod.sqlite'),
                  '--out-dir', out, '--chunk', '37'] + list(extra))
    return rc, out


def check_outputs(out, expect, style='v4'):
    b = pd.read_csv(os.path.join(out, 'blocks_west.csv.gz'),
                    dtype={'block_id': str})
    assert len(b) == 2 * N * N                       # CA + NV, not TX
    assert set(b['state']) == {'CA', 'NV'}
    assert b['block_id'].is_unique
    assert np.allclose(b['area_km2'], 4.0, atol=1e-6)
    r = b[b['block_id'] == '06%013d' % 304].iloc[0]
    x0, y0 = site_origin('CA')
    lon, lat = Transformer.from_crs(5070, 4326, always_xy=True).transform(
        x0 + 3.5 * SIDE, y0 + 4.5 * SIDE)
    assert abs(r['lat'] - lat) < 1e-5 and abs(r['lon'] - lon) < 1e-5
    if style == 'v4':
        assert r['wui_flag_2020'] == wui_code(3, 4, 2020)
        assert r['is_wui_2010'] == int(wui_code(3, 4, 2010) in (1, 2))
        assert r['huden_2020'] == 3 + 4 + 3
        assert r['veg_2019'] == 17.0
        assert r['wui_class_1990'] == CLASS[wui_code(3, 4, 1990)]
    else:
        assert r['wui_flag_2020'] == wui_code(3, 4, 2020)
        assert 'veg_2019' not in b
    f = pd.read_csv(os.path.join(out, 'fires_in_wui_west.csv'),
                    dtype={'block_id': str})
    assert sorted(f['fod_id']) == sorted(expect)
    for _, row in f.iterrows():
        bid, year, i, j = expect[row['fod_id']]
        if bid is None:
            assert pd.isna(row['block_id'])
        else:
            assert row['block_id'] == bid
            dec = 2000 if year < 2010 else 2010 if year < 2020 else 2020
            if 'is_wui_%d' % dec not in f:
                dec = 2010
            assert row['is_wui_at_fire'] == int(wui_code(i, j, dec) in (1, 2))
        assert len(row['discovery_date']) == 10 and \
            row['discovery_date'].startswith(str(year))
    g = pd.read_csv(os.path.join(out, 'grid_points_west.csv.gz'),
                    dtype={'block_id': str})
    exp = expected_grid()
    assert dict(zip(g['grid_id'], g['block_id'])) == exp
    assert ((g['is_wui_2010'] == 1) | (g['is_wui_2020'] == 1)).all()
    with zipfile.ZipFile(os.path.join(out, 'blocks_outputs.zip')) as z:
        names = set(z.namelist())
    assert {'blocks_west.csv.gz', 'fires_in_wui_west.csv',
            'grid_points_west.csv.gz', 'blocks_fields_matched.json',
            'blocks_export_log.txt'} <= names


def test_gpkg_v4(tmp_path):
    tmp = str(tmp_path)
    expect = make_fod(os.path.join(tmp, 'fod.sqlite'))
    p = os.path.join(tmp, 'wui_blocks.gpkg')
    make_blocks('v4').to_crs(4326).to_file(p, layer='blocks', driver='GPKG')
    rc, out = run(tmp, p)
    assert rc == 0
    check_outputs(out, expect)
    js = json.load(open(os.path.join(out, 'blocks_fields_matched.json')))
    m = list(js['datasets'].values())[0]
    assert m['block_id'] == 'BLK20' and m['wuiflag']['2020'] == 'WUIFLAG2020'
    assert m['veg']['2019'] == 'VEG2019'


def test_alt_names_folder_of_gdb(tmp_path):
    tmp = str(tmp_path)
    expect = make_fod(os.path.join(tmp, 'fod.sqlite'))
    gdf = make_blocks('alt')
    folder = os.path.join(tmp, 'perstate')
    os.makedirs(folder)
    drv = 'OpenFileGDB' if 'w' in pyogrio.list_drivers().get(
        'OpenFileGDB', '') else 'GPKG'
    ext = '.gdb' if drv == 'OpenFileGDB' else '.gpkg'
    for fips in ('06', '32', '48'):
        part = gdf[gdf['GEOID'].str.startswith(fips)]
        part.to_file(os.path.join(folder, 'WUI_%s%s' % (fips, ext)),
                     layer='blk', driver=drv)
    rc, out = run(tmp, folder)
    assert rc == 0
    check_outputs(out, expect, style='alt')


def test_inspect_and_missing_fields(tmp_path, capsys):
    tmp = str(tmp_path)
    make_fod(os.path.join(tmp, 'fod.sqlite'))
    p = os.path.join(tmp, 'bad.gpkg')
    g = make_blocks('v4').drop(columns=['HUDEN1990', 'HUDEN2000',
                                        'HUDEN2010', 'HUDEN2020'])
    g.to_file(p, layer='blocks', driver='GPKG')
    assert eb.main(['--wui', p, '--inspect', '--out-dir', tmp]) == 3
    txt = capsys.readouterr().out
    assert 'housing density' in txt and 'WUIFLAG2020' in txt
    # --map fixes it
    rc = eb.main(['--wui', p, '--inspect', '--out-dir', tmp,
                  '--map', 'huden_2020=VEG2019'])
    assert rc == 0


def test_match_patterns():
    fm = eb.match_fields(['OBJECTID', 'BLK20', 'STATEFP20', 'HUDEN90',
                          'HUDEN_2020', 'WVEG2019', 'WUI_FLAG_2010',
                          'WUICLASS2020', 'Shape_Area'])
    assert fm['block_id'] == 'BLK20' and fm['state'] == 'STATEFP20'
    assert fm['huden'] == {1990: 'HUDEN90', 2020: 'HUDEN_2020'}
    assert fm['veg'] == {2019: 'WVEG2019'}
    assert fm['wuiflag'] == {2010: 'WUI_FLAG_2010'}
    assert fm['wuiclass'] == {2020: 'WUICLASS2020'}
    s = eb.state_abbr_series(pd.Series(['6', '06', 'CA', 'nevada', 48]),
                             False)
    assert list(s) == ['CA', 'CA', 'CA', 'NV', 'TX']
    s = eb.state_abbr_series(pd.Series(['060010001001000', 60010001001000]),
                             True)
    assert list(s) == ['CA', 'CA']
    d = eb.parse_fod_dates(pd.Series(['2/2/2005', '2453403.5', None]))
    assert list(d[:2]) == ['2005-02-02', '2005-02-02'] and d[2] is None
