"""Offline tests for pull_extra.py against tests/fake_ee.py.
Run:  python -m pytest -q test_pull_extra.py
Set REAL_EE_PYTHON=<python with earthengine-api> to also check every API
call against the real library's signatures."""
import csv
import datetime as dt
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, 'tests')
sys.path.insert(0, TESTS)
import fake_ee  # noqa: E402
sys.modules['ee'] = fake_ee
sys.path.insert(0, HERE)
import pull_extra as px  # noqa: E402

DATA = os.environ.get('SAMPLES_DIR', os.path.join(os.path.expanduser('~'), 'wildfire_work', 'data'))
RUNNER = os.path.join(TESTS, 'run_fake.py')
CALL_LOG = os.path.join(TESTS, '_calls.json')
N = 200
if os.path.exists(CALL_LOG):
    os.remove(CALL_LOG)
FAST = ['--backoff-base', '0.01', '--pass-wait', '0', '--workers', '4']


def pick_rows(path, n, seed):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    random.Random(seed).shuffle(rows)
    return rows[:n]


def write_rows(path, rows):
    cols = ['sample_id', 'lat', 'lon', 'date', 'fire_acres', 'label',
            'split', 'pair_id']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def synth(n, seed, d0, d1, lat=(32.5, 42.0), lon=(-123.9, -114.5),
          prefix='s'):
    r = random.Random(seed)
    span = (d1 - d0).days
    rows = []
    for i in range(n):
        rows.append({'sample_id': '%s%d' % (prefix, i),
                     'lat': '%.5f' % r.uniform(*lat),
                     'lon': '%.5f' % r.uniform(*lon),
                     'date': (d0 + dt.timedelta(days=r.randrange(span)))
                     .isoformat(), 'fire_acres': '0', 'label': '0',
                     'split': 'train', 'pair_id': '1'})
    return rows


@pytest.fixture(scope='module')
def work(tmp_path_factory):
    d = str(tmp_path_factory.mktemp('pc'))
    if os.path.exists(os.path.join(DATA, 'samples_all.csv')):
        a = pick_rows(os.path.join(DATA, 'samples_all.csv'), N, 1)
        x = pick_rows(os.path.join(DATA, 'samples_xover.csv'), N, 2)
    else:
        a = synth(N, 1, dt.date(2012, 1, 1), dt.date(2021, 1, 1), prefix='a')
        x = synth(N, 2, dt.date(2011, 12, 25), dt.date(2021, 1, 8),
                  prefix='x')
    a[0] = dict(a[0], lon='-124.4', lat='40.3')          # a "sea" sample
    a[1] = dict(a[1], date='2016-02-29')                  # leap day
    a[2] = dict(a[2], date='2015-01-03')                  # year wrap
    write_rows(os.path.join(d, 'samples_all.csv'), a)
    write_rows(os.path.join(d, 'samples_xover.csv'), x)
    write_rows(os.path.join(d, 'samples_mapmonth.csv'),
               synth(N, 3, dt.date(2019, 10, 1), dt.date(2019, 11, 1),
                     prefix='m'))
    write_rows(os.path.join(d, 'new_samples_west.csv'),
               synth(N, 4, dt.date(2001, 1, 1), dt.date(2021, 1, 1),
                     lat=(31.5, 48.9), lon=(-123.9, -103.0), prefix='w'))
    return d


def run_cli(args, env_extra=None, cwd=None):
    env = dict(os.environ)
    for k in list(env):
        if k.startswith('FAKE_EE_'):
            del env[k]
    env['FAKE_EE_CALL_LOG'] = CALL_LOG
    env.update(env_extra or {})
    p = subprocess.run([sys.executable, RUNNER] + args, env=env, cwd=cwd,
                       capture_output=True, text=True, timeout=900)
    return p.returncode, p.stdout + p.stderr


def run_inproc(args):
    return px.main(args)


def read_csv(path):
    with open(path, newline='') as f:
        r = csv.reader(f)
        h = next(r)
        return h, {row[0]: row for row in r}


def samples(d, name):
    return {s.sid: s for s in px.read_samples(os.path.join(d, name))}


def close(a, b, nd):
    if b is None:
        return a == ''
    return a != '' and abs(float(a) - b) <= 0.6 * 10 ** (-nd) + 1e-12


@pytest.fixture(autouse=True)
def reset_fake():
    fake_ee.CONFIG.update(fail_every=0, crash_after=0, fail_sid=None,
                          always_fail=False)
    yield


# ---------------------------------------------------------------- units --
def test_units(tmp_path):
    assert px.doy_window(100) == (85, 115)
    assert px.doy_window(5) == (355, 20)          # wraps: >=355 or <=20
    assert px.doy_window(360) == (345, 10)
    assert px.doy_window(366) == (351, 16)
    assert px.gpw_year(2002) == 2000 and px.gpw_year(2003) == 2005
    assert px.gpw_year(2018) == 2020 and px.gpw_year(2012) == 2010
    assert px.tag_of('x/samples_all.csv') == 'all'
    assert px.tag_of('new_samples_west.csv') == 'new_west'
    assert px.fmt(None, 3, False) == '' and px.fmt(float('nan'), 3, False) == ''
    assert px.fmt(285.8861541748047, 3, False) == '285.886'
    assert px.fmt(3526, 0, False) == '3526'
    assert px.fmt(0.0, 7, False) == '0.0'
    assert px._date_index('20120101_temperature_2m_max_20111102', px.BANDS,
                          dt.date(2011, 11, 2)) == ('temperature_2m_max', 0)
    assert px._date_index('x_dewpoint_temperature_2m_20111103', px.BANDS,
                          dt.date(2011, 11, 2)) == ('dewpoint_temperature_2m',
                                                    1)
    assert px.parse_profile('EECU-s  PeakMem  Count  Description\n'
                            '  0.75   1k  1  a\n  0.25  2k  3  b\n') == 1.0
    assert px.parse_profile('nothing here') is None
    # resume helper: half-written line and malformed rows are dropped
    p = str(tmp_path / 'o.csv')
    with open(p, 'w', newline='') as f:
        f.write('sample_id,a,b\n1,2,3\n2,3\n3,4,5\n4,5')
    done = px.prepare_output(p, ['sample_id', 'a', 'b'])
    assert done == {'1', '3'}
    assert open(p).read() == 'sample_id,a,b\n1,2,3\n3,4,5\n'
    with pytest.raises(px.Abort):
        px.prepare_output(p, ['sample_id', 'x'])


def test_parser():
    ap = px.build_parser()
    a = ap.parse_args(['history60', '--samples', 's.csv', '--out', 'o.csv',
                       '--limit', '5', '--workers', '3', '--chunk', '7'])
    assert (a.cmd, a.samples, a.out, a.limit, a.workers, a.chunk) == \
        ('history60', 's.csv', 'o.csv', 5, 3, 7)
    for c in ('check', 'stage2', 'stage3', 'stage4', 'all', 'estimate',
              'zip'):
        assert ap.parse_args([c]).cmd == c
    a = ap.parse_args(['all', '--project', 'p', '--patches', '--yes'])
    assert a.project == 'p' and a.patches and a.yes
    assert ap.parse_args(['patch', '--samples', 'x']).limit is None


# ------------------------------------------------------- values (in-proc) --
def test_history_values(work):
    out = os.path.join(work, 'h_all.csv')
    rc = run_inproc(['history60', '--samples', 'samples_all.csv', '--out',
                     out, '--dir', work] + FAST)
    assert rc == 0
    h, rows = read_csv(out)
    assert h == ['sample_id'] + ['%s_d%d' % (b, i) for b in px.BANDS
                                 for i in range(60)]
    ss = samples(work, 'samples_all.csv')
    assert set(rows) == set(ss) and len(rows) == N
    sea = [s for s in ss.values() if s.lon < -124][0]
    assert all(v == '' for v in rows[sea.sid][1:])
    checked = 0
    for s in list(ss.values())[:40]:
        if s.lon < -124:
            continue
        r = rows[s.sid]
        for bi, b in enumerate(px.BANDS):
            for d in (0, 1, 30, 59):
                day = s.date - dt.timedelta(days=60 - d)
                exp = fake_ee.era5_value(b, s.lon, s.lat, day)
                assert close(r[1 + bi * 60 + d], exp, px.DECIMALS[b]), \
                    (s, b, d, r[1 + bi * 60 + d], exp)
                checked += 1
    assert checked > 500
    # soil moisture gaps (fake masks ordinal % 97 == 0) stay empty, not 0
    gaps = 0
    for s in ss.values():
        for d in range(60):
            day = s.date - dt.timedelta(days=60 - d)
            if day.toordinal() % 97 == 0 and s.lon >= -124:
                assert rows[s.sid][1 + 6 * 60 + d] == ''
                gaps += 1
    assert gaps > 0


def clim_truth(b, s):
    doy = s.date.timetuple().tm_yday
    lo, hi = px.doy_window(doy)
    vals = []
    d = dt.date(1991, 1, 1)
    while d < dt.date(2021, 1, 1):
        k = d.timetuple().tm_yday
        if (lo <= k <= hi) if lo <= hi else (k >= lo or k <= hi):
            v = fake_ee.era5_value(b, s.lon, s.lat, d)
            if v is not None:
                vals.append(v)
        d += dt.timedelta(days=1)
    m = sum(vals) / len(vals)
    return m, math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)), \
        len(vals)


def test_clim_values(work):
    out = os.path.join(work, 'c_all.csv')
    rc = run_inproc(['clim', '--samples', 'samples_all.csv', '--out', out,
                     '--dir', work] + FAST)
    assert rc == 0
    h, rows = read_csv(out)
    assert h[1:5] == ['temperature_2m_max_clim_mean',
                      'temperature_2m_max_clim_sd',
                      'temperature_2m_min_clim_mean',
                      'temperature_2m_min_clim_sd'] and len(h) == 15
    ss = samples(work, 'samples_all.csv')
    assert len(rows) == N
    picks = [s for s in ss.values() if s.lon >= -124][:4]
    picks += [ss[k] for k in ss if ss[k].date in (dt.date(2016, 2, 29),
                                                 dt.date(2015, 1, 3))]
    for s in picks:
        for bi, b in enumerate(px.BANDS[:3] + px.BANDS[6:]):
            j = px.BANDS.index(b)
            m, sd, n = clim_truth(b, s)
            assert 880 <= n <= 1000 or b.startswith('volumetric')
            assert close(rows[s.sid][1 + 2 * j], m, px.DECIMALS[b] + 1)
            assert close(rows[s.sid][2 + 2 * j], sd, px.DECIMALS[b] + 1)


def test_static_values(work):
    shutil.copy(os.path.join(work, 'new_samples_west.csv'),
                os.path.join(work, 'st.csv'))
    out = os.path.join(work, 'static_st.csv')
    rc = run_inproc(['static', '--samples', 'st.csv', '--dir', work] + FAST)
    assert rc == 0
    h, rows = read_csv(out)
    assert h == ['sample_id'] + px.STATIC_COLS
    for s in list(samples(work, 'st.csv').values())[:30]:
        comps = fake_ee.mod13_dates(s.date - dt.timedelta(days=64),
                                    s.date - dt.timedelta(days=15))
        exp = [fake_ee.modis_vi_value('NDVI', s.lon, s.lat, comps[-1]),
               fake_ee.modis_vi_value('EVI', s.lon, s.lat, comps[-1]),
               fake_ee.elevation_value(s.lon, s.lat),
               fake_ee.slope_value(s.lon, s.lat),
               fake_ee.aspect_value(s.lon, s.lat),
               fake_ee.gpw_value(s.lon, s.lat, px.gpw_year(s.date.year))]
        for c, e, v in zip(px.STATIC_COLS, exp, rows[s.sid][1:]):
            assert close(v, e, max(px.DECIMALS[c], 0)), (c, e, v)


# ----------------------------------------------- failures and resuming --
def test_retry_429(work, capsys):
    fake_ee.CONFIG['fail_every'] = 3
    out = os.path.join(work, 'h_x_retry.csv')
    rc = run_inproc(['history60', '--samples', 'samples_xover.csv', '--out',
                     out, '--dir', work] + FAST)
    assert rc == 0
    txt = capsys.readouterr().out
    assert 'retry 1/5' in txt and '429' in txt
    h, rows = read_csv(out)
    assert len(rows) == N
    assert not os.path.exists(os.path.join(work, 'h_x_retry_failed.csv'))


def test_bad_sample_split_then_fixed(work, capsys):
    ss = sorted(px.read_samples(os.path.join(work, 'samples_mapmonth.csv')),
                key=lambda s: (s.date, s.sid))
    target = ss[5].sid
    fake_ee.CONFIG['fail_sid'] = target
    out = os.path.join(work, 'h_m.csv')
    rc = run_inproc(['history60', '--samples', 'samples_mapmonth.csv',
                     '--out', out, '--dir', work, '--tries', '2'] + FAST)
    assert rc == 1
    txt = capsys.readouterr().out
    assert 'splitting' in txt
    h, rows = read_csv(out)
    assert len(rows) == N - 1 and target not in rows
    fp = os.path.join(work, 'h_m_failed.csv')
    with open(fp) as f:
        fr = list(csv.DictReader(f))
    assert [r['sample_id'] for r in fr] == [target]
    assert 'timed out' in fr[0]['error']
    fake_ee.CONFIG['fail_sid'] = None
    rc = run_inproc(['history60', '--samples', 'samples_mapmonth.csv',
                     '--out', out, '--dir', work] + FAST)
    assert rc == 0
    h, rows = read_csv(out)
    assert len(rows) == N and not os.path.exists(fp)


def test_circuit_breaker(work, capsys):
    fake_ee.CONFIG['always_fail'] = True
    out = os.path.join(work, 'h_dead.csv')
    rc = run_inproc(['history60', '--samples', 'samples_xover.csv', '--out',
                     out, '--dir', work, '--tries', '2',
                     '--max-consecutive-failures', '5'] + FAST)
    assert rc == 2
    assert 'in a row failed' in capsys.readouterr().out


def test_crash_and_resume(work):
    d = os.path.join(work, 'crash')
    os.makedirs(d)
    shutil.copy(os.path.join(work, 'samples_xover.csv'), d)
    out = os.path.join(d, 'features60_xover.csv')
    rc, txt = run_cli(['history60', '--samples', 'samples_xover.csv',
                       '--dir', d, '--chunk', '1', '--workers', '1'],
                      {'FAKE_EE_CRASH_AFTER': '6'})
    assert rc == 17, txt
    h, rows = read_csv(out)
    assert 0 < len(rows) < N
    with open(out, 'a') as f:                  # simulate a torn write
        f.write('999999,1.0,2.')
    rc, txt = run_cli(['history60', '--samples', 'samples_xover.csv',
                       '--dir', d, '--limit', '30'] + FAST)
    assert rc == 1 and 'half-written' in txt and 'already done' in txt
    rc, txt = run_cli(['history60', '--samples', 'samples_xover.csv',
                       '--dir', d] + FAST, {'FAKE_EE_FAIL_EVERY': '4'})
    assert rc == 0, txt
    h2, rows2 = read_csv(out)
    assert len(rows2) == N and '999999' not in rows2
    with open(out) as f:
        ids = [r[0] for r in csv.reader(f)][1:]
    assert len(ids) == len(set(ids))
    # identical to a clean single run
    clean = os.path.join(d, 'clean.csv')
    assert run_inproc(['history60', '--samples', 'samples_xover.csv', '--out',
                       clean, '--dir', d] + FAST) == 0
    assert read_csv(clean)[1] == rows2


# ------------------------------------------------------------- patches --
def test_patch_guard_values_and_shard_resume(work):
    d = os.path.join(work, 'patch')
    os.makedirs(d)
    shutil.copy(os.path.join(work, 'new_samples_west.csv'), d)
    base = ['patch', '--samples', 'new_samples_west.csv', '--dir', d,
            '--shard', '60'] + FAST
    rc, txt = run_cli(base)
    assert rc == 3 and 'add --yes' in txt and 'estimate' in txt
    rc, txt = run_cli(base + ['--yes', '--max-eecu-hours', '0.0001'])
    assert rc == 3 and 'REFUSED' in txt
    rc, txt = run_cli(base + ['--yes', '--limit', '100'])
    assert rc == 1, txt                          # 2 of 4 shards done
    shards = sorted(glob.glob(os.path.join(d, 'patches_new_west', '*.npz')))
    assert len(shards) == 2
    rc, txt = run_cli(base + ['--yes'], {'FAKE_EE_FAIL_EVERY': '5'})
    assert rc == 0, txt
    shards = sorted(glob.glob(os.path.join(d, 'patches_new_west', '*.npz')))
    assert len(shards) == 4
    ss = samples(d, 'new_samples_west.csv')
    n = 0
    for sp in shards:
        z = np.load(sp)
        assert z['static'].shape[1:] == (15, 15, 5)
        assert z['lst_raw'].shape[1:] == (10, 15, 15)
        assert z['static'].dtype == np.float16 and z['lst_raw'].dtype == \
            np.uint16
        assert list(z['static_channels']) == px.PATCH_STATIC
        assert z['ok'].all()
        for i, sid in enumerate(z['sample_id']):
            s = ss[str(sid)]
            n += 1
            c = z['static'][i, 7, 7]
            comps = fake_ee.mod13_dates(s.date - dt.timedelta(days=64),
                                        s.date - dt.timedelta(days=15))
            e = fake_ee.modis_vi_value('NDVI', s.lon, s.lat, comps[-1])
            assert abs(float(c[0]) - e) <= abs(e) * 1e-3 + 1
            e = fake_ee.elevation_value(s.lon, s.lat)
            assert abs(float(c[2]) - e) <= abs(e) * 1e-3 + 1
            for k in range(10):
                day = s.date - dt.timedelta(days=10 - k)
                e = fake_ee.lst_value(s.lon, s.lat, day)
                assert z['lst_raw'][i, k, 7, 7] == (0 if e is None
                                                    else int(e))
    assert n == N
    # delete one shard -> only it is redone
    os.remove(shards[1])
    rc, txt = run_cli(base + ['--yes'])
    assert rc == 0 and '1 shards (60 samples) to do' in txt


# ---------------------------------------------- whole run, check, zips --
def test_check_and_all_stages(work):
    d = os.path.join(work, 'full')
    os.makedirs(d)
    for f in ('samples_all.csv', 'samples_xover.csv', 'samples_mapmonth.csv',
              'new_samples_west.csv'):
        shutil.copy(os.path.join(work, f), d)
    rc, txt = run_cli(['check', '--dir', d, '--patches'],
                      {'FAKE_EE_NO_AUTH': '1'})
    assert rc == 2 and 'earthengine authenticate' in txt
    rc, txt = run_cli(['check', '--dir', d, '--patches'])
    assert rc == 0, txt
    assert 'CHECK PASSED' in txt and 'temperature_2m_max' in txt
    cal = json.load(open(os.path.join(d, 'eecu_calibration.json')))
    assert cal['history60']['eecu_per_request'] == 1.0
    assert set(cal) == {'history60', 'clim', 'static', 'patch'}
    assert 'TOTAL' in txt and 'EECU-hours' in txt
    rc, txt = run_cli(['all', '--dir', d, '--patches', '--yes',
                       '--shard', '80'] + FAST, {'FAKE_EE_FAIL_EVERY': '7'})
    assert rc == 0, txt
    for t in ('all', 'xover', 'mapmonth'):
        for pre, ncol in (('features60', 421), ('clim', 15)):
            h, rows = read_csv(os.path.join(d, '%s_%s.csv' % (pre, t)))
            assert len(h) == ncol and len(rows) == N
        with zipfile.ZipFile(os.path.join(d, 'extra_stage2_%s.zip' % t)) as z:
            assert {'features60_%s.csv' % t, 'clim_%s.csv' % t,
                    'run_extra_log.txt'} <= set(z.namelist())
    for pre in ('features60', 'clim', 'static'):
        h, rows = read_csv(os.path.join(d, '%s_new_west.csv' % pre))
        assert len(rows) == N
    with zipfile.ZipFile(os.path.join(d, 'extra_stage3_new_west.zip')) as z:
        assert {'features60_new_west.csv', 'static_new_west.csv',
                'clim_new_west.csv'} <= set(z.namelist())
    with zipfile.ZipFile(os.path.join(
            d, 'extra_stage4_new_west_part01.zip')) as z:
        assert len([n for n in z.namelist() if n.endswith('.npz')]) == 3
    # running again does nothing new
    rc, txt = run_cli(['all', '--dir', d, '--patches', '--yes',
                       '--shard', '80'] + FAST)
    assert rc == 0 and '0 to do' in txt and '0 shards' in txt
    # zip splitting for uploads with a size limit
    for z in glob.glob(os.path.join(d, 'extra_stage*.zip')):
        os.remove(z)
    rc, txt = run_cli(['zip', '--dir', d, '--zip-split-mb', '0.2'])
    assert rc == 0
    parts = sorted(glob.glob(os.path.join(
        d, 'extra_stage2_all_features60_part*.zip')))
    assert len(parts) >= 2
    ids = []
    for zp in parts:
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if n.startswith('features60_all.part'):
                    lines = z.read(n).decode().splitlines()
                    assert lines[0].startswith('sample_id,temperature_2m_max')
                    ids += [ln.split(',')[0] for ln in lines[1:]]
    assert len(ids) == N and len(set(ids)) == N
    assert os.path.exists(os.path.join(d, 'extra_stage2_all_clim.zip'))


def test_bat_and_readme():
    bat = open(os.path.join(HERE, 'run_extra.bat')).read()
    for s in ('PYTHONUNBUFFERED=1', 'pull_extra.py check', 'stage2',
              'stage3', 'stage4', '--patches'):
        assert s in bat
    rd = open(os.path.join(HERE, 'README_RUN.txt')).read()
    assert 'run_extra.bat' in rd and 'run_blocks.bat' in rd


def test_real_api_signatures():
    """Runs last: compares every recorded fake call with real ee."""
    py = os.environ.get('REAL_EE_PYTHON')
    if not py:
        pytest.skip('set REAL_EE_PYTHON to check against earthengine-api')
    os.environ['FAKE_EE_CALL_LOG'] = CALL_LOG
    fake_ee._dump_calls()
    p = subprocess.run([py, os.path.join(TESTS, 'check_real_api.py'),
                        CALL_LOG], capture_output=True, text=True)
    print(p.stdout)
    assert p.returncode == 0, p.stdout + p.stderr
