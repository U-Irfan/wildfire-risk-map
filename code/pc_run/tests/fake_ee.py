"""A small fake of the earthengine-api subset used by pull_extra.py.

Everything is computed eagerly in Python from deterministic "truth"
functions (era5_value, modis_vi_value, ...), so tests can work out the
expected numbers independently.  Failure injection (env vars or CONFIG):
  FAKE_EE_FAIL_EVERY=N   every Nth pull request raises a 429-style error
  FAKE_EE_CRASH_AFTER=N  the process dies (os._exit) at the Nth pull request
  FAKE_EE_FAIL_SID=x     any request containing sample x fails
  FAKE_EE_ALWAYS_FAIL=1  every pull request fails
  FAKE_EE_CALL_LOG=path  record every API call (class.method, arg names) as
                         JSON so tests/check_real_api.py can compare it with
                         the real earthengine-api signatures
"""
import atexit
import contextlib
import datetime as dt
import functools
import json
import math
import os
import sys
import threading

CONFIG = {
    'fail_every': int(os.environ.get('FAKE_EE_FAIL_EVERY', '0') or 0),
    'crash_after': int(os.environ.get('FAKE_EE_CRASH_AFTER', '0') or 0),
    'fail_sid': os.environ.get('FAKE_EE_FAIL_SID') or None,
    'always_fail': bool(os.environ.get('FAKE_EE_ALWAYS_FAIL')),
}
STATS = {'requests': 0, 'injected': 0}
_lock = threading.Lock()
_CALLS = set()
_INJECTED = {}
_initialized = [False]

__version__ = '0.0-fake'


class EEException(Exception):
    pass


# ------------------------------------------------------------- recording --
def _record(name, args, kwargs):
    _CALLS.add((name, len(args), tuple(sorted(kwargs))))


def _wrap(name, fn):
    @functools.wraps(fn)
    def inner(*a, **k):
        _record(name, a, k)
        return fn(*a, **k)
    return inner


def recorded(cls):
    for name, attr in list(vars(cls).items()):
        if name.startswith('_') and name != '__init__':
            continue
        full = '%s.%s' % (cls.__name__, name)
        if isinstance(attr, staticmethod):
            setattr(cls, name, staticmethod(_wrap(full, attr.__func__)))
        elif callable(attr):
            def meth(fn, full=full):
                @functools.wraps(fn)
                def inner(self, *a, **k):
                    _record(full, a, k)
                    return fn(self, *a, **k)
                return inner
            setattr(cls, name, meth(attr))
    return cls


@atexit.register
def _dump_calls():
    path = os.environ.get('FAKE_EE_CALL_LOG')
    if not path or not _CALLS:
        return
    old = []
    if os.path.exists(path):
        try:
            old = json.load(open(path))
        except ValueError:
            old = []
    allc = {tuple([c[0], c[1], tuple(c[2])]) for c in old} | _CALLS
    with open(path, 'w') as f:
        json.dump(sorted([list(c) for c in allc]), f)


def _module_fn(name):
    def deco(fn):
        return _wrap(name, fn)
    return deco


# ----------------------------------------------------------------- truth --
ERA5_BANDS = ['temperature_2m', 'temperature_2m_min', 'temperature_2m_max',
              'dewpoint_temperature_2m', 'total_precipitation_sum',
              'u_component_of_wind_10m', 'v_component_of_wind_10m',
              'volumetric_soil_water_layer_1', 'surface_pressure']
ERA5_RANGE = (dt.date(1950, 1, 2), dt.date(2026, 12, 16))


def _px(v, step):
    return math.floor(v / step) * step


def era5_value(band, lon, lat, day):
    if lon < -124.0:                          # "sea"
        return None
    if band == 'volumetric_soil_water_layer_1' and day.toordinal() % 97 == 0:
        return None
    x, y = _px(lon, 0.1), _px(lat, 0.1)
    doy = day.timetuple().tm_yday
    season = math.sin(2 * math.pi * (doy - 100) / 365.25)
    o = day.toordinal()
    base = {'temperature_2m': 288.0, 'temperature_2m_min': 280.0,
            'temperature_2m_max': 296.0, 'dewpoint_temperature_2m': 275.0,
            'total_precipitation_sum': 0.0, 'u_component_of_wind_10m': 0.5,
            'v_component_of_wind_10m': -0.3,
            'volumetric_soil_water_layer_1': 0.25,
            'surface_pressure': 95000.0}[band]
    if band == 'total_precipitation_sum':
        return max(0.0, 0.002 * math.sin(o * 0.7 + x) - 0.0005)
    if band == 'volumetric_soil_water_layer_1':
        return 0.25 + 0.05 * math.sin(o * 0.05 + y)
    if band.startswith(('u_', 'v_')):
        return base + 2.0 * math.sin(o * 0.3 + x * 3 + y)
    return base + 8.0 * season - 0.4 * (y - 35) + 0.05 * (x + 120) + \
        1.5 * math.sin(o * 0.21)


def mod13_dates(start, end):
    out = []
    for y in range(max(2000, start.year), end.year + 1):
        d = dt.date(y, 1, 1)
        while d.year == y:
            if start <= d < end and d >= dt.date(2000, 2, 18):
                out.append(d)
            d += dt.timedelta(days=16)
    return out


def modis_vi_value(band, lon, lat, comp_date):
    if lon < -124.0:
        return None
    x, y = _px(lon, 0.005), _px(lat, 0.005)
    v = 3000 + 1500 * math.sin(comp_date.toordinal() / 58.0 + y * 3) + 10 * x
    return int(round(v if band == 'NDVI' else v * 0.6))


def elevation_value(lon, lat):
    if lon < -124.0:
        return None
    x, y = _px(lon, 0.0003), _px(lat, 0.0003)
    return int(abs(math.sin(x * 7) * 1500 + math.cos(y * 5) * 900))


def slope_value(lon, lat):
    e = elevation_value(lon, lat)
    return None if e is None else (e % 450) / 10.0


def aspect_value(lon, lat):
    e = elevation_value(lon, lat)
    return None if e is None else float(e % 360)


def gpw_value(lon, lat, year):
    if lon < -124.0:
        return None
    return 100.0 + (year - 2000) * 2 + abs(_px(lat, 0.01)) * 3


def lst_value(lon, lat, day):
    if lon < -124.0 or (day.toordinal() + int(_px(lat, 0.01) * 100)) % 5 == 0:
        return None
    return float(14000 + int(_px(lat, 0.01) * 10) + day.timetuple().tm_yday)


# ------------------------------------------------------- computed values --
def _plain(v):
    if isinstance(v, (String, Number, List, Dictionary, Projection)):
        return v.getInfo()
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


@recorded
class Number:
    def __init__(self, v):
        self.v = v.v if isinstance(v, Number) else v

    def gt(self, right):
        return Number(self.v > _plain(right))

    def getInfo(self):
        return self.v


@recorded
class String:
    def __init__(self, v):
        self.v = v.v if isinstance(v, String) else str(v)

    def cat(self, string2):
        return String(self.v + _plain(string2))

    def getInfo(self):
        return self.v


@recorded
class List:
    def __init__(self, items):
        self.items = list(items.items if isinstance(items, List) else items)

    def map(self, baseAlgorithm, dropNulls=False):
        return List([baseAlgorithm(x if not isinstance(x, str) else String(x))
                     for x in self.items])

    def getInfo(self):
        return [_plain(x) for x in self.items]


@recorded
class Dictionary:
    def __init__(self, d=None):
        self.d = dict(d or {})

    def getInfo(self):
        return {k: _plain(v) for k, v in self.d.items()}


@recorded
class Date:
    def __init__(self, d):
        self.d = d

    def format(self, format=None, timeZone=None):
        f = (format or "yyyy-MM-dd'T'HH:mm:ss").replace('YYYY', '%Y') \
            .replace('yyyy', '%Y').replace('MM', '%m').replace('dd', '%d')
        return String(self.d.strftime(f.split("'T'")[0]))


@recorded
class Projection:
    def __init__(self, crs, transform=None, transformWkt=None):
        self.crs = crs
        self.transform = transform
        self.scale = None

    def atScale(self, meters):
        p = Projection(self.crs, self.transform)
        p.scale = meters
        return p

    def getInfo(self):
        return {'type': 'Projection', 'crs': self.crs,
                'transform': self.transform or [1, 0, 0, 0, 1, 0]}


@recorded
class Kernel:
    def __init__(self, radius=1):
        self.radius = radius

    @staticmethod
    def square(radius, units=None, normalize=None, magnitude=None):
        return Kernel(int(radius))


@recorded
class Filter:
    def __init__(self, pred=None):
        self.pred = pred

    @staticmethod
    def calendarRange(start, end=None, field=None):
        end = start if end is None else end
        field = field or 'day_of_year'

        def pred(d):
            v = {'day_of_year': d.timetuple().tm_yday, 'year': d.year,
                 'month': d.month}[field]
            return start <= v <= end if start <= end else \
                (v >= start or v <= end)
        return Filter(pred)


@recorded
class Reducer:
    def __init__(self, kind='first'):
        self.kind = kind

    @staticmethod
    def first():
        return Reducer('first')

    @staticmethod
    def mean():
        return Reducer('mean')

    @staticmethod
    def stdDev():
        return Reducer('stdDev')

    def combine(self, reducer2, outputPrefix=None, sharedInputs=None):
        return Reducer(self.kind + '+' + reducer2.kind)


@recorded
class Geometry:
    def __init__(self, lon=None, lat=None):
        self.lon, self.lat = lon, lat

    @staticmethod
    def Point(coords=None, proj=None, *args, **kwargs):
        return Geometry(float(coords[0]), float(coords[1]))


@recorded
class Feature:
    def __init__(self, geom, properties=None):
        self.geom = geom
        self.props = dict(properties or {})


# ---------------------------------------------------------------- images --
class _Band:
    """fn(lon, lat) -> value or None"""

    def __init__(self, fn):
        self.fn = fn


@recorded
class Image:
    def __init__(self, arg=None):
        self.bands = {}
        self.props = {}
        self.time = None
        self.scale = None
        if isinstance(arg, _If):
            arg = arg.value
        if isinstance(arg, _NullImage):
            raise EEException('Image: null input (empty collection?)')
        if isinstance(arg, Image):
            self.bands = dict(arg.bands)
            self.props = dict(arg.props)
            self.time = arg.time
            self.scale = arg.scale
        elif isinstance(arg, str):
            if arg != 'USGS/SRTMGL1_003':
                raise EEException('Image asset not found: %s' % arg)
            self.bands = {'elevation': elevation_value}
            self.props = {'system:index': 'SRTMGL1_003'}
        elif isinstance(arg, (int, float)):
            self.bands = {'constant': (lambda lo, la, v=arg: v)}
        elif isinstance(arg, list):
            for im in arg:
                self.bands.update(Image(im).bands)
        elif arg is not None:
            raise EEException('Image: bad argument %r' % (arg,))

    def _copy(self, bands=None):
        im = Image(self)
        if bands is not None:
            im.bands = bands
        return im

    @staticmethod
    def constant(value):
        im = Image()
        if isinstance(value, list):
            im.bands = {'constant_%d' % i: (lambda lo, la, v=v: v)
                        for i, v in enumerate(value)}
        else:
            im.bands = {'constant': (lambda lo, la, v=value: v)}
        return im

    @staticmethod
    def cat(*args):
        if not args:
            raise EEException('Cannot combine 0 images.')
        out = Image(args[0])
        for a in args[1:]:
            out = out.addBands(a)
        return out

    def addBands(self, srcImg, names=None, overwrite=None):
        b = dict(self.bands)
        for k, v in Image(srcImg).bands.items():
            if k in b and not overwrite:
                raise EEException('duplicate band %s' % k)
            b[k] = v
        return self._copy(b)

    def select(self, selectors=None, names=None, *args):
        sel = selectors if isinstance(selectors, list) else [selectors]
        keys = list(self.bands)
        out = {}
        for s in sel:
            s = _plain(s)
            if isinstance(s, int):
                k = keys[s]
            elif s in self.bands:
                k = s
            else:
                raise EEException("Image.select: Pattern '%s' did not match "
                                  "any bands. Bands: %s" % (s, keys))
            out[k] = self.bands[k]
        return self._copy(out)

    def rename(self, names, *args):
        names = _plain(names) if not isinstance(names, list) else \
            [_plain(n) for n in names]
        if len(names) != len(self.bands):
            raise EEException('rename: wrong number of names')
        return self._copy(dict(zip(names, self.bands.values())))

    def bandNames(self):
        return List(list(self.bands))

    def date(self):
        if self.time is None:
            raise EEException('Image has no system:time_start')
        return Date(self.time)

    def get(self, property):
        return String(self.props.get(property))

    def projection(self):
        return Projection('EPSG:4326', [0.1, 0, -180.05, 0, -0.1, 90.05])

    def setDefaultProjection(self, crs, crsTransform=None, scale=None):
        if not isinstance(crs, (Projection, str)):
            raise EEException('setDefaultProjection: bad crs')
        return self._copy()

    def reproject(self, crs, crsTransform=None, scale=None):
        im = self._copy()
        im.scale = scale or getattr(crs, 'scale', None)
        return im

    def toFloat(self):
        def f(fn):
            def g(lo, la):
                v = fn(lo, la)
                return None if v is None else float(v)
            return g
        return self._copy({k: f(v) for k, v in self.bands.items()})

    def updateMask(self, mask):
        m = Image(mask)
        mf = list(m.bands.values())[0]

        def f(fn):
            def g(lo, la):
                return fn(lo, la) if mf(lo, la) else None
            return g
        return self._copy({k: f(v) for k, v in self.bands.items()})

    def neighborhoodToArray(self, kernel, defaultValue=None):
        r = kernel.radius
        sc = self.scale or 1000
        dy = sc / 111320.0

        def f(fn):
            def g(lo, la):
                dx = dy / max(0.2, math.cos(math.radians(la)))
                rows = []
                for i in range(-r, r + 1):          # row 0 = north
                    row = []
                    for j in range(-r, r + 1):
                        v = fn(lo + j * dx, la - i * dy)
                        row.append(defaultValue if v is None else v)
                    rows.append(row)
                return rows
            return g
        return self._copy({k: f(v) for k, v in self.bands.items()})

    def reduceRegions(self, collection, reducer, scale=None, crs=None,
                      crsTransform=None, tileScale=None,
                      maxPixelsPerRegion=None):
        if reducer.kind != 'first':
            raise EEException('fake supports Reducer.first only here')
        if scale is None and crs is None:
            raise EEException('reduceRegions: give scale or crs')
        return _ResultFC(self, collection)


class _NullImage:
    pass


class _If:
    def __init__(self, value):
        self.value = value


class _Algorithms:
    @staticmethod
    def If(condition, trueCase=None, falseCase=None):
        _record('Algorithms.If', (condition, trueCase, falseCase), {})
        return _If(trueCase if _plain(condition) else falseCase)


Algorithms = _Algorithms()


@recorded
class Terrain:
    @staticmethod
    def slope(input):
        Image(input).select('elevation')
        im = Image()
        im.bands = {'slope': slope_value}
        return im

    @staticmethod
    def aspect(input):
        Image(input).select('elevation')
        im = Image()
        im.bands = {'aspect': aspect_value}
        return im


# ----------------------------------------------------------- collections --
def _era5_img(d):
    im = Image()
    im.bands = {b: (lambda lo, la, b=b, d=d: era5_value(b, lo, la, d))
                for b in ERA5_BANDS}
    im.time = d
    im.props = {'system:index': d.strftime('%Y%m%d')}
    return im


def _mod13_img(d):
    im = Image()
    im.bands = {b: (lambda lo, la, b=b, d=d: modis_vi_value(b, lo, la, d))
                for b in ('NDVI', 'EVI', 'DetailedQA')}
    im.time = d
    im.props = {'system:index': d.strftime('%Y_%m_%d')}
    return im


def _mod11_img(d):
    im = Image()
    im.bands = {'LST_Day_1km': (lambda lo, la, d=d: lst_value(lo, la, d)),
                'QC_Day': (lambda lo, la: 0)}
    im.time = d
    im.props = {'system:index': d.strftime('%Y_%m_%d')}
    return im


def _gpw_img(d):
    im = Image()
    im.bands = {'population_density':
                (lambda lo, la, y=d.year: gpw_value(lo, la, y))}
    im.time = d
    im.props = {'system:index': 'gpw_v4_population_density_rev11_%d_30_sec'
                % d.year}
    return im


DATASETS = {
    'ECMWF/ERA5_LAND/DAILY_AGGR': (ERA5_RANGE, 'daily', _era5_img),
    'MODIS/061/MOD13A1': ((dt.date(2000, 2, 18), dt.date(2026, 12, 1)),
                          'mod13', _mod13_img),
    'MODIS/061/MOD11A1': ((dt.date(2000, 2, 24), dt.date(2026, 12, 18)),
                          'daily', _mod11_img),
    'CIESIN/GPWv411/GPW_Population_Density': (
        (dt.date(2000, 1, 1), dt.date(2021, 1, 1)), 'gpw', _gpw_img),
}


def _to_date(v):
    v = _plain(v)
    if isinstance(v, dt.date):
        return v
    return dt.date.fromisoformat(str(v)[:10])


@recorded
class ImageCollection:
    def __init__(self, args):
        if isinstance(args, ImageCollection):
            self.__dict__.update(args.__dict__)
            self.filters = list(args.filters)
            self.ops = list(args.ops)
            return
        if args not in DATASETS:
            raise EEException('ImageCollection asset not found: %s' % args)
        self.id = args
        (self.start, self.end), self.cadence, self.maker = DATASETS[args]
        self.filters, self.ops = [], []
        self.order = None

    def _copy(self):
        return ImageCollection(self)

    def filterDate(self, start, end=None):
        c = self._copy()
        c.start = max(c.start, _to_date(start))
        c.end = min(c.end, _to_date(end)) if end is not None else c.end
        return c

    def filter(self, new_filter):
        c = self._copy()
        c.filters.append(new_filter.pred)
        return c

    def select(self, selectors, names=None, *args):
        c = self._copy()
        c.ops.append(lambda im: im.select(selectors))
        return c

    def map(self, algorithm, dropNulls=None):
        c = self._copy()
        c.ops.append(lambda im: Image(algorithm(im)))
        return c

    def sort(self, prop, ascending=None):
        c = self._copy()
        c.order = (prop, True if ascending is None else ascending)
        return c

    def limit(self, maximum, prop=None, ascending=None):
        c = self.sort(prop, ascending) if prop else self._copy()
        c.max = maximum
        return c

    def _dates(self):
        if self.cadence == 'daily':
            n = (self.end - self.start).days
            ds = [self.start + dt.timedelta(days=i) for i in range(max(0, n))]
        elif self.cadence == 'mod13':
            ds = mod13_dates(self.start, self.end)
        else:
            ds = [dt.date(y, 1, 1) for y in (2000, 2005, 2010, 2015, 2020)
                  if self.start <= dt.date(y, 1, 1) < self.end]
        ds = [d for d in ds if all(f(d) for f in self.filters)]
        if self.order and not self.order[1]:
            ds = ds[::-1]
        if getattr(self, 'max', None) is not None:
            ds = ds[:self.max]
        return ds

    def _images(self):
        out = []
        for d in self._dates():
            im = self.maker(d)
            for op in self.ops:
                im = op(im)
            out.append(im)
        return out

    def size(self):
        return Number(len(self._dates()))

    def first(self):
        ds = self._dates()
        if not ds:
            return _NullImage()
        im = self.maker(ds[0])
        for op in self.ops:
            im = op(im)
        return im

    def toBands(self):
        out = Image()
        for im in self._images():
            idx = im.props['system:index']
            for k, v in im.bands.items():
                out.bands['%s_%s' % (idx, k)] = v
        if len(out.bands) > 5000:
            raise EEException('toBands: too many bands')
        return out

    def reduce(self, reducer, parallelScale=None):
        if reducer.kind != 'mean+stdDev':
            raise EEException('fake supports mean+stdDev only')
        ims = self._images()
        names = list(ims[0].bands) if ims else []
        out = Image()
        for b in names:
            fns = [im.bands[b] for im in ims]

            def stats(lo, la, fns=fns):
                vals = [v for v in (f(lo, la) for f in fns) if v is not None]
                if not vals:
                    return None, None
                m = sum(vals) / len(vals)
                sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
                return m, sd
            cache = {}

            def get(lo, la, i, stats=stats, cache=cache):
                if (lo, la) not in cache:
                    cache[(lo, la)] = stats(lo, la)
                return cache[(lo, la)][i]
            out.bands[b + '_mean'] = functools.partial(get, i=0)
            out.bands[b + '_stdDev'] = functools.partial(get, i=1)
        return out


# --------------------------------------------------- feature collections --
@recorded
class FeatureCollection:
    def __init__(self, args, column=None):
        if not isinstance(args, list):
            raise EEException('fake FeatureCollection takes a list')
        self.features = args


class _ResultFC:
    def __init__(self, image, fc):
        self.image, self.fc = image, fc

    def getInfo(self):
        _record('FeatureCollection.getInfo', (), {})
        with _lock:
            STATS['requests'] += 1
            n = STATS['requests']
        if CONFIG['crash_after'] and n >= CONFIG['crash_after']:
            sys.stdout.flush()
            os._exit(17)
        sids = {str(f.props.get('sid')) for f in self.fc.features}
        if CONFIG['always_fail']:
            raise EEException('Internal error.')
        if CONFIG['fail_every'] and n % CONFIG['fail_every'] == 0:
            key = tuple(sorted(sids))
            with _lock:                       # at most 2 injected per request
                k = _INJECTED.get(key, 0)
                _INJECTED[key] = k + 1
            if k < 2:
                STATS['injected'] += 1
                raise EEException('Too many concurrent aggregations. (429)')
        if CONFIG['fail_sid'] and CONFIG['fail_sid'] in sids:
            raise EEException('Computation timed out.')
        feats = []
        for i, f in enumerate(self.fc.features):
            props = dict(f.props)
            for k, fn in self.image.bands.items():
                v = fn(f.geom.lon, f.geom.lat)
                if v is not None:
                    props[k] = v
            feats.append({'type': 'Feature', 'id': str(i),
                          'geometry': {'type': 'Point',
                                       'coordinates': [f.geom.lon,
                                                       f.geom.lat]},
                          'properties': props})
        return {'type': 'FeatureCollection', 'features': feats}


# ------------------------------------------------------------ top level --
@_module_fn('Initialize')
def Initialize(credentials='persistent', url=None, cloud_api_key=None,
               http_transport=None, project=None):
    if os.environ.get('FAKE_EE_NO_AUTH'):
        raise EEException('Please authorize access to your Earth Engine '
                          'account by running earthengine authenticate')
    _initialized[0] = True


@_module_fn('Authenticate')
def Authenticate(*a, **k):
    pass


@contextlib.contextmanager
def profilePrinting(destination=sys.stderr):
    _record('profilePrinting', (), {'destination': 1})
    try:
        yield
    finally:
        destination.write('EECU-s  PeakMem  Count  Description\n'
                          '  0.750     12k      3  Algorithm Image.load\n'
                          '  0.250      1k      1  (plumbing)\n')
