"""Check that every Earth Engine call the fake recorded exists in the REAL
earthengine-api with compatible arguments (no network needed).
Usage:  python check_real_api.py calls.json   (with earthengine-api installed)
"""
import inspect
import json
import sys

import ee

SKIP = {'Algorithms.If'}          # created by ee.Initialize() from the server


def target(name):
    if '.' not in name:
        return getattr(ee, name), False
    cls, meth = name.split('.', 1)
    c = getattr(ee, cls)
    if meth == '__init__':
        return c.__init__, True
    f = inspect.getattr_static(c, meth)
    if isinstance(f, staticmethod):
        return f.__func__, False
    return getattr(c, meth), True


def main(path):
    calls = json.load(open(path))
    bad = []
    for name, npos, kws in calls:
        if name in SKIP:
            continue
        try:
            fn, is_method = target(name)
        except AttributeError:
            bad.append('%s: does not exist in earthengine-api %s'
                       % (name, ee.__version__))
            continue
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            continue
        args = [None] * (npos + (1 if is_method else 0))
        try:
            sig.bind(*args, **{k: None for k in kws})
        except TypeError as e:
            bad.append('%s(%d positional, %s): %s' % (name, npos, kws, e))
    print('earthengine-api %s: checked %d call shapes' % (ee.__version__,
                                                          len(calls)))
    for b in bad:
        print('  BAD ' + b)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
