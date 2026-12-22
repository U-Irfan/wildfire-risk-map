"""Geographic regions inside California for spatial hold-outs.

kmeans5: k-means (k=5, random_state 0) on (lat, lon) of all 2012-2019
'where' samples; other sample sets are assigned to the nearest centre.
bands: North (lat >= 38.5), Central (35.5 <= lat < 38.5), South (< 35.5).
"""
import numpy as np
from sklearn.cluster import KMeans

from .data import load_task

_KM = None


def kmeans_model():
    global _KM
    if _KM is None:
        df = load_task("where")
        _KM = KMeans(n_clusters=5, random_state=0, n_init=10).fit(df[["lat", "lon"]].values)
        # relabel clusters north -> south for readable names
        order = np.argsort(-_KM.cluster_centers_[:, 0])
        _KM.relabel = {int(old): new for new, old in enumerate(order)}
    return _KM


def kmeans_region(lat, lon):
    km = kmeans_model()
    raw = km.predict(np.c_[lat, lon])
    return np.array([km.relabel[int(r)] for r in raw])


def kmeans_names():
    km = kmeans_model()
    names = {}
    for old, new in km.relabel.items():
        la, lo = km.cluster_centers_[old]
        names[new] = f"R{new + 1} ({la:.1f}N, {abs(lo):.1f}W)"
    return names


def band_region(lat):
    lat = np.asarray(lat)
    return np.where(lat >= 38.5, 0, np.where(lat >= 35.5, 1, 2))


BAND_NAMES = {0: "North (>=38.5N)", 1: "Central (35.5-38.5N)", 2: "South (<35.5N)"}


def assign(df, scheme):
    if scheme == "kmeans5":
        return kmeans_region(df.lat.values, df.lon.values)
    if scheme == "bands":
        return band_region(df.lat.values)
    raise ValueError(scheme)


def names(scheme):
    return kmeans_names() if scheme == "kmeans5" else BAND_NAMES
