"""Spatially blocked leave-intersections-out folds."""

import numpy as np
from sklearn.cluster import KMeans


def block_folds(s, n_clusters, n_folds=5, seed=0, corridors=None):
    s = s.copy()
    lat0 = s.lat.mean()
    xy = np.c_[(s.lon - s.lon.mean()) * np.cos(np.radians(lat0)) * 111.32, (s.lat - lat0) * 110.57]
    s["cl"] = KMeans(n_clusters, n_init=10, random_state=seed).fit_predict(xy)
    if corridors is not None:
        s["cor"] = s.site_id.map(corridors)
        for _, g in s.dropna(subset=["cor"]).groupby("cor"):
            s.loc[g.index, "cl"] = g.cl.mode().iloc[0]
    rng = np.random.default_rng(seed)
    sizes = s.cl.value_counts()
    order = sorted(sizes.index, key=lambda c: (-sizes[c], rng.random()))
    load, fold_of = np.zeros(n_folds, int), {}
    for c in order:
        f = int(np.argmin(load + rng.random(n_folds) * 1e-3))
        fold_of[c] = f
        load[f] += sizes[c]
    return dict(zip(s.site_id, s.cl.map(fold_of).astype(int)))
