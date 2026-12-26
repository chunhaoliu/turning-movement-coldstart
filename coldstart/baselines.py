"""Profile baselines without a count: regional lookup, attribute kNN and boosted trees."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from .metrics import mean_known

QUARTERS = 96
NEIGHBOURS = 5
HGB_VALIDATION = 0.1
HGB_PARAMS = dict(loss="poisson", max_iter=500, learning_rate=0.05, max_leaf_nodes=31, early_stopping=True)


def movement_roles(panel, sites):
    return (2 * panel.movement_features[sites, :, 0] + panel.movement_features[sites, :, -1]).astype(int)


def lookup_profiles(pooled, roles):
    return pooled[:, :, roles].transpose(2, 0, 1, 3)


def role_profiles(panel, sites):
    roles = movement_roles(panel, sites)
    profile = panel.train_profile[sites]
    by_role = np.stack([mean_known(np.where((roles == key)[:, None, None, :], profile, np.nan), 3)
                        for key in range(6)], axis=-1)
    by_turn = np.stack([mean_known(np.where((roles // 2 == key)[:, None, None, :], profile, np.nan), 3)
                        for key in range(3)], axis=-1)
    pooled = mean_known(by_role, 0)
    backup = mean_known(by_turn, 0).repeat(2, axis=-1)
    return by_role, np.where(np.isnan(pooled), backup, pooled)


def attribute_neighbours(source, target):
    available = (~np.isnan(source)).any(axis=0)
    source, target = source[:, available], target[:, available]
    median = np.nanmedian(source, axis=0)
    source = np.where(np.isnan(source), median, source)
    target = np.where(np.isnan(target), median, target)
    scale = source.std(axis=0)
    delta = (target[:, None] - source[None]) / np.where(scale == 0, 1, scale)
    return np.argsort(np.sum(delta ** 2, axis=2), axis=1, kind="stable")[:, :NEIGHBOURS]


def hgb_rows(panel, indices, site, day, slot, movement):
    phase = 2 * np.pi * slot / QUARTERS
    return np.column_stack((day, np.sin(phase), np.cos(phase),
                            panel.movement_features[indices[site], movement],
                            panel.site_features[indices[site]])).astype(np.float32)


def hgb(source, train, target, test, seed):
    fit, val = train_test_split(train, test_size=HGB_VALIDATION, random_state=seed)
    matrices = []
    for indices in (fit, val):
        profile = source.train_profile[indices]
        rows = np.nonzero(~np.isnan(profile))
        matrices.append((hgb_rows(source, indices, *rows), profile[rows]))  # Poisson loss: no log-target bias
    (x, y), (x_val, y_val) = matrices
    # A wholly missing feature cannot split a tree and may fail during binning.
    keep = (~np.isnan(x)).any(axis=0)
    categorical = np.isin(np.flatnonzero(keep), [0, 3])
    model = HistGradientBoostingRegressor(**HGB_PARAMS, random_state=seed, categorical_features=categorical)
    model.fit(x[:, keep], y, X_val=x_val[:, keep], y_val=y_val)
    prediction = np.full((len(test), 3, QUARTERS, target.support.shape[1]), np.nan)
    rows = np.nonzero(np.broadcast_to(target.support[test, None, None, :], prediction.shape))
    if len(rows[0]):
        x_test = hgb_rows(target, test, *rows)
        prediction[rows] = model.predict(x_test[:, keep])
    return prediction, model.n_iter_


def predict(source, train, target, test, seed):
    """Regional, attribute-kNN and boosted-tree profiles, (site, day type, quarter, movement) each."""
    by_role, pooled = role_profiles(source, train)
    roles = movement_roles(target, test)
    neighbours = attribute_neighbours(source.site_features[train], target.site_features[test])
    knn = mean_known(by_role[neighbours], 1)
    knn = np.where(np.isnan(knn), pooled, knn)
    knn = np.stack([profile[:, :, role] for profile, role in zip(knn, roles, strict=True)])
    return {"regional": lookup_profiles(pooled, roles), "attribute kNN": knn,
            "boosted trees": hgb(source, train, target, test, seed)[0]}
