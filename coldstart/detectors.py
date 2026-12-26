"""Rung A: split live approach totals into movements.

The split comes from the factorized model, from a short count (A+T1) or from boosted trees that are
trained on other intersections with continuous counts (the learned estimator).
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from . import factor

QUARTERS = 96
DAYTIME = slice(24, 88)
LAGS = 4
TRAIN_LIMIT = 2_000_000
SEED = 0
# Columns of the approach totals (EB, NB, SB, WB) as seen from each approach.
REL_ENTRY = np.array([[0, 3, 2, 1], [1, 2, 0, 3], [2, 1, 3, 0], [3, 0, 1, 2]])


def entries(values, support):
    return np.where(support, values, 0).sum(axis=-1)


def proportions(values, support):
    values = np.where(support, np.maximum(np.nan_to_num(values, nan=0), 0), 0)
    total = values.sum(axis=-1, keepdims=True)
    n = support.sum(axis=-1, keepdims=True)
    uniform = support / np.maximum(n, 1)
    return np.divide(values, total, out=np.broadcast_to(uniform, values.shape).copy(), where=total > 0)


def live_counts(ratios, inputs):
    return (ratios * np.nan_to_num(inputs, nan=0)[..., None]).reshape(len(inputs), -1)


def noisy_entries(inputs, rng, sigma=0.10, *, bias=False):
    """Lognormal detector error, independent per interval or, with bias, fixed per detector."""
    return inputs * rng.lognormal(0, sigma, size=inputs.shape[-1] if bias else inputs.shape)


def count_ratios(prior, values, slots, support):
    # Ignore incomplete approach quarters in the short count.
    use = np.isfinite(entries(values, (values > 0).any(axis=(0, 1))))
    values = np.where(use[..., None], values, np.nan)
    updated = np.stack([factor.count_split(prior[:, :, a], values[:, :, a], slots, support[a])
                        for a in range(4)], axis=-2)
    return proportions(updated, support)


def hgb_features(totals, slot, day, major, attributes, t, s, a):
    current = totals[s, t]
    total = current.sum(axis=-1)
    share = np.divide(current[np.arange(len(t)), a], total,
                      out=np.zeros_like(total), where=total > 0)
    width = 24 if attributes is None else 24 + attributes.shape[1]
    result = np.empty((len(t), width), dtype=np.float32)
    for lag in range(LAGS + 1):
        values = totals[s[:, None], np.maximum(t - lag, 0)[:, None], REL_ENTRY[a]]
        values[t < lag] = np.nan
        result[:, 4 * lag:4 * (lag + 1)] = values
    result[:, 20] = slot[t]
    result[:, 21] = day[t]
    result[:, 22] = ~major[s, a]
    result[:, 23] = share
    if attributes is not None:
        result[:, 24:] = attributes[s]
    return result


def hgb_rows(history, totals, support, major, attributes, sites, limit=None):
    times = np.flatnonzero((history.slot >= DAYTIME.start) & (history.slot < DAYTIME.stop))
    volume = totals[sites[:, None], times]
    rows = (np.isfinite(volume).all(axis=-1, keepdims=True) & (volume > 0)).transpose(1, 0, 2)
    selected = np.flatnonzero(rows)
    if limit is not None and len(selected) > limit:
        selected = np.sort(np.random.default_rng(SEED).choice(selected, limit, replace=False))
    t, s, a = np.unravel_index(selected, rows.shape)
    t, s = times[t], sites[s]
    target = history.values.reshape(len(support), -1, 4, 3)[s, t, a]
    return (hgb_features(totals, history.slot, history.day, major, attributes, t, s, a),
            np.where(support[s, a], target, 0) / totals[s, t, a, None], support[s, a])


def fit_hgb(training, validation, support, major, attributes, train):
    """Fit one model per turn. training and validation are data.History objects with consecutive quarters."""
    training_entries, validation_entries = (
        entries(h.values.reshape(len(support), -1, 4, 3), support[:, None]) for h in (training, validation))
    x, y, keep = hgb_rows(training, training_entries, support, major, attributes, train, TRAIN_LIMIT)
    xv, yv, kv = hgb_rows(validation, validation_entries, support, major, attributes, train)
    models = []
    for m in range(y.shape[1]):
        fit, val = keep[:, m], kv[:, m]
        if fit.any() and val.any():
            model = HistGradientBoostingRegressor(early_stopping=True, scoring="loss", random_state=SEED)
            model.fit(x[fit], y[fit, m], X_val=xv[val], y_val=yv[val, m])
        else:
            model = y[fit, m].mean() if fit.any() else 0.0
        models.append(model)
    return models


def hgb_ratios(models, totals, slot, day, support, major, attributes, site):
    t, a = np.indices((len(slot), 4)).reshape(2, -1)
    x = hgb_features(totals, slot, day, major, attributes, t, np.full_like(t, site), a)
    values = np.column_stack([model.predict(x) if hasattr(model, "predict") else np.full(len(x), model)
                              for model in models])
    return proportions(values.reshape(len(slot), 4, 3), support)
