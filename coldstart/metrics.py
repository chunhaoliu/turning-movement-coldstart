"""Error of an estimated movement profile at one counted intersection."""

import numpy as np

METRICS = ("mae", "wmape", "level_err", "split_err", "geh5_share")


def divide(numerator, denominator):
    return np.divide(numerator, denominator,
                     out=np.full(np.shape(numerator), np.nan), where=denominator != 0)


def mean_known(values, axis):
    return divide(np.nansum(values, axis=axis), (~np.isnan(values)).sum(axis=axis))


def movement_errors(observed, predicted):
    valid = ~np.isnan(observed)
    residual = predicted[valid] - observed[valid]
    return (np.abs(residual).mean(), np.sqrt(np.square(residual).mean()),
            float(divide(np.abs(residual).sum(), observed[valid].sum(dtype=float))))


def geh(observed, predicted):
    total = observed + predicted
    return np.sqrt(np.divide(2 * np.square(predicted - observed), total,
                             out=np.zeros_like(total, dtype=float), where=total > 0))


def split_error(actual, forecast, approaches):
    weighted_error, weight = 0.0, 0.0
    for approach in np.unique(approaches):
        here = approaches == approach
        y, p = actual[:, here], forecast[:, here]
        # Require the whole approach at a quarter to compute its turning proportions.
        volumes = y.sum(axis=1)
        valid = np.isfinite(volumes) & (volumes > 0)
        y, p, volumes = y[valid], p[valid], volumes[valid]
        pred_volumes = p.sum(axis=1, keepdims=True)
        predicted_share = np.divide(p, pred_volumes, out=np.zeros_like(p), where=pred_volumes > 0)
        error = np.abs(y / volumes[:, None] - predicted_share).mean(axis=1)
        weighted_error += error @ volumes
        weight += volumes.sum()
    return float(divide(100 * weighted_error, weight))


def level_error(actual, forecast):
    return abs(float(np.log(forecast / actual))) if actual > 0 and forecast > 0 else np.nan


def site_metrics(observed, predicted, support, prediction_support=None):
    """Score one local-quarter grid, with sliding peak hours within counted blocks."""
    if prediction_support is not None:
        predicted = np.where(prediction_support, predicted, 0)
    if not support.any():
        return dict.fromkeys(METRICS, np.nan)
    y, p = observed[:, support], predicted[:, support]
    counted = np.isfinite(y).all(axis=1)
    comparable = counted & np.isfinite(p).all(axis=1)
    if not np.array_equal(counted, comparable):
        raise ValueError("Missing prediction on a counted quarter")
    if not comparable.any():
        return dict.fromkeys(METRICS, np.nan)
    yp, pp = y[comparable], p[comparable]
    mae, _, wmape = movement_errors(yp, pp)
    level = level_error(yp.sum(), pp.sum())
    split = split_error(yp, pp, np.flatnonzero(support) // 3)
    windows = np.lib.stride_tricks.sliding_window_view(y, 4, axis=0).sum(axis=-1)
    volume = windows.sum(axis=1)
    share = np.nan
    if np.isfinite(volume).any():
        peak = int(np.nanargmax(volume))
        if comparable[peak:peak + 4].all():
            share = (geh(windows[peak], p[peak:peak + 4].sum(axis=0)) < 5).mean()
    return dict(zip(METRICS, (mae, wmape, float(level), split, share), strict=True))
