"""Rung T2: scale a profile by the live anomaly of neighboring counters."""

import numpy as np

from .baselines import NEIGHBOURS
from .metrics import divide


LIVE_KAPPA = 20
LIVE_WINDOW = 4
DISTANCE_FLOOR = 0.2
EARTH_RADIUS_KM = 6371.0088


def distance_km(target, source):
    """Great-circle distances between two arrays of (lat, lon)."""
    lat, lon = np.radians(target).T[:, :, None]
    ref_lat, ref_lon = np.radians(source).T[:, None, :]
    a = np.sin((lat - ref_lat) / 2) ** 2 + np.cos(lat) * np.cos(ref_lat) * np.sin((lon - ref_lon) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def anomalies(values, profile, day, slot):
    """Vectorized rolling site totals, with the same valid cells in both sums."""
    expected = profile[day, slot]
    valid = np.isfinite(values) & np.isfinite(expected)
    totals = np.stack((np.where(valid, values, 0).sum(axis=1, dtype=float),
                       np.where(valid, expected, 0).sum(axis=1), valid.sum(axis=1)))
    prefix = np.pad(totals.cumsum(axis=1), ((0, 0), (1, 0)))
    actual, expected, pairs = prefix[:, LIVE_WINDOW:] - prefix[:, :-LIVE_WINDOW]
    ratio = np.where(pairs > 0, (actual + LIVE_KAPPA) / (expected + LIVE_KAPPA), np.nan)
    return np.pad(ratio, (min(LIVE_WINDOW - 1, len(values)), 0), constant_values=np.nan)


def idw(live, distance):
    """Pick the nearest currently valid donors at each time."""
    order = np.argsort(distance, kind="stable")
    ranked = live[order].T
    dist = np.broadcast_to(distance[order], ranked.shape)
    nearest = np.argsort(~np.isfinite(ranked), axis=1, kind="stable")[:, :NEIGHBOURS]
    values = np.take_along_axis(ranked, nearest, axis=1)
    km = np.take_along_axis(dist, nearest, axis=1)
    km = np.where(np.isfinite(values), km, np.nan)
    weights = 1 / np.maximum(km, DISTANCE_FLOOR)
    weighted = divide(np.nansum(values * weights, axis=1), np.nansum(weights, axis=1))
    pad = ((0, 0), (0, NEIGHBOURS - values.shape[1]))
    return weighted, np.pad(values, pad, constant_values=np.nan), np.pad(km, pad, constant_values=np.nan)


def forecast(profile, live, distance, day, slot, issue, horizon):
    """Forecast movements horizon quarters after each issue time.

    profile: (day type, quarter, movement) of the target. live: anomalies of each neighbor over time.
    distance: kilometers to each neighbor. The neighbors of a held-out target must exclude its own fold.
    """
    factor = idw(live, distance)[0][issue]
    factor = np.where(np.isfinite(factor), factor, 1)
    future = issue + horizon
    return profile[day[future], slot[future]] * factor[:, None]
