"""Rung T1: choose the count day and use a short count."""

import numpy as np

from .data import HOLIDAYS
from .metrics import divide


COUNT_SLOTS = {"14h": np.arange(24, 80), "8h": np.r_[30:38, 40:48, 52:60, 64:72]}
LOOKBACK = 60
COUNT_COVERAGE = 0.9
COUNT_KAPPA = 50
CITY_INDEX_LIMITS = (0.85, 1.15)


def candidate_days(dates, slot, slots, *, count_only=True):
    rows = np.flatnonzero(np.isin(slot, slots))
    days, starts, counts = np.unique(dates[rows], return_index=True, return_counts=True)
    # Unix epoch was a Thursday. Count windows are outside the DST transition hour.
    dow = (days.astype(int) + 3) % 7
    valid = ~np.isin(days, np.asarray(HOLIDAYS, dtype="datetime64[D]")) & (counts == len(slots))
    if count_only:
        valid &= (dow >= 1) & (dow <= 3)
    return days[valid], rows[starts[valid, None] + np.arange(len(slots))]


def qualifying_days(values, dates, slot, support, slots, *, count_only=True):
    """Return qualifying dates and their counted row indices in chronological order."""
    days, rows = candidate_days(dates, slot, slots, count_only=count_only)
    if support is None:
        windows = values[rows]
        active = (windows > 0).any(axis=1)
        coverage = divide((np.isfinite(windows) & active[:, None]).sum(axis=(1, 2)),
                          len(slots) * active.sum(axis=1))
        return days[coverage >= COUNT_COVERAGE], rows[coverage >= COUNT_COVERAGE]
    if not support.any():
        return days[:0], rows[:0]
    coverage = np.isfinite(values[rows][..., support]).mean(axis=(1, 2))
    return days[coverage >= COUNT_COVERAGE], rows[coverage >= COUNT_COVERAGE]


def select_count_days(days, before, n):
    end = np.searchsorted(days, before)
    start = np.searchsorted(days, before - np.timedelta64(LOOKBACK, "D"))
    return slice(max(start, end - n), end)


def count_scales(actual, expected, *, site_level=False, kappa=COUNT_KAPPA):
    expected = np.where(np.isfinite(actual), expected, 0)
    axis = None if site_level else (0, 1)
    return (np.nansum(actual, axis=axis) + kappa) / (np.nansum(expected, axis=axis) + kappa)


def city_day_index(history, train_profile, support, monitored, test_start, schedule):
    """City-wide volume of each candidate count day relative to the median day.

    Compares permanent counters (monitored) with their training profiles. Days outside CITY_INDEX_LIMITS are
    screened out.
    """
    slots = COUNT_SLOTS[schedule]
    days, rows = candidate_days(history.dates, history.slot, slots)
    window = select_count_days(days, test_start, len(days))
    days, rows = days[window], rows[window]
    ratios = day_index_ratios(history, monitored, rows, train_profile, support, slots)
    index = np.ma.median(np.ma.masked_invalid(ratios), axis=0).filled(np.nan)
    median = np.median(index[np.isfinite(index)]) if np.isfinite(index).any() else np.nan
    return days, divide(index, median)


def day_index_ratios(history, monitored, rows, train_profile, support, slots):
    actual = history.values[monitored[:, None, None], rows[None]]
    expected = train_profile[monitored, 0][:, slots][:, None]
    support = support[monitored]
    valid = np.isfinite(actual) & np.isfinite(expected) & support[:, None, None, :]
    count = valid.sum(axis=(2, 3))
    enough = count >= COUNT_COVERAGE * len(slots) * support.sum(axis=1, keepdims=True)
    actual = np.sum(actual, axis=(2, 3), where=valid, dtype=float)
    expected = np.sum(np.broadcast_to(expected, valid.shape), axis=(2, 3), where=valid)
    return divide(actual, np.where(enough, expected, 0))


def direct_count(profile, observed, slots):
    """Use the count itself in its observed weekday slots and the profile elsewhere."""
    direct = profile.copy()
    direct[0, slots] = np.where(np.isfinite(observed), observed, direct[0, slots])
    return direct
