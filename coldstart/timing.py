"""Two-phase signal plans from estimated peak-hour volumes, scored under the observed volumes."""

import numpy as np


PEAKS = {"AM": 30, "PM": 66}
APPROACHES = ("EB", "NB", "SB", "WB")
PHASE = np.array([0, 1, 1, 0])
OPPOSITE = np.array([3, 2, 1, 0])
LOST = 8
CYCLE_RANGE = (60, 150)
SATURATION = 1800
DELAY_VC_CAP = 0.95
SPLIT_INTERVALS = 400


def peak_hours(actual, dates, slot, day, present):
    """Pick complete 07:30 and 16:30 local-time hours on non-holiday Tue–Thu."""
    if not present.any():
        return np.empty((0, 4), dtype=int), np.empty(0, dtype=str)
    weekday = (dates.astype("datetime64[D]").astype(int) + 3) % 7
    peak = np.isin(slot, list(PEAKS.values())) & (day == 0) & np.isin(weekday, [1, 2, 3])
    start = np.flatnonzero(peak[:max(0, len(slot) - 3)])
    quarters = start[:, None] + np.arange(4)
    valid = (np.all(slot[quarters] == slot[start, None] + np.arange(4), axis=1)
             & np.all(dates[quarters] == dates[start, None], axis=1)
             & np.isfinite(actual[quarters][..., present]).all(axis=(1, 2)))
    return quarters[valid], np.where(slot[start[valid]] == PEAKS["AM"], "AM", "PM")


def equivalent_flow(flow, left_equivalent):
    return flow.sum(axis=-1) + (left_equivalent - 1) * flow[..., 0]


def webster_plan(flow, capacity, left_equivalent):
    ratio = equivalent_flow(flow, left_equivalent) / capacity
    critical = np.stack([ratio[:, PHASE == phase].max(axis=1) for phase in (0, 1)], axis=1)
    combined = critical.sum(axis=1, keepdims=True)
    split = np.divide(critical, combined, out=np.full_like(critical, 0.5), where=combined > 0)
    cycle = np.clip((1.5 * LOST + 5) / np.maximum(1 - combined[:, 0], np.finfo(float).eps), *CYCLE_RANGE)
    return cycle, split


def webster_delay(actual, capacity, cycle, split, left_equivalent):
    """Evaluate hourly vehicle delay under a plan and flag its uncapped v/c failures."""
    green = split[:, PHASE] * (1 - LOST / cycle[:, None])
    flow = actual.sum(axis=-1)
    demand = equivalent_flow(actual, left_equivalent)
    service = capacity * green
    vc = np.divide(demand, service, out=np.full_like(demand, np.inf), where=service > 0)
    vc = np.where(flow > 0, vc, 0)
    x = np.minimum(vc, DELAY_VC_CAP)
    uniform = cycle[:, None] * (1 - green) ** 2 / (2 * (1 - green * x))
    random = np.divide(x ** 2, 2 * (flow / 3600) * (1 - x), out=np.zeros_like(x), where=flow > 0)
    hourly = ((uniform + random) * flow).sum(axis=1)
    vehicles = flow.sum(axis=1)
    per_vehicle = np.divide(hourly, vehicles, out=np.full_like(hourly, np.nan), where=vehicles > 0)
    return hourly, per_vehicle, (vc > 1).any(axis=1)


def optimal_plan(flow, capacity, left_equivalent):
    """Minimize capped Webster delay over a grid of cycles (1 s) and green splits (1/400)."""
    cycles = np.arange(CYCLE_RANGE[0], CYCLE_RANGE[1] + 1, dtype=float)
    splits = np.arange(SPLIT_INTERVALS + 1) / SPLIT_INTERVALS
    cycle, east_west = np.repeat(cycles, len(splits)), np.tile(splits, len(cycles))
    greens = [share * (1 - LOST / cycle) for share in (east_west, 1 - east_west)]
    uniform = [cycle * (1 - green) ** 2 / 2 for green in greens]
    flow = flow.astype(float)
    demand, volume = equivalent_flow(flow, left_equivalent) / capacity, flow.sum(axis=-1)
    best = np.zeros(len(flow), dtype=int)
    for i in range(len(flow)):
        delay = np.zeros(len(cycle))
        for a in np.flatnonzero(volume[i] > 0):
            green = greens[PHASE[a]]
            x = np.minimum(np.divide(demand[i, a], green, out=np.full_like(green, np.inf), where=green > 0), DELAY_VC_CAP)
            delay += uniform[PHASE[a]] * volume[i, a] / (1 - green * x) + 1800 * x ** 2 / (1 - x)
        best[i] = delay.argmin()
    return cycle[best], np.column_stack((east_west[best], 1 - east_west[best]))


def left_warrants(flow):
    left = flow[..., 0]
    opposing = flow[:, OPPOSITE, 1:].sum(axis=-1)
    return (left >= 240) | (left * opposing >= 50_000)


def timing_errors(actual, estimate, lanes, approaches, left_equivalent=1.6, plan=optimal_plan, reference=None):
    capacity = SATURATION * np.where(np.isfinite(lanes) & (lanes > 0), lanes, 2)
    true_cycle, true_split = plan(actual, capacity, left_equivalent) if reference is None else reference
    est_cycle, est_split = plan(estimate, capacity, left_equivalent)
    true_hour, true_delay, true_over = webster_delay(actual, capacity, true_cycle, true_split, left_equivalent)
    est_hour, est_delay, est_over = webster_delay(actual, capacity, est_cycle, est_split, left_equivalent)
    delay_change = np.divide(est_delay - true_delay, true_delay, out=np.full_like(true_delay, np.nan),
                             where=true_delay > 0)
    rows = dict(green_error_pp=100 * np.abs(est_split[:, 0] - true_split[:, 0]),
                cycle_error_s=np.abs(est_cycle - true_cycle),
                delay_estimate_veh_s_per_h=est_hour, delay_true_veh_s_per_h=true_hour,
                delay_estimate_s_per_veh=est_delay, delay_true_s_per_veh=true_delay,
                delay_increase_pct=100 * delay_change, oversaturated_estimate=est_over,
                oversaturated_true=true_over)
    warranted, proposed = left_warrants(actual), left_warrants(estimate)
    agreement = np.where(approaches, warranted == proposed, np.nan)
    misses = np.where(approaches & warranted, ~proposed, np.nan)
    for i, name in enumerate(APPROACHES):
        rows[f"warrant_accuracy_{name}"] = agreement[:, i]
        rows[f"warrant_false_negative_{name}"] = misses[:, i]
    return rows
