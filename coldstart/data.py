"""Describe movements by the legs of their intersection and load the Toronto turning movement counts."""

from dataclasses import dataclass, replace
from itertools import permutations

import numpy as np
import pandas as pd

from .features import FEATURES, LEG_COLUMNS, SECTOR_COLUMNS, USE_COLUMNS, Leg, angle, take_road
from .metrics import divide

MOVEMENTS = tuple(approach + turn for approach in ("EB", "NB", "SB", "WB") for turn in "LRT")
APPROACH_BEARINGS = (270, 180, 0, 90)
DESTINATION_OFFSETS = {"L": 90, "R": 270, "T": 180}
QUARTERS = 96
LEG_LIMIT = 60
TORONTO_DATES = ("2020-01-01", "2023-05-31")

# Ontario public holidays. The first decade of Toronto counts is added in toronto_holidays.
HOLIDAYS = (
    "2019-01-01 2019-02-18 2019-04-19 2019-05-20 2019-07-01 2019-09-02 2019-10-14 2019-12-25 2019-12-26 "
    "2020-01-01 2020-02-17 2020-04-10 2020-05-18 2020-07-01 2020-09-07 2020-10-12 2020-12-25 2020-12-26 "
    "2021-01-01 2021-02-15 2021-04-02 2021-05-24 2021-07-01 2021-09-06 2021-10-11 2021-12-25 2021-12-26 "
    "2022-01-01 2022-02-21 2022-04-15 2022-05-23 2022-07-01 2022-09-05 2022-10-10 2022-12-25 2022-12-26 "
    "2023-01-01 2023-02-20 2023-04-07 2023-05-22 2023-07-01 2023-09-04 2023-10-09 2023-12-25 2023-12-26"
).split()


def substitute_holidays(days):
    """Observe weekend holidays on the next unoccupied weekday."""
    taken = set(pd.to_datetime(days))
    added = []
    for day in sorted(taken):
        if day.dayofweek >= 5:
            observed = day + pd.offsets.BDay(1)
            while observed in taken:
                observed += pd.offsets.BDay(1)
            taken.add(observed)
            added.append(observed)
    return added


HOLIDAYS += [day.strftime("%Y-%m-%d") for day in substitute_holidays(HOLIDAYS)]


def match_leg(legs, bearing):
    nearest = min(legs, key=lambda leg: angle(leg.bearing, bearing), default=None)
    return nearest if nearest is not None and angle(nearest.bearing, bearing) <= LEG_LIMIT else None


def independent_approaches(legs):
    return [match_leg(legs, bearing) for bearing in APPROACH_BEARINGS]


def movement_legs(legs):
    for approach in independent_approaches(legs):
        options = [leg for leg in legs if approach is not None and leg != approach]
        errors = [{leg: angle(leg.bearing, approach.bearing + DESTINATION_OFFSETS[turn])
                   for leg in options} for turn in "LRT"]
        choices = (assignment for assignment in permutations([*options, None, None, None], 3)
                   if all(leg is None or error[leg] <= LEG_LIMIT for error, leg in zip(errors, assignment)))
        # Keep as many turns as possible, then minimize their combined angular error.
        best = min(choices, key=lambda assignment: (assignment.count(None),
                   sum(error[leg] for error, leg in zip(errors, assignment) if leg is not None)))
        yield from ((turn, approach, destination) for turn, destination in zip("LRT", best))


def movement_roles(legs, major_rank):
    """Return columns turn, five approach attributes, three destination attributes, major."""
    major = take_road(legs)
    rows = []
    for turn, approach, destination in movement_legs(legs):
        on_major = len(major) == 2 and approach in major and approach.rank == major_rank
        rows.append(("LRT".index(turn), *(approach[1:] if approach else (np.nan,) * 5),
                     *(destination[1:4] if destination else (np.nan,) * 3), on_major))
    return np.asarray(rows, dtype=float)


def parse_legs(row):
    fields = [str(row[name]).split(";") if pd.notna(row[name]) else [] for name in LEG_COLUMNS]
    return [Leg(*map(float, values)) for values in zip(*fields, strict=True)]


def static_features(frame):
    columns = [name for name in FEATURES if name not in LEG_COLUMNS]
    columns += [name + "_missing" for name in columns if name + "_missing" in frame]
    site = frame[columns].astype(float)
    site[USE_COLUMNS] = np.log1p(site[USE_COLUMNS])
    roles = [movement_roles(parse_legs(row), row.major_rank) for _, row in frame.iterrows()]
    return site.to_numpy(), np.stack(roles)


def factor_movement_features(frame, support):
    extra, directional = [], []
    ratios = [SECTOR_COLUMNS.index(name) for name in ("sector_pois_2000", "sector_buildings_2000")]
    for (_, row), existing in zip(frame.iterrows(), support, strict=True):
        legs = parse_legs(row)
        major = take_road(legs)
        sectors = {leg: np.asarray(values) for leg, values in zip(
            legs, zip(*(str(row[name]).split(";") if pd.notna(row[name]) else [np.nan] * len(legs)
                        for name in SECTOR_COLUMNS), strict=True), strict=True)}
        missing = np.full(len(SECTOR_COLUMNS), np.nan)
        approach_counts = existing.reshape(-1, 3).sum(axis=1)
        base, context = [], []
        for i, (_, approach, destination) in enumerate(movement_legs(legs)):
            base.append((*(destination[4:] if destination else (np.nan, np.nan)),
                         existing.sum(), approach_counts[i // 3], destination in major))
            a = np.asarray(sectors.get(approach, missing), dtype=float)
            b = np.asarray(sectors.get(destination, missing), dtype=float)
            context.append(np.r_[a, b, np.log1p(b[ratios]) - np.log1p(a[ratios])])
        extra.append(base)
        directional.append(context)
    return np.asarray(extra, dtype=float), np.asarray(directional)


@dataclass
class Panel:
    """Static features of intersections, with training profiles or a counted test visit where available."""
    ids: np.ndarray
    coords: np.ndarray
    site_features: np.ndarray
    movement_features: np.ndarray
    support: np.ndarray  # (site, movement): movements that exist
    factor_features: tuple
    train_profile: np.ndarray | None = None  # (site, day type, quarter, movement)
    train_days: np.ndarray | None = None
    test_values: np.ndarray | None = None  # (site, quarter, movement), one test visit
    dates: np.ndarray | None = None  # Date of the test visit
    counted: np.ndarray | None = None  # (site, quarter)
    earlier: list | None = None  # Visits before the test visit


@dataclass
class History:
    """Continuous counts: values (site, time, movement) with the local date, quarter and day type of each time."""
    values: np.ndarray
    dates: np.ndarray
    slot: np.ndarray
    day: np.ndarray


def target_view(panel, sites, support):
    """Static features of the given sites under the given movement inventory, without any volume."""
    extra, directional = (values[sites] for values in panel.factor_features)
    extra[:, :, 2] = support.sum(axis=1, keepdims=True)
    extra[:, :, 3] = support.reshape(len(sites), 4, 3).sum(axis=-1).repeat(3, axis=-1)
    return Panel(panel.ids[sites], panel.coords[sites], panel.site_features[sites], panel.movement_features[sites],
                 support, (extra, directional), counted=panel.counted[sites] if panel.counted is not None else None)


@dataclass
class TorontoVisits:
    dates: np.ndarray
    weekday: np.ndarray
    duration: np.ndarray
    values: np.ndarray

    def eight_hour_weekdays(self):
        return np.flatnonzero(self.weekday & np.isin(self.duration, ["8R", "8S"]))


def count_support(inventory, counts):
    return inventory | (counts > 0).any(axis=(-2, -3))


# Source columns follow the movement order of MOVEMENTS, then the vehicle class.
TORONTO_VOLUME = tuple(f"{approach}_appr_{vehicle}_{turn}"
                       for approach in "wsne" for turn in "lrt"
                       for vehicle in ("cars", "truck", "bus"))


def toronto_holidays():
    days = []
    for year in range(2010, 2019):
        for month, day in ((1, 1), (7, 1), (12, 25), (12, 26)):
            days.append(pd.Timestamp(year, month, day))
        for month, day in ((2, 21), (5, 24), (9, 7), (10, 14)):
            date = pd.Timestamp(year, month, day)
            days.append(date - pd.Timedelta(days=date.dayofweek))
        days.append(pd.Timestamp(year, 1, 1) + pd.offsets.Easter() - pd.Timedelta(days=2))
    return pd.DatetimeIndex([*days, *substitute_holidays(days), *pd.to_datetime(HOLIDAYS)])


TORONTO_HOLIDAYS = toronto_holidays()


def toronto_volumes(rows):
    return rows[list(TORONTO_VOLUME)].to_numpy(dtype=float).reshape(-1, len(MOVEMENTS), 3).sum(axis=2)


def toronto_visit_selection(visits):
    """Select one latest eligible visit per site, then strictly earlier visits."""
    weekday = visits.date.dt.dayofweek
    eligible = visits[visits.signal & visits.date.between(*TORONTO_DATES)
                      & weekday.isin([1, 2, 3]) & ~visits.date.isin(TORONTO_HOLIDAYS)]
    tests = (eligible.sort_values(["date", "count_id"]).drop_duplicates("site_id", keep="last")
             .sort_values("site_id").set_index("site_id"))
    cutoff = visits.site_id.map(tests.date)
    earlier = visits[visits.signal & (visits.date >= "2010-01-01") & (visits.date < cutoff)]
    earlier = earlier.sort_values(["date", "count_id"])
    return tests, earlier


def load_toronto(folder, site_features):
    """Latest eligible visit of every signalized intersection as the test, all earlier visits as history."""
    columns = ["count_id", "count_date", "centreline_id", "px", "start_time", "end_time"]
    rows = pd.concat([pd.read_csv(folder / f"tmc_raw_data_{decade}.csv", usecols=[*columns, *TORONTO_VOLUME],
                                  dtype={"centreline_id": str, "px": str})
                      for decade in ("2010_2019", "2020_2029")], ignore_index=True)
    summary = pd.read_csv(folder / "tmc_summary_data.csv", usecols=["count_id", "count_duration"])
    visits = rows[columns[:4]].drop_duplicates().merge(summary, on="count_id", how="left", validate="one_to_one")
    visits["date"] = pd.to_datetime(visits.count_date)
    visits["site_id"] = "tor_" + visits.centreline_id
    visits["signal"] = visits.px.fillna("").str.strip().ne("")
    visits["weekday"] = visits.date.dt.dayofweek.lt(5) & ~visits.date.isin(TORONTO_HOLIDAYS)
    tests, earlier = toronto_visit_selection(visits)
    frame = pd.read_csv(site_features).set_index("site_id")
    tests = tests[tests.index.isin(frame.index)]
    frame = frame.loc[tests.index]
    site, movement = static_features(frame)
    earlier = earlier[earlier.site_id.isin(tests.index)]

    visit_ids = np.r_[tests.count_id, earlier.count_id]
    rows = rows[rows.count_id.isin(visit_ids)]
    values = toronto_volumes(rows)
    start, end = (pd.to_datetime(rows[name]) for name in ("start_time", "end_time"))
    if (not (end - start).eq(pd.Timedelta(minutes=15)).all()
            or not (start == start.dt.floor("15min")).all()
            or rows.duplicated(["count_id", "start_time"]).any()
            or not (np.isfinite(values) & (values >= 0)).all()):
        raise ValueError("Invalid quarter timestamps or vehicle volumes in the selected visits")
    cube = np.full((len(visit_ids), QUARTERS, len(MOVEMENTS)), np.nan)
    cube[pd.Index(visit_ids).get_indexer(rows.count_id), start.dt.hour * 4 + start.dt.minute // 15] = values
    n = len(tests)
    support = (cube[:n] > 0).any(axis=1)
    history, groups = [], earlier.groupby("site_id").indices
    for site_id in tests.index:
        indices = groups.get(site_id, np.array([], dtype=int))
        old = earlier.iloc[indices]
        history.append(TorontoVisits(old.date.to_numpy(dtype="datetime64[D]"), old.weekday.to_numpy(),
                                     old.count_duration.to_numpy(), cube[n + indices]))
    return Panel(tests.index.to_numpy(), frame[["lat", "lon"]].to_numpy(), site, movement, support,
                 factor_movement_features(frame, support), test_values=np.where(support[:, None], cube[:n], np.nan),
                 dates=tests.date.to_numpy(dtype="datetime64[D]"), counted=np.isfinite(cube[:n]).any(axis=2),
                 earlier=history)


def toronto_training(panel, before):
    """Build donor labels from weekdays before the group start and donor test."""
    profile = np.full((len(panel.ids), 3, QUARTERS, len(MOVEMENTS)), np.nan)
    days = np.zeros(len(panel.ids), dtype=int)
    levels = np.full(len(panel.ids), np.nan)
    shapes = np.full((len(panel.ids), QUARTERS), np.nan)
    support = np.zeros_like(panel.support)
    for i, visits in enumerate(panel.earlier):
        keep = visits.weekday & (visits.dates < before) & (visits.dates < panel.dates[i])
        values = visits.values[keep]
        support[i] = (values > 0).any(axis=(0, 1))
        if not support[i].any():
            continue
        values = np.where(support[i], values, np.nan)
        profile[i, 0] = divide(np.nansum(values, axis=0), np.isfinite(values).sum(axis=0))
        quarter_totals = np.nansum(values, axis=-1)
        totals = quarter_totals.sum(axis=-1)
        visit_shapes = divide(quarter_totals, totals[:, None])
        visit_shapes[~np.isfinite(values).any(axis=-1)] = np.nan
        shapes[i] = divide(np.nansum(visit_shapes, axis=0), np.isfinite(visit_shapes).sum(axis=0))
        days[i] = len(values)
        levels[i] = totals.mean()
    training = target_view(panel, np.arange(len(panel.ids)), support)
    return replace(training, train_profile=profile, train_days=days, counted=None), levels, shapes
