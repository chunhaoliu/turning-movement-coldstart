"""Reproduce the in-Toronto results of the paper from the City of Toronto's open turning movement counts.

Every intersection is scored on its latest visit. Models are trained on visits before the half-year of that
visit at the intersections outside its spatial fold (5 folds, 3 seeds).
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from coldstart import baselines, detectors, factor, timing
from coldstart.data import QUARTERS, count_support, load_toronto, target_view, toronto_training
from coldstart.metrics import mean_known, site_metrics

HERE = Path(__file__).resolve().parent


def half_year(dates):
    year = dates.astype("datetime64[Y]").astype("datetime64[M]")
    month = dates.astype("datetime64[M]")
    return (year + 6 * ((month - year).astype(int) >= 6)).astype("datetime64[D]")


def earlier_count(visits):
    """Counted quarters and movement volumes of the latest earlier 8-h weekday visit."""
    selected = visits.eight_hour_weekdays()[-1:]
    if not len(selected):
        return None
    values = visits.values[selected]
    slots = np.flatnonzero(np.isfinite(values).any(axis=(0, 2)))
    return slots, values[:, slots]


def detector_profile(panel, i, split, support, count=None):
    """Split the approach totals of the test visit by the model ratios or by those of an earlier count."""
    support = support.reshape(4, 3)
    ratio = detectors.proportions(split.reshape(-1, factor.N_PERIODS, 4, 3), support)
    if count is not None:
        slots, values = count
        ratio = detectors.count_ratios(ratio, values.reshape(1, -1, 4, 3), slots, support)
    totals = detectors.entries(panel.test_values[i].reshape(-1, 4, 3), panel.support[i].reshape(4, 3))
    return detectors.live_counts(ratio[0, factor.QUARTER_PERIOD], totals)


def estimate(panel, training, donors, held, seed, with_baselines):
    """Yield (method, site, profile, movement inventory) for the held-out sites."""
    source, levels, shapes = training
    train = donors[source.train_days[donors] > 0]
    # A count can reveal movements without traffic in the test visit, so T1 has its own inventory.
    counts = [earlier_count(panel.earlier[i]) for i in held]
    known = panel.support[held]
    revealed = np.stack([known[j] if c is None else count_support(known[j], c[1]) for j, c in enumerate(counts)])
    n = len(held)
    target = target_view(panel, np.r_[held, held], np.vstack((known, revealed)))
    level, regional, split = factor.predict_counted(source, train, target, np.arange(2 * n), seed, levels, shapes)
    # The level refers to the counted quarters of the test visit.
    shape = regional / np.where(target.counted, regional[0], 0).sum(axis=1)[:, None]
    shape = shape[:, None, :]
    if with_baselines:
        for method, profile in baselines.predict(source, train, target, np.arange(n), seed).items():
            for j, i in enumerate(held):
                yield f"T0 {method}", i, profile[j, 0], known[j]
    for j, i in enumerate(held):
        yield "T0 factorized", i, factor.compose(level[j], shape[j], split[j])[0], known[j]
        yield "A factorized split", i, detector_profile(panel, i, split[j], known[j]), known[j]
        if counts[j] is not None:
            k = n + j
            slots, values = counts[j][0], mean_known(counts[j][1], 0)[None]
            yield ("T1 factorized", i, factor.calibrate(level[k], shape[k], split[k], revealed[j], values, slots)[0],
                   revealed[j])
            yield "A+T1 count ratios", i, detector_profile(panel, i, split[k], revealed[j], (slots, values)), revealed[j]


class SignalPlans:
    """Score the two-phase plans that each estimate gives in the complete peak hours of the test visit."""

    def __init__(self, panel):
        self.panel, self.cases, self.rows = panel, {}, []

    def case(self, i):
        panel, present = self.panel, self.panel.support[i]
        quarters, peak = timing.peak_hours(panel.test_values[i], np.repeat(panel.dates[i], QUARTERS),
                                           np.arange(QUARTERS), np.zeros(QUARTERS, dtype=int), present)
        actual = np.where(present, panel.test_values[i][quarters], 0).sum(axis=1).reshape(-1, 4, 3)
        lanes = panel.movement_features[i, ::3, 2]
        capacity = timing.SATURATION * np.where(np.isfinite(lanes) & (lanes > 0), lanes, 2)
        return quarters, peak, actual, lanes, timing.optimal_plan(actual, capacity, 1.6)

    def record(self, method, i, profile, support):
        if i not in self.cases:
            self.cases[i] = self.case(i)
        quarters, peak, actual, lanes, reference = self.cases[i]
        if len(quarters):
            volumes = np.where(support, profile, 0)[quarters].sum(axis=1).reshape(-1, 4, 3)
            errors = timing.timing_errors(actual, volumes, lanes, self.panel.support[i].reshape(4, 3).any(axis=1),
                                          reference=reference)
            self.rows.append(pd.DataFrame(dict(method=method, site_id=self.panel.ids[i], peak=peak, **errors)))

    def summary(self):
        hours = pd.concat(self.rows).groupby(["method", "site_id", "peak"], sort=False).mean().reset_index()
        rows = []
        for method, group in hours.groupby("method", sort=False):
            increase = group.delay_increase_pct.dropna()
            rows.append(dict(method=method, hours=len(group), green_error_pp=group.green_error_pp.median(),
                             delay_median_pct=increase.median(), delay_p90_pct=increase.quantile(0.9),
                             share_over_10_pct=100 * (increase > 10).mean(), kappa=kappa(group)))
        return pd.DataFrame(rows)


def kappa(hours):
    """Cohen's kappa for left-turn protection, pooled over approaches and averaged over fits."""
    accuracy = hours[[f"warrant_accuracy_{a}" for a in timing.APPROACHES]].to_numpy()
    miss = hours[[f"warrant_false_negative_{a}" for a in timing.APPROACHES]].to_numpy()
    positive = np.isfinite(miss)
    negative = np.isfinite(accuracy) & ~positive
    fn, tn = miss[positive].sum(), accuracy[negative].sum()
    tp, fp = positive.sum() - fn, negative.sum() - tn
    total = tp + fn + fp + tn
    expected = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / total ** 2
    return ((tp + tn) / total - expected) / (1 - expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--counts", type=Path, required=True, help="Folder with the three Toronto CSV files")
    parser.add_argument("--features", type=Path, default=HERE / "data/toronto_site_features.csv")
    parser.add_argument("--folds", type=Path, default=HERE / "data/toronto_folds.json")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], choices=[0, 1, 2])
    parser.add_argument("--baselines", action="store_true", help="Also fit the three other T0 estimators")
    parser.add_argument("--signals", action="store_true", help="Also score the signal plans")
    parser.add_argument("--workers", type=int, default=3, help="Folds fitted at the same time, four threads each")
    args = parser.parse_args()

    panel = load_toronto(args.counts, args.features)
    folds = json.loads(args.folds.read_text(encoding="utf-8"))
    missing = [site for site in panel.ids if site not in folds["0"]]
    if missing:
        raise SystemExit(f"{len(missing)} intersections have no fold. Assign them with coldstart.folds.block_folds.")
    periods, jobs = half_year(panel.dates), []
    for before in np.unique(periods):
        training = toronto_training(panel, before)
        test = np.flatnonzero(periods == before)
        for seed in args.seeds:
            assignment = np.array([folds[str(seed)][site] for site in panel.ids])
            for fold in np.unique(assignment[test]):
                jobs.append((training, np.flatnonzero(assignment != fold), test[assignment[test] == fold], seed))

    rows, plans = [], SignalPlans(panel)
    with threadpool_limits(limits=4), ThreadPoolExecutor(args.workers) as pool:
        fits = pool.map(lambda job: list(estimate(panel, *job, args.baselines)), jobs)
        for done, (job, results) in enumerate(zip(jobs, fits), 1):
            print(f"\r{done}/{len(jobs)} fits", end="", file=sys.stderr, flush=True)
            for method, i, profile, support in results:
                rows.append(dict(method=method, site_id=panel.ids[i], seed=job[-1],
                                 **site_metrics(panel.test_values[i], profile, panel.support[i], support)))
                if args.signals:
                    plans.record(method, i, profile, support)
    print(file=sys.stderr)
    scores = pd.DataFrame(rows)
    sites = scores.drop(columns="seed").groupby(["method", "site_id"], sort=False).mean()
    summary = sites.groupby("method", sort=False).mean()
    summary.insert(0, "sites", sites.groupby("method", sort=False).size())
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out / "per_site.csv", index=False)
    summary.to_csv(args.out / "summary.csv")
    print(summary.round(3).to_string())
    if args.signals:
        signals = plans.summary()
        signals.to_csv(args.out / "signals.csv", index=False)
        print(signals.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
