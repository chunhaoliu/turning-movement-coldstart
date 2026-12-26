"""Checks on synthetic data. Run with python -m unittest discover -s tests."""

import unittest

import numpy as np

from coldstart import counts, detectors, factor, neighbors, timing
from coldstart.data import History

RNG = np.random.default_rng(0)
SUPPORT = np.array([True] * 8 + [False] + [True] * 3)
DAYS = np.arange("2023-01-02", "2023-02-27", dtype="datetime64[D]")


def profile(level):
    shape = RNG.dirichlet(np.full(96, 20.), 3)
    split = factor.normalise_split(RNG.random((3, factor.N_PERIODS, 12)), SUPPORT)
    return np.full(3, float(level)), shape, split


def history(profiles, days=DAYS):
    day = np.repeat(np.select([(days.astype(int) + 3) % 7 == 6, (days.astype(int) + 3) % 7 == 5], [2, 1], 0), 96)
    slot = np.tile(np.arange(96), len(days))
    return History(np.stack([p[day, slot] for p in profiles]), np.repeat(days, 96), slot, day)


class CoreTest(unittest.TestCase):
    def test_factors_reconstruct_the_level_and_the_split(self):
        level, shape, split = profile(9000)
        composed = factor.compose(level, shape, split)
        np.testing.assert_allclose(np.nansum(composed, axis=(1, 2)), level)
        found = factor.decompose(composed, SUPPORT)
        for actual, expected in zip(found[:3], (level, shape, split)):
            np.testing.assert_allclose(actual, expected)

    def test_a_count_moves_the_estimate_to_the_true_volumes(self):
        level, shape, split = profile(20000)
        truth = factor.compose(level, shape, split)
        _, _, wrong = profile(1)
        slots = counts.COUNT_SLOTS["14h"]
        before = factor.compose(level / 3, shape, wrong)
        after = factor.calibrate(level / 3, shape, wrong, SUPPORT, truth[:1, slots], slots)
        errors = [np.nanmean(np.abs(p[0, slots] - truth[0, slots])) for p in (before, after)]
        self.assertLess(errors[1], 0.1 * errors[0])

    def test_screen_flags_a_day_with_unusual_traffic(self):
        profiles = [np.nan_to_num(factor.compose(*profile(v))) for v in (8000, 9000, 10000)]
        data = history(profiles)
        unusual = np.datetime64("2023-02-07")
        data.values[:, data.dates == unusual] *= 0.6
        days, index = counts.city_day_index(data, np.stack(profiles), np.tile(SUPPORT, (3, 1)), np.array([0, 1]),
                                            np.datetime64("2023-02-28"), "14h")
        low, high = counts.CITY_INDEX_LIMITS
        np.testing.assert_array_equal(days[(index < low) | (index > high)], [unusual])

    def test_detector_split_conserves_the_approach_totals(self):
        support = SUPPORT.reshape(4, 3)
        volumes = np.where(support, RNG.integers(1, 90, (20, 4, 3)), 0).astype(float)
        totals = detectors.entries(volumes, support)
        ratios = detectors.proportions(RNG.random((20, 4, 3)), support)
        estimate = detectors.live_counts(ratios, totals).reshape(20, 4, 3)
        np.testing.assert_allclose(estimate.sum(axis=-1), totals)
        self.assertTrue((estimate[:, ~support] == 0).all())
        np.testing.assert_allclose(detectors.live_counts(detectors.proportions(volumes, support), totals),
                                   volumes.reshape(20, 12))

    def test_learned_detector_split_recovers_a_common_split(self):
        support = np.tile(SUPPORT.reshape(4, 3), (4, 1, 1))
        _, _, split = profile(1)
        base = [np.nan_to_num(factor.compose(np.full(3, v), profile(1)[1], split)) for v in (6000., 8000., 9000., 7000.)]
        major = np.tile([True, False, False, True], (4, 1))
        train, val, test = (history(base, DAYS[s]) for s in (slice(0, 28), slice(28, 42), slice(42, 49)))
        models = detectors.fit_hgb(train, val, support, major, None, np.arange(3))
        totals = detectors.entries(test.values.reshape(4, -1, 4, 3), support[:, None])
        ratios = detectors.hgb_ratios(models, totals, test.slot, test.day, support[3], major, None, 3)
        uniform = np.broadcast_to(detectors.proportions(np.zeros((4, 3)), support[3]), ratios.shape)
        learned, naive = (np.abs(detectors.live_counts(r, totals[3]) - test.values[3]).mean() for r in (ratios, uniform))
        self.assertLess(learned, 0.5 * naive)

    def test_neighbors_scale_the_profile_by_the_nearest_anomalies(self):
        target, near, far = (np.full((3, 96, 12), v) for v in (10., 20., 30.))
        data = history([near, far], DAYS[:2])
        data.values[0] *= 1.5
        live = np.stack([neighbors.anomalies(v, p, data.day, data.slot) for v, p in zip(data.values, (near, far))])
        self.assertAlmostEqual(neighbors.distance_km(np.array([[43., -79.]]), np.array([[44., -79.]]))[0, 0], 111.2, 1)
        issue = np.arange(40, 60)
        only = neighbors.forecast(target, live[:1], np.array([1.]), data.day, data.slot, issue, 1)
        both = neighbors.forecast(target, live, np.array([1., 1.]), data.day, data.slot, issue, 1)
        np.testing.assert_allclose(only, 15, rtol=0.02)
        np.testing.assert_allclose(both, 12.5, rtol=0.02)

    def test_the_optimal_plan_is_no_worse_than_webster_and_errors_cost_delay(self):
        flow = RNG.integers(20, 500, (30, 4, 3)).astype(float)
        flow[0] = 0
        capacity = np.full(4, 3600.)
        best = timing.webster_delay(flow, capacity, *timing.optimal_plan(flow, capacity, 1.6), 1.6)[0]
        cycle, split = timing.webster_plan(flow, capacity, 1.6)
        self.assertTrue((best <= timing.webster_delay(flow, capacity, np.round(cycle), np.round(split * 400) / 400,
                                                      1.6)[0] + 1e-6).all())
        lanes, approaches = np.full(4, 2.), np.ones(4, bool)
        exact = timing.timing_errors(flow[1:], flow[1:], lanes, approaches)
        wrong = timing.timing_errors(flow[1:], flow[1:][:, [1, 0, 3, 2]], lanes, approaches)
        np.testing.assert_allclose(exact["delay_increase_pct"], 0)
        self.assertGreaterEqual(wrong["delay_increase_pct"].min(), -1e-9)
        self.assertGreater(np.median(wrong["delay_increase_pct"]), 0)


if __name__ == "__main__":
    unittest.main()
