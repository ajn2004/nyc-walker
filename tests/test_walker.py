import math
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from nyc_walker import Corner, Model, Trip, compare_paths, rank_routes
from nyc_walker.experiment import _IndependentMean
from nyc_walker.model import Visit, advance, signals, visits, walk


class GridTests(unittest.TestCase):
    def test_four_sides(self):
        nw = Corner(86, "Third", "NW")
        self.assertEqual(nw.step("S"), Corner(86, "Third", "SW"))
        self.assertEqual(nw.step("S").step("S"), Corner(85, "Third", "NW"))
        self.assertEqual(nw.step("E").step("E"), Corner(86, "Second", "NW"))
        with self.assertRaises(ValueError):
            Corner(60, "Fifth", "SW").step("W")
        with self.assertRaises(ValueError):
            Corner(101, "First", "SE")

    def test_all_paths(self):
        trip = Trip()
        paths = trip.paths()
        self.assertEqual(len(set(paths)), 2002)
        self.assertEqual(len(paths), trip.count)
        for path in paths:
            self.assertEqual(trip.corners(path)[-1], trip.end)
        reverse = Trip(trip.end, trip.start)
        self.assertEqual(reverse.corners("W" * 5 + "N" * 9)[-1], trip.start)
        with self.assertRaises(ValueError):
            trip.corners("SSEE")

    def test_sampling_does_not_enumerate_the_grid(self):
        trip = Trip(Corner(60, "Fifth", "SW"), Corner(100, "York", "NE"))
        self.assertEqual(trip.count, math.comb(96, 15))
        paths = trip.paths(100, seed=12)
        self.assertEqual(paths, trip.paths(100, seed=12))
        self.assertEqual(len(set(paths)), 100)
        for path in paths:
            self.assertEqual(trip.corners(path)[-1], trip.end)
        result = rank_routes(trip, trials=4, limit=3)
        self.assertFalse(result.exhaustive)
        self.assertEqual(len(result.ranking), 3)

    def test_degenerate_trips(self):
        start = Trip().start
        result = rank_routes(Trip(start, start), trials=2)
        self.assertEqual(result.ranking.iloc[0].mean_s, 0)
        self.assertTrue(result.replay().empty)
        self.assertEqual(Trip(start, start.step("S")).paths(), ["S"])
        self.assertEqual(Trip(start, start.step("E")).paths(), ["E"])


class ModelTests(unittest.TestCase):
    def test_midpoint_visibility_and_local_pace(self):
        # At E 86th and Third both sidewalks are open from the SE corner.
        trip = Trip(Corner(86, "Third", "SE"), Corner(82, "First", "SE"))
        m = Model(speed=1.5, speeds={(85, "Third"): 1.0}, pace_bounds=(1, 1))
        observations = []

        def watch(junction, when):
            observations.append((junction, when.item()))
            return np.zeros_like(when)

        trace = []
        walk(m, visits(trip, "S" * 8 + "E" * 4), 1, watch, trace)
        self.assertEqual(observations[0], ((86, "Third"), 0))
        self.assertEqual(observations[1], ((85, "Third"), 34))
        self.assertNotIn((86, "Second"), [j for j, t in observations])
        self.assertEqual(len(observations), 7)
        self.assertEqual(trace[0]["finish_s"], 68)
        self.assertEqual(trace[1]["finish_s"], 80)
        self.assertEqual(trace[2]["base_mps"], 1.5)
        observations.clear()
        walk(m, visits(trip, "E" * 4 + "S" * 8), 1, watch)
        self.assertEqual(observations[1][0], (86, "Second"))
        self.assertAlmostEqual(observations[1][1], 34 / 1.5)
        self.assertNotIn((85, "Third"), [j for j, t in observations])

    def test_bounded_pacing(self):
        m = Model(pace_bounds=(0.8, 1.25))
        # 10 s nominal, 8 s fastest, 12.5 s slowest.
        # Just catch NS, coast to NS opening, coast to bound, ordinary green.
        p = np.array([36., 79., 50., 3.])
        np.testing.assert_allclose(m.second_half(p, 10, "S"), [8, 11, 12.5, 10])
        np.testing.assert_allclose(m.second_half(p, 10, ""), 10)
        np.testing.assert_allclose(replace(m, pace_bounds=(1, 1)).second_half(p, 10, "S"), 10)
        # A short red between two long greens must not induce a sprint inside one green.
        m = Model(ns_share=0.95, pace_bounds=(0.8, 2))
        self.assertEqual(m.second_half(np.array([1.]), 20, "N")[0], 20)

    def test_signal_boundaries_and_clock_reuse(self):
        m = Model(speed=1, cycle=90)
        p = m.phase(np.array([0, 45, 90, -1, 44.999]))
        np.testing.assert_allclose(m.wait(p, "E"), [45, 0, 45, 0, 0.001])
        np.testing.assert_allclose(m.wait(p, "S"), [0, 45, 0, 1, 0])
        calls = []

        def read(junction, when):
            calls.append(junction)
            return np.array([85.])

        visit = Visit(Trip().start, "", "ES")
        t, w = advance(m, visit, np.zeros(1), read)
        self.assertEqual(calls, [(86, "Third")])
        self.assertEqual(t.item(), 24)
        self.assertEqual(w.item(), 0)

    def test_signal_patterns(self):
        t = np.zeros(100)
        for pattern in ("wave", "synchronized", "independent"):
            m = Model(pattern=pattern, lag=7)
            read = signals(m, 100, 123)
            a = read((85, "Third"), t)
            b = read((86, "Third"), t)
            if pattern == "wave":
                np.testing.assert_allclose(b, m.phase(a - 7))
            elif pattern == "synchronized":
                np.testing.assert_allclose(a, b)
            else:
                self.assertFalse(np.allclose(a, b))

    def test_invalid_settings(self):
        for kwargs in [dict(speed=0), dict(block_m=10), dict(cycle=0), dict(ns_share=1),
                       dict(speeds={(90, "First"): -1}), dict(pattern="bad"),
                       dict(speed=math.nan), dict(pace_bounds=(1.01, 1.2))]:
            with self.assertRaises(ValueError):
                Model(**kwargs)


class ExperimentTests(unittest.TestCase):
    def test_integral_matches_analytic_cases(self):
        m = Model(pace_bounds=(1, 1), speed=1)
        mean = _IndependentMean(m)
        # First crossing has red duration R, so E[wait] = R^2 / (2C).
        one = 12 + 45**2 / 180
        # After a wait the first WALK has 45 s left at departure.
        # Otherwise its residual duration is uniform on [0,45).
        two = one + 12 + (45 - 12) / 2 + (45 - 12)**2 / 180
        self.assertAlmostEqual(mean.cost(Visit(Trip().start, "", "S")), one)
        self.assertAlmostEqual(mean.cost(Visit(Trip().start, "", "SE")), two)
        self.assertAlmostEqual(mean.cost(Visit(Trip().start, "E", "SE")), 68 + two)

    def test_integral_against_dense_quadrature(self):
        for m in (Model(), Model(speed=0.9, ns_share=0.38, cycle=60),
                  Model(cycle=48, ns_share=0.7, pace_bounds=(0.5, 1.7))):
            phases = (np.arange(80000) + 0.5) * m.cycle / 80000
            reference = _IndependentMean(m)
            for axes in ("", "E", "S", "ES", "SE"):
                v = Visit(Trip().start, "E", axes)
                t, _ = advance(m, v, np.zeros_like(phases), lambda j, when: phases)
                self.assertAlmostEqual(t.mean(), reference.cost(v), delta=0.003)

    def test_seed_pairing_and_trace(self):
        for pattern in ("independent", "wave", "synchronized"):
            m = Model(pattern=pattern)
            study = rank_routes(model=m, trials=6, seed=88, limit=8)
            repeat = rank_routes(model=m, trials=6, seed=88, limit=8)
            pd.testing.assert_frame_equal(study.ranking, repeat.ranking)
            self.assertEqual("integrated_s" in study.ranking, pattern == "independent")
            self.assertTrue(study.ranking.mean_s.is_monotonic_increasing)
            row = study.ranking.iloc[0]
            traces = [study.replay(row.path, i) for i in range(1, 7)]
            self.assertAlmostEqual(row.mean_s, np.mean([t.finish_s.iloc[-1] for t in traces]))
            self.assertAlmostEqual(row.wait_s, np.mean([t.wait_s.sum() for t in traces]))
            pairs = compare_paths([row.path, row.path], model=m, trials=6, seed=88)
            self.assertEqual(pairs.iloc[1].paired_se_s, 0)
            self.assertAlmostEqual(pairs.iloc[0].mean_s, row.mean_s)


if __name__ == "__main__":
    unittest.main()
