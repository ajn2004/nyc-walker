import unittest
from dataclasses import replace

import numpy as np

from nyc_walker import Corner, Model, Policy, Trip, paired_trials, rank_routes, speed_sweep
from nyc_walker.comparison import _rollout
from nyc_walker.model import signals, visits, walk


class DecisionTests(unittest.TestCase):
    def test_single_crossing_or_turn_has_analytic_cutoff(self):
        # Cross south now or walk east and face a fresh clock for the crossing.
        trip = Trip(Corner(86, "Third", "NE"), Corner(86, "Second", "SW"))
        for split in (0.40, 0.50, 0.65):
            m = Model(pace_bounds=(1, 1), ns_share=split)
            p = Policy(trip, m)
            red = m.cycle - m.split
            cutoff = red**2 / (2 * m.cycle)
            waits = p.wait_intervals()
            self.assertEqual(waits.action.to_list(), ["wait", "turn"])
            self.assertAlmostEqual(waits.iloc[0].to_s, cutoff)
            costs = p.action_costs(trip.start, m.cycle - cutoff)
            self.assertAlmostEqual(costs["S"], costs["E"])
            free = m.block_m / m.speed
            self.assertAlmostEqual(p.best_fixed().mean_s, free + cutoff)
            self.assertAlmostEqual(p.mean_s, free + (red * cutoff - cutoff**2 / 2) / m.cycle)
            self.assertAlmostEqual(Policy(trip, m, allow_wait=False).mean_s,
                                   free + red * cutoff / m.cycle)

    def test_wait_intervals_match_direct_action_values(self):
        for pattern in ("independent", "wave", "synchronized"):
            p = Policy(model=Model(pattern=pattern, ns_share=.57,
                                   speeds={(85, "Second"): 1.15}))
            for node, rows in p.wait_intervals().groupby("corner", sort=False):
                self.assertEqual(rows.iloc[0].from_s, 0)
                north = rows.iloc[0].cross in "NS"
                top = p.model.cycle if north else p.model.split
                self.assertAlmostEqual(rows.iloc[-1].to_s, top - (p.model.split if north else 0))
                np.testing.assert_allclose(rows.to_s.to_numpy()[:-1], rows.from_s.to_numpy()[1:])
                for row in rows.itertuples():
                    for r in np.linspace(row.from_s, row.to_s, 7)[1:-1]:
                        costs = p.action_costs(node, top - r)
                        delta = costs[row.cross] - costs[row.sidewalk]
                        action = "tie" if abs(delta) < 1e-8 else "wait" if delta < 0 else "turn"
                        self.assertEqual(action, row.action)

    def test_cutoff_changes_with_correlation(self):
        node = Corner(85, "Second", "NE")
        a = Policy().action_costs(node, 70)  # 20 seconds until N/S WALK
        b = Policy(model=Model(pattern="wave")).action_costs(node, 70)
        self.assertLess(a["E"], a["S"])
        self.assertLess(b["S"], b["E"])

    def test_decision_from_visible_countdown(self):
        node = Corner(85, "Second", "NE")
        p = Policy()
        self.assertEqual(p.decide(node, "EW", 20), "E")
        self.assertEqual(p.decide(node, "EW", 10), "S")
        self.assertEqual(Policy(model=Model(pattern="wave")).decide(node, "EW", 20), "S")
        self.assertEqual(Policy(allow_wait=False).decide(node, "EW", 10), "E")
        self.assertIsNone(p.decide(p.trip.end, "NS", 4))
        with self.assertRaises(ValueError):
            p.decide(node, "EW", 46)

    def test_exhaustive_independent_fixed_mean(self):
        trip = Trip(Corner(82, "First", "SE"), Corner(84, "Third", "NW"))
        m = Model(ns_share=.63, speeds={(83, "Second"): 1.2})
        reference = rank_routes(trip, m, trials=2).ranking
        fixed = Policy(trip, m).best_fixed()
        self.assertAlmostEqual(fixed.mean_s, reference.integrated_s.min())
        self.assertAlmostEqual(fixed.mean_s, reference.loc[reference.path == fixed.path, "integrated_s"].item())

    def test_exhaustive_linked_clocks(self):
        # Without an avenue change these lights are all functions of one
        # uniform phase. Enumerate each path independently using the old engine.
        trip = Trip(Corner(85, "Third", "NW"), Corner(83, "Third", "SE"))
        n = 20000
        for pattern in ("wave", "synchronized"):
            m = Model(pattern=pattern, lag=-11, ns_share=.46)
            start = m.cycle * (np.arange(n) + .5) / n

            def read(junction, when):
                shift = (junction[0] - 85) * m.lag if pattern == "wave" else 0
                return m.phase(start + when - shift)

            times = {path: walk(m, visits(trip, path), n, read)[0] for path in trip.paths()}
            p = Policy(trip, m)
            fixed = p.best_fixed()
            self.assertAlmostEqual(fixed.mean_s, min(t.mean() for t in times.values()), delta=.02)
            self.assertAlmostEqual(fixed.mean_s, times[fixed.path].mean(), delta=.02)
            # With one known clock the conditional optimum equals the best
            # realized path for that phase, even though no future sensor is read.
            self.assertAlmostEqual(p.mean_s, np.min(list(times.values()), axis=0).mean(), delta=.02)

    def test_same_corner_and_forced_route(self):
        start = Trip().start
        for end in (start, Corner(82, "Third", "SW")):
            trip = Trip(start, end)
            row = speed_sweep([1.4], trip).iloc[0]
            self.assertAlmostEqual(row.saved_s, 0)
            self.assertAlmostEqual(row.wait_gain_s, 0)
            self.assertTrue(Policy(trip).wait_intervals().empty)
            trial = paired_trials(trip, trials=5)
            np.testing.assert_allclose(trial.saved_s, 0, atol=1e-9)


class ForwardTests(unittest.TestCase):
    def test_reveal_only_after_commitment(self):
        trip = Trip(Corner(86, "Third", "SE"), Corner(82, "First", "SE"))
        m = Model(speeds={(85, "Third"): .96})
        p = Policy(trip, m)
        routes = []
        for hidden in (1., 46.):
            seen = []

            def observe(j, t, *, indices):
                seen.append((j, t.item()))
                return np.array([10. if j == trip.start.junction else hidden])

            _, path, _ = _rollout(p, 1, observe)
            routes.append(path[0])
            self.assertEqual(seen[0], (trip.start.junction, 0.))
            target = trip.start.step(path[0][0]).junction
            self.assertEqual(seen[1][0], target)
            self.assertAlmostEqual(seen[1][1], 34 / m.speeds.get(target, m.speed))
            self.assertEqual(len(seen), 7)
        self.assertEqual(routes[0][0], routes[1][0])

    def test_rollouts_obey_the_original_pacing_rule(self):
        for pattern in ("independent", "wave", "synchronized"):
            m = Model(pattern=pattern, speeds={(85, "Third"): 1.1})
            n = 25
            read = signals(m, n, 471)
            for allow in (True, False):
                p = Policy(Trip(), m, allow_wait=allow)
                times, paths, voluntary = _rollout(p, n, read)
                if not allow:
                    np.testing.assert_allclose(voluntary, 0, atol=1e-8)
                for i, path in enumerate(paths):
                    def sensor(j, t):
                        return read(j, t, indices=[i])
                    score, _ = walk(m, visits(p.trip, path), 1, sensor)
                    self.assertAlmostEqual(times[i], score.item())

    def test_predictions_agree_with_paired_trials(self):
        for pattern in ("wave", "independent", "synchronized"):
            m = Model(pattern=pattern)
            df = paired_trials(model=m, trials=3500, seed=86)
            expected = speed_sweep([m.speed], model=m).iloc[0]
            for col in ["fixed_s", "turn_s", "adaptive_s", "saved_s", "wait_gain_s"]:
                self.assertAlmostEqual(expected[col], df[col].mean(), delta=5 * df[col].sem() + 1e-6)

    def test_speed_sweep_reoptimizes_every_row(self):
        m = Model(pattern="wave")
        results = speed_sweep([1., 1.4, 2.], model=m)
        self.assertGreater(results.fixed_path.nunique(), 1)
        for row in results.itertuples():
            self.assertAlmostEqual(row.fixed_s, Policy(model=replace(m, speed=row.speed)).best_fixed().mean_s)
            self.assertLessEqual(row.adaptive_s, row.fixed_s + 1e-8)
            self.assertLessEqual(row.adaptive_s, row.turn_s + 1e-8)


if __name__ == "__main__":
    unittest.main()
