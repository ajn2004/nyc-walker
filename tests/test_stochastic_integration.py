import unittest
from dataclasses import replace

import numpy as np

from nyc_walker import Corner, Model, Policy, Trip
from nyc_walker.model import signals
from nyc_walker.pedestrian import (PedestrianModel, first_arrival_uncertainty,
                                   pedestrian_worlds)
from nyc_walker.stochastic import (DeterministicRule, StochasticPolicy,
                                   stochastic_rollout)

WAVE = Model(pattern="wave")


class ModelIntegrationTests(unittest.TestCase):
    def test_model_uncertainty_validation_and_property(self):
        self.assertFalse(Model().uncertain)
        self.assertTrue(Model(speed_cv=.1).uncertain)
        self.assertTrue(Model(block_speed_cv=.1).uncertain)
        self.assertTrue(Model(pace_error_cv=.1).uncertain)
        for kwargs in [dict(speed_cv=-.1), dict(block_speed_cv=float("nan")),
                       dict(pace_error_cv=float("inf")),
                       dict(speed_corr=1.1), dict(speed_corr=-1.1)]:
            with self.assertRaises(ValueError):
                Model(**kwargs)
        m = Model(pattern="wave", speed_cv=.1, block_speed_cv=.05,
                  pace_error_cv=.02, speed_corr=.3)
        p = PedestrianModel.from_model(m)
        self.assertEqual((p.between_cv, p.within_cv, p.acceleration_cv,
                          p.correlation), (.1, .05, .02, .3))

    def test_model_fields_wire_into_policy_and_explicit_ped_overrides(self):
        trip = Trip()
        typed = replace(WAVE, speed_cv=.1)
        implicit = StochasticPolicy(trip, typed, bins=128)
        explicit = StochasticPolicy(trip, WAVE, PedestrianModel(between_cv=.1),
                                    bins=128)
        self.assertEqual(implicit.mean_s, explicit.mean_s)
        # An explicit deterministic pedestrian model overrides Model fields
        # and delegates to the exact deterministic solver.
        exact = Policy(trip, WAVE)
        delegated = StochasticPolicy(trip, typed, PedestrianModel())
        self.assertEqual(delegated.mean_s, exact.mean_s)
        np.testing.assert_allclose(
            delegated.action_values(trip.end, np.arange(3.), np.ones(3),
                                    np.zeros(3), False), [])
        chosen = delegated.choose(trip.start, np.full(4, 50.), np.ones(4),
                                  np.zeros(4), False, start=True)
        self.assertEqual(chosen.shape, (4,))

    def test_negative_correlation_analytic_variance_is_nonnegative(self):
        info = first_arrival_uncertainty(
            2.0, WAVE, PedestrianModel(within_cv=.2, correlation=-1.0))
        self.assertGreaterEqual(info["sigma_time_s"], 0.0)
        self.assertTrue(np.isfinite(info["sigma_speed_mps"]))


class ZeroLengthAndTieTests(unittest.TestCase):
    def test_no_edge_trip_with_correlated_within_draws(self):
        start = Trip().start
        trip = Trip(start, start)
        wave = Model(pattern="wave")
        for ped in (PedestrianModel(within_cv=.1, correlation=.5),
                    PedestrianModel(between_cv=.1, within_cv=.1,
                                    correlation=.2)):
            policy = StochasticPolicy(trip, wave, ped, bins=64, u_bins=5)
            self.assertEqual(policy.mean_s, 0.0)
            worlds = pedestrian_worlds(ped, 12, 0, seed=5)
            obs = signals(wave, 12, 5)
            result = stochastic_rollout(trip, wave, ped, worlds, obs, policy,
                                        record_trace=True)
            np.testing.assert_allclose(result["elapsed"], 0.0)
            np.testing.assert_array_equal(result["path"], [""] * 12)
            self.assertEqual(result["actual_mps_by_step"].shape, (12, 0))

    def test_choose_matches_cost_tie_rule_under_no_wait(self):
        trip = Trip()
        ped = PedestrianModel(within_cv=.05)
        policy = StochasticPolicy(trip, WAVE, ped, allow_wait=False,
                                  bins=128, u_bins=5)
        # Find a corner with one crossing and one sidewalk alternative.
        node = next(n for n, es in policy.edges.items()
                    if len(es) == 2 and es[0].crossing != es[1].crossing)
        phases = np.linspace(0, WAVE.cycle, 37, endpoint=False)
        pref = np.ones_like(phases)
        state = np.zeros_like(phases)
        costs = policy.action_values(node, phases, pref, state, False)
        chosen = policy.choose(node, phases, pref, state, False)
        crossing = [i for i, e in enumerate(policy.edges[node]) if e.crossing][0]
        sidewalk = 1 - crossing
        red = WAVE.wait(phases, policy.edges[node][crossing].direction) > 1e-9
        np.testing.assert_allclose(costs[crossing][red],
                                   costs[sidewalk][red], atol=1e-8)
        self.assertTrue(np.all(chosen[red] == sidewalk))


class TraceTests(unittest.TestCase):
    def _check_trace_relations(self, ped, rule, observed_pace=None):
        trip, wave = Trip(), replace(WAVE, speed=2.0)
        n = 300
        worlds = pedestrian_worlds(ped, n, 14, seed=55)
        obs = signals(wave, n, 55)
        fixed = Policy(trip, wave).best_fixed().path
        result = stochastic_rollout(trip, wave, ped, worlds, obs, rule,
                                    fixed_path=fixed, record_trace=True)
        actual = result["actual_mps_by_step"]
        intended = result["intended_mps_by_step"]
        estimated = result["estimated_mps_by_step"]
        for array in (actual, intended, estimated):
            self.assertEqual(array.shape, (n, 14))
            self.assertTrue(np.isfinite(array).all())
            self.assertTrue(np.all(array > 0))
        ratio = actual / intended
        accel = worlds.acceleration_factor
        self.assertTrue(np.all(np.isclose(ratio, 1.0)
                               | np.isclose(ratio, accel)))
        adjusted = ~np.isclose(ratio, 1.0)
        self.assertGreater(adjusted.sum(), 0)
        np.testing.assert_allclose(actual[adjusted],
                                   intended[adjusted] * accel[adjusted])
        # Intentional pace changes differ from the baseline estimate.
        changed = ~np.isclose(intended, estimated, rtol=1e-7)
        self.assertGreater(changed.sum(), 0)
        return result

    def test_trace_distinguishes_actual_intended_estimated(self):
        ped = PedestrianModel(within_cv=.15, acceleration_cv=.2)
        wave = replace(WAVE, speed=2.0)
        policy = StochasticPolicy(Trip(), wave, ped, bins=256)
        self._check_trace_relations(ped, policy)

    def test_naive_rule_trace_uses_intended_multiplier(self):
        ped = PedestrianModel(within_cv=.1, acceleration_cv=.15)
        wave = replace(WAVE, speed=2.0)
        rule = DeterministicRule(Policy(Trip(), wave), observed_pace=False)
        self._check_trace_relations(ped, rule)


if __name__ == "__main__":
    unittest.main()
