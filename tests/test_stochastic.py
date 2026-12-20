import unittest
from dataclasses import replace
from math import sqrt

import numpy as np
import pandas as pd

from nyc_walker import Corner, Model, Policy, Trip, paired_trials
from nyc_walker.comparison import _rollout
from nyc_walker.model import signals, visits, walk
from nyc_walker.noise import _NoisyWave
from nyc_walker.pedestrian import (PedestrianModel, analytic_wait_gain,
                                   first_arrival_uncertainty,
                                   normal_midpoint_quadrature,
                                   pedestrian_worlds)
from nyc_walker.stochastic import (DeterministicRule, StochasticPolicy,
                                   stochastic_rollout)
from nyc_walker.stochastic_experiment import (between_only_comparison,
                                              candidate_fixed_paths,
                                              deterministic_path_mean,
                                              fit_convolved_resonance,
                                              fit_resonance, general_comparison)

WAVE = Model(pattern="wave")


class PedestrianModelTests(unittest.TestCase):
    def test_validation_and_deterministic_default(self):
        p = PedestrianModel()
        self.assertTrue(p.deterministic)
        for kwargs in [dict(between_cv=-.1), dict(within_cv=float("nan")),
                       dict(acceleration_cv=float("inf")),
                       dict(within_cv=.1, correlation=1.1),
                       dict(within_cv=.1, correlation=-1.1)]:
            with self.assertRaises(ValueError):
                PedestrianModel(**kwargs)
        ped = PedestrianModel(between_cv=.2, within_cv=.1, acceleration_cv=.05,
                              correlation=.5)
        self.assertFalse(ped.deterministic)
        self.assertTrue(PedestrianModel(within_cv=.2, correlation=.4).correlation == .4)
        self.assertEqual(PedestrianModel(between_cv=.2).correlation, 0.)

    def test_positive_lognormal_distribution_and_autocorrelation(self):
        ped = PedestrianModel(between_cv=.15, within_cv=.10)
        worlds = pedestrian_worlds(ped, 20000, 6, seed=17)
        self.assertTrue(np.all(worlds.preferred > 0))
        self.assertAlmostEqual(worlds.preferred.mean(), 1.0, delta=.01)
        self.assertAlmostEqual(worlds.preferred.std() / worlds.preferred.mean(),
                               .15, delta=.01)
        self.assertAlmostEqual(worlds.within_factor.mean(), 1.0, delta=.03)
        lag = np.corrcoef(worlds.within[:, 0], worlds.within[:, 1])[0, 1]
        self.assertAlmostEqual(lag, 0.0, delta=.04)
        correlated = PedestrianModel(within_cv=.15, correlation=.6)
        ar = pedestrian_worlds(correlated, 20000, 8, seed=19).within
        self.assertTrue(np.all(np.exp(ar) > 0))
        for k in range(3):
            self.assertAlmostEqual(np.corrcoef(ar[:, k], ar[:, k + 1])[0, 1],
                                   .6, delta=.04)
        self.assertAlmostEqual(ar.std(), correlated.within_log_sigma, delta=.01)

    def test_zero_uncertainty_worlds_are_constant(self):
        worlds = pedestrian_worlds(PedestrianModel(), 30, 5, seed=1)
        np.testing.assert_array_equal(worlds.preferred, np.ones(30))
        np.testing.assert_array_equal(worlds.within, np.zeros((30, 5)))
        np.testing.assert_array_equal(worlds.acceleration, np.zeros((30, 5)))

    def test_analytic_phase_spread(self):
        base = first_arrival_uncertainty(2.0, WAVE, PedestrianModel())
        self.assertEqual(base["sigma_time_s"], 0.0)
        self.assertEqual(analytic_wait_gain(2.0, WAVE, PedestrianModel()), 1.0)
        between = first_arrival_uncertainty(2.0, WAVE,
                                            PedestrianModel(between_cv=.1))
        within = first_arrival_uncertainty(2.0, WAVE,
                                           PedestrianModel(within_cv=.1))
        accel = first_arrival_uncertainty(2.0, WAVE,
                                          PedestrianModel(acceleration_cv=.1))
        self.assertGreater(between["sigma_speed_mps"], within["sigma_speed_mps"])
        self.assertGreater(within["sigma_speed_mps"], accel["sigma_speed_mps"])
        self.assertGreater(accel["sigma_speed_mps"], 0)
        # Linear scaling at small CV.
        twice = first_arrival_uncertainty(2.0, WAVE,
                                          PedestrianModel(between_cv=.2))
        self.assertAlmostEqual(twice["sigma_time_s"] / between["sigma_time_s"],
                               2.0, delta=.02)
        mixed = first_arrival_uncertainty(2.0, WAVE, PedestrianModel(),
                                          signal_lag_sd=3.0)
        self.assertAlmostEqual(mixed["sigma_time_s"], 0.0, delta=.1)
        self.assertAlmostEqual(mixed["sigma_phase_s"], 3.0, delta=.1)
        with self.assertRaises(ValueError):
            first_arrival_uncertainty(0, WAVE, PedestrianModel())


class SolverTests(unittest.TestCase):
    def test_deterministic_grid_converges_to_original_policy(self):
        for pattern in ("independent", "wave", "synchronized"):
            m = replace(WAVE, pattern=pattern)
            exact = Policy(model=m)
            grid = StochasticPolicy(model=m, bins=4096)
            turn_exact = Policy(model=m, allow_wait=False)
            turn_grid = StochasticPolicy(model=m, allow_wait=False, bins=4096)
            self.assertAlmostEqual(grid.mean_s, exact.mean_s, delta=.08)
            self.assertAlmostEqual(turn_grid.mean_s, turn_exact.mean_s, delta=.12)
            self.assertLessEqual(grid.mean_s, turn_grid.mean_s + .05)

    def test_signal_noise_matches_existing_noisy_solver(self):
        for sd in (.5, 5.0):
            for allow in (True, False):
                p = Policy(model=WAVE, allow_wait=allow)
                old = _NoisyWave(p, sd, 4096).mean_s
                new = StochasticPolicy(model=WAVE, ped=PedestrianModel(),
                                       signal_lag_sd=sd, allow_wait=allow,
                                       bins=2048).mean_s
                self.assertAlmostEqual(new, old, delta=.08)

    def test_model_fields_integrate_with_policy(self):
        m = replace(WAVE, speed_cv=.10, block_speed_cv=.05,
                    pace_error_cv=.02, speed_corr=.30)
        policy = StochasticPolicy(model=m, bins=512)
        self.assertAlmostEqual(policy.ped.between_cv, .10)
        self.assertAlmostEqual(policy.ped.within_cv, .05)
        self.assertAlmostEqual(policy.ped.acceleration_cv, .02)
        self.assertAlmostEqual(policy.ped.correlation, .30)
        self.assertFalse(policy.ped.deterministic)
        grid = StochasticPolicy(model=replace(WAVE, speed_cv=.10), bins=512)
        self.assertAlmostEqual(grid.ped.between_cv, .10)

    def test_zero_noise_rollout_is_exact_original_engine(self):
        trip, n, seed = Trip(), 400, 31
        ped = PedestrianModel()
        worlds = pedestrian_worlds(ped, n, 14, seed)
        obs = signals(WAVE, n, seed)
        for allow in (True, False):
            p = Policy(trip, WAVE, allow_wait=allow)
            times, paths, waits = _rollout(p, n, obs)
            rule = DeterministicRule(p, observed_pace=True)
            result = stochastic_rollout(trip, WAVE, ped, worlds, obs, rule,
                                        allow_wait=allow)
            np.testing.assert_allclose(result["elapsed"], times, atol=1e-9)
            self.assertTrue(np.array_equal(result["path"], paths))
            np.testing.assert_allclose(result["voluntary"], waits, atol=1e-9)
        fixed = Policy(trip, WAVE).best_fixed()
        expected, _ = walk(WAVE, visits(trip, fixed.path), n, obs)
        result = stochastic_rollout(trip, WAVE, ped, worlds, obs, None,
                                    fixed_path=fixed.path)
        np.testing.assert_allclose(result["elapsed"], expected, atol=1e-9)

    def test_positive_uncertainty_rollout_matches_integrated_prediction(self):
        trip, n = Trip(), 16000
        for ped in (PedestrianModel(within_cv=.08),
                    PedestrianModel(acceleration_cv=.08),
                    PedestrianModel(within_cv=.08, correlation=.5)):
            worlds = pedestrian_worlds(ped, n, 14, seed=101)
            obs = signals(WAVE, n, 101)
            for allow in (True, False):
                policy = StochasticPolicy(trip, WAVE, ped, allow_wait=allow,
                                          bins=1024)
                result = stochastic_rollout(trip, WAVE, ped, worlds, obs, policy,
                                            allow_wait=allow)
                self.assertAlmostEqual(result["elapsed"].mean(),
                                       policy.mean_s,
                                       delta=4 * result["elapsed"].std() / sqrt(n) + .15)
                if not allow:
                    np.testing.assert_allclose(result["voluntary"], 0.0, atol=1e-9)

    def test_normal_midpoint_quadrature_weights_and_symmetry(self):
        z, w = normal_midpoint_quadrature(31)
        self.assertEqual(z.shape, (31,))
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)
        np.testing.assert_allclose(z, -z[::-1], atol=1e-12)

    def test_default_acceleration_quadrature_resolves_walk_boundary(self):
        # The resonant speed stresses the abrupt WALK-window jump in the
        # downstream cost.  A low-order Gaussian-Hermite rule biases the DP
        # mean by several seconds here; the default midpoint rule is converged.
        from statistics import NormalDist
        norm = NormalDist()
        model = replace(WAVE, speed=2.0423, lag=8.0)
        ped = PedestrianModel(acceleration_cv=.2)
        default = StochasticPolicy(Trip(), model, ped, bins=512)
        self.assertEqual(default.quadrature, 31)
        reference = StochasticPolicy(Trip(), model, ped, bins=512,
                                     quadrature=61)
        self.assertAlmostEqual(default.mean_s, reference.mean_s, delta=.25)
        # Gauss-Hermite nodes integrate the same expectation but converge
        # poorly across the discontinuity, so make sure the midpoint nodes
        # are what is being exercised.
        z, _ = normal_midpoint_quadrature(31)
        expected = np.array([norm.inv_cdf((i + .5) / 31) for i in range(31)])
        np.testing.assert_allclose(z, expected, atol=1e-12)

        trip = Trip(Corner(86, "Third", "NW"), Corner(82, "First", "SE"))
        ped = PedestrianModel(within_cv=.1, correlation=.4)
        worlds = pedestrian_worlds(ped, 20, 14, seed=55)
        obs = signals(WAVE, 20, 55)
        policy = StochasticPolicy(trip, WAVE, ped, bins=512)
        first = stochastic_rollout(trip, WAVE, ped, worlds, obs, policy)
        altered = pedestrian_worlds(ped, 20, 14, seed=55)
        altered.within[:, 3:] += 2.0
        altered.acceleration[:, 3:] += 3.0
        second = stochastic_rollout(trip, WAVE, ped, altered, obs, policy)
        # The first three edge choices happen before step-3 draws can be used.
        self.assertTrue(np.all([a[:3] == b[:3] for a, b in
                                zip(first["path"], second["path"])]))
        # Action values at a state are independent of any future draw array.
        phase = np.full(20, 20.0)
        pref = worlds.preferred
        a = policy.action_values(trip.start, phase, pref, np.zeros(20), False,
                                 start=True)
        self.assertEqual(len(a), 2)

    def test_trace_distinguishes_actual_estimated_and_intended(self):
        ped = PedestrianModel(between_cv=.1, within_cv=.05,
                              acceleration_cv=.15)
        trip = Trip()
        worlds = pedestrian_worlds(ped, 20, 14, seed=91)
        obs = signals(WAVE, 20, 91)
        policy = StochasticPolicy(trip, WAVE, ped, bins=512)
        result = stochastic_rollout(trip, WAVE, ped, worlds, obs, policy,
                                    record_trace=True)
        actual = result["actual_mps_by_step"]
        intended = result["intended_mps_by_step"]
        estimated = result["estimated_mps_by_step"]
        self.assertEqual(actual.shape, (20, 14))
        self.assertTrue(np.isfinite(actual).any())
        self.assertTrue(np.isfinite(estimated).any())
        self.assertTrue(np.isfinite(intended).any())
        # Imperfect execution creates states where actual and intended differ,
        # while estimated is the realized baseline speed of that block.
        valid = np.isfinite(actual) & np.isfinite(intended)
        self.assertTrue(np.any(np.abs(actual[valid] - intended[valid]) > 1e-6))

    def test_no_wait_policy_never_incurs_discretionary_wait(self):
        ped = PedestrianModel(within_cv=.05)
        worlds = pedestrian_worlds(ped, 3000, 14, seed=8)
        obs = signals(WAVE, 3000, 8)
        policy = StochasticPolicy(Trip(), WAVE, ped, allow_wait=False, bins=512)
        result = stochastic_rollout(Trip(), WAVE, ped, worlds, obs, policy,
                                    allow_wait=False)
        np.testing.assert_allclose(result["voluntary"], 0.0, atol=1e-9)


class ExperimentTests(unittest.TestCase):
    def test_deterministic_path_mean_matches_best_fixed(self):
        p = Policy(Trip(), WAVE)
        choice = p.best_fixed()
        self.assertAlmostEqual(deterministic_path_mean(p, Trip(), choice.path),
                               choice.mean_s, places=8)
        self.assertIn(choice.path, candidate_fixed_paths(Trip(), WAVE))

    def test_zero_uncertainty_comparison_preserves_paired_trials(self):
        expected = paired_trials(Trip(), WAVE, trials=1000, seed=44)
        actual = general_comparison(Trip(), WAVE, PedestrianModel(),
                                    trials=1000, seed=44)
        for col in ("fixed_s", "turn_s", "adaptive_s"):
            np.testing.assert_allclose(actual[col], expected[col], atol=1e-9)
        np.testing.assert_allclose(actual["wait_gain_s"],
                                   expected["wait_gain_s"], atol=1e-9)

    def test_between_only_exact_comparison_and_fixed_choice(self):
        ped = PedestrianModel(between_cv=.1)
        df, choice = between_only_comparison(Trip(), WAVE, ped, trials=2500,
                                             seed=2026, n_nodes=11)
        self.assertLessEqual(df.adaptive_s.mean(), df.turn_s.mean())
        self.assertLessEqual(df.turn_s.mean(), df.fixed_s.mean())
        self.assertGreater(df.mis_spec_s.mean(), 0)
        self.assertAlmostEqual(df.fixed_s.mean(), choice.mean_s, delta=4.0)

    def test_general_comparison_ordering_and_metrics(self):
        df = general_comparison(Trip(), WAVE, PedestrianModel(within_cv=.08),
                                trials=1600, seed=2027, bins=512)
        self.assertLessEqual(df.adaptive_s.mean(), df.turn_s.mean() + .5)
        self.assertLessEqual(df.turn_s.mean(), df.fixed_s.mean() + .5)
        self.assertGreater(df.mis_spec_s.mean(), -0.5)
        loss_prob = float((df.adaptive_s > df.fixed_s + 1e-9).mean())
        self.assertTrue(0 <= loss_prob <= 1)

    def test_autocorrelation_changes_results_reproducibly(self):
        p = PedestrianModel(within_cv=.1, correlation=.5)
        a = general_comparison(Trip(), WAVE, p, trials=600, seed=7, bins=512)
        b = general_comparison(Trip(), WAVE, p, trials=600, seed=7, bins=512)
        self.assertEqual(a.adaptive_s.iloc[0], b.adaptive_s.iloc[0])
        c = general_comparison(Trip(), WAVE, PedestrianModel(within_cv=.1),
                               trials=600, seed=7, bins=512)
        self.assertFalse(np.allclose(a.adaptive_s, c.adaptive_s))

    def test_resonance_fit_recovers_width(self):
        from statistics import NormalDist
        norm = NormalDist()
        center = 2.04
        speeds = np.linspace(1.7, 2.4, 141)
        for sigma in (.05, .2):
            y = .9 + 8.5 * np.array([norm.cdf((center - v) / sigma)
                                     for v in speeds])
            fit = fit_resonance(speeds, y, center=center)
            self.assertAlmostEqual(fit["sigma_mps"], sigma, delta=.08 * sigma + .005)
            self.assertAlmostEqual(fit["amplitude_s"], 8.5, delta=.4)
        ref_s = np.linspace(1.5, 2.6, 331)
        ref_y = .9 + 8.5 * np.array([norm.cdf((center - v) / .02)
                                     for v in ref_s])
        y = .9 + 8.5 * np.array([
            norm.cdf((center - v) / sqrt(.02 ** 2 + .2 ** 2)) for v in speeds])
        fit = fit_convolved_resonance(speeds, y, reference_speeds=ref_s,
                                      reference_wait_gain=ref_y, center=center,
                                      window=.5)
        self.assertAlmostEqual(fit["sigma_conv_mps"], .2, delta=.06)


if __name__ == "__main__":
    unittest.main()
