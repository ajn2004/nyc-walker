import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from nyc_walker import Corner, Model, Policy, Trip, noise_sweep, noise_trials, paired_trials
from nyc_walker.comparison import _rollout
from nyc_walker.model import signals, visits, walk
from nyc_walker.noise import _NoisyWave, _kernel

WAVE = Model(pattern="wave")


class ClockTests(unittest.TestCase):
    def test_lag_increments_are_independent_across_blocks_and_avenues(self):
        n = 10000
        read = signals(WAVE, n, 10, lag_sd=3.)
        zero = np.zeros(n)

        def error(street, avenue):
            a = read((street, avenue), zero)
            b = read((street + 1, avenue), zero)
            return (a - b - WAVE.lag + WAVE.cycle / 2) % WAVE.cycle - WAVE.cycle / 2

        draws = np.array([error(83, "Third"), error(84, "Third"), error(83, "Second")])
        np.testing.assert_allclose(draws.mean(axis=1), 0, atol=.1)
        np.testing.assert_allclose(draws.std(axis=1), 3, atol=.1)
        np.testing.assert_allclose(np.corrcoef(draws), np.eye(3), atol=.04)
        # A later read uses the same clock, even if only some walkers go there.
        ids = np.array([8, 7, 421])
        later = read((85, "Third"), np.full(3, 81.), indices=ids)
        np.testing.assert_allclose(later, WAVE.phase(read((85, "Third"), zero)[ids] + 81))

    def test_wrapped_normal_preserves_mean_and_attenuates_cosine(self):
        n = 1024
        x = 2 * np.pi * (np.arange(n) + .5) / n
        value = 7 + 3 * np.cos(2 * x)
        smoothed = np.fft.irfft(np.fft.rfft(value) * _kernel(90, n, 5))
        expected = 7 + 3 * np.exp(-.5 * (4 * np.pi * 5 / 90)**2) * np.cos(2 * x)
        np.testing.assert_allclose(smoothed, expected)

    def test_invalid_inputs(self):
        for value in (-2, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                noise_sweep([1.4], [value])
        with self.assertRaises(ValueError):
            noise_sweep([1.4], [4], model=Model())
        with self.assertRaises(ValueError):
            noise_sweep([1.4], [0.01], bins=64)
        with self.assertRaises(ValueError):
            signals(Model(pattern="synchronized"), 10, 0, lag_sd=1.)


class NoisyWaveTests(unittest.TestCase):
    def test_clean_wave_and_independent_limits(self):
        curves = noise_sweep([1.4], [0., 90.], bins=8192)
        for row, pattern in zip(curves.itertuples(), ("wave", "independent")):
            m = replace(WAVE, pattern=pattern)
            target = Policy(model=m, allow_wait=False).mean_s - Policy(model=m).mean_s
            self.assertAlmostEqual(row.wait_gain_s, target, delta=.015)
        expected = paired_trials(model=WAVE, trials=100, seed=18)
        actual = noise_trials(0., trials=100, seed=18)
        pd.testing.assert_frame_equal(expected[actual.columns], actual)

    def test_turn_restriction_and_fixed_path_replay(self):
        m = replace(WAVE, speeds={(85, "Third"): 1.2}, lag=-6., ns_share=.4)
        trip = Trip(Trip().end, Trip().start)
        read = signals(m, 16, 19, lag_sd=5)
        for allow in (True, False):
            graph = Policy(trip, m, allow_wait=allow)
            costs = _NoisyWave(graph, 5, 2048).action_values
            times, paths, waits = _rollout(graph, 16, read, action_values=costs)
            if not allow:
                np.testing.assert_allclose(waits, 0., atol=1e-8)
            for i, path in enumerate(paths):
                def sensor(j, t):
                    return read(j, t, indices=[i])
                expected, _ = walk(m, visits(trip, path), 1, sensor)
                self.assertAlmostEqual(times[i], expected.item())

    def test_noisy_solver_observes_only_the_committed_sidewalk(self):
        trip = Trip(Corner(86, "Third", "SE"), Corner(82, "First", "SE"))
        graph = Policy(trip, WAVE)
        rule = _NoisyWave(graph, 6, 1024)
        first = []
        for unseen in (0., 45.):
            seen = []

            def sensor(j, t, *, indices):
                seen.append((j, t.item()))
                return np.array([12. if j == trip.start.junction else unseen])

            _, paths, _ = _rollout(graph, 1, sensor, action_values=rule.action_values)
            first.append(paths[0][0])
            self.assertEqual(len(seen), 7)
            self.assertEqual(seen[1][0], trip.start.step(first[-1]).junction)
            self.assertAlmostEqual(seen[1][1], 34 / WAVE.speed)
        self.assertEqual(first[0], first[1])

    def test_reoptimization_dominates_and_mistimed_waiting_can_lose(self):
        args = ([1., 1.4, 2.], [1., 5., 20.])
        tuned = noise_sweep(*args)
        frozen = noise_sweep(*args, assume_perfect=True)
        self.assertTrue((tuned.wait_gain_s >= -1e-8).all())
        for col in ("adaptive_s", "turn_s"):
            self.assertTrue((tuned[col] <= frozen[col] + 1e-8).all())
        fast = frozen[(frozen.speed == 2.) & (frozen.lag_sd_s == 1.)]
        self.assertLess(fast.wait_gain_s.item(), -2.)

    def test_batched_estimates_agree_with_scalar_and_forward_trials(self):
        for frozen in (False, True):
            curve = noise_sweep([1.4], [3., 10.], assume_perfect=frozen)
            point = noise_sweep([1.4], [10.], assume_perfect=frozen).iloc[0]
            pd.testing.assert_series_equal(curve.iloc[1], point, check_names=False)
            sample = noise_trials(10., trials=5000, seed=713, assume_perfect=frozen)
            for col in ("adaptive_s", "turn_s", "wait_gain_s"):
                self.assertAlmostEqual(point[col], sample[col].mean(),
                                       delta=5 * sample[col].sem() + .03)

    def test_no_choice_and_zero_length_walk(self):
        for end in (Trip().start, Corner(82, "Third", "SW")):
            trip = Trip(Trip().start, end)
            result = noise_sweep([1.1], [0., 5., 40.], trip)
            np.testing.assert_allclose(result.wait_gain_s, 0.)
            sample = noise_trials(5., trip, trials=4)
            np.testing.assert_allclose(sample.wait_gain_s, 0.)


if __name__ == "__main__":
    unittest.main()
