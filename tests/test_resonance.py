import unittest
from dataclasses import replace
from math import inf

import numpy as np
import pandas as pd

from nyc_walker import Corner, Model, Trip, noise_sweep, timing_sweep, walk_cutoff


WAVE = Model(pattern="wave")


class TimingTests(unittest.TestCase):
    def test_cutoff_at_the_curb(self):
        # Follow the actual walker after starting a crossing at phase zero.
        # The faster walker catches the intended WALK. At equality it is red.
        for direction, shift in [("S", 8.), ("N", -8.)]:
            for window in (0, 1):
                v = walk_cutoff(WAVE, direction, window)
                for speed in (v - .0001, v, v + .0001):
                    half = (WAVE.block_m - WAVE.crossing_m) / (2 * speed)
                    midpoint = np.array([WAVE.crossing_m / speed + half + shift])
                    duration = WAVE.second_half(WAVE.phase(midpoint), half, direction)
                    arrival = midpoint + duration
                    start = arrival + WAVE.wait(WAVE.phase(arrival), direction)
                    self.assertEqual(start.item() < window * WAVE.cycle + WAVE.split, speed > v)

    def test_wave_direction_and_pacing(self):
        steady = replace(WAVE, pace_bounds=(1, 1))
        self.assertAlmostEqual(walk_cutoff(steady), 80 / 37)
        self.assertAlmostEqual(walk_cutoff(WAVE), (12 + 34 + 34 / 1.15) / 37)
        self.assertAlmostEqual(walk_cutoff(WAVE, "N"), walk_cutoff(replace(WAVE, lag=-8)))
        self.assertEqual(walk_cutoff(replace(WAVE, lag=45)), inf)
        north = Trip(Trip().end, Trip().start)
        row = timing_sweep([80], [90], [walk_cutoff(WAVE, "N")], north).iloc[0]
        self.assertAlmostEqual(row.fast_cycles, .5)

    def test_cartesian_product_including_noise(self):
        result = timing_sweep(iter([60, 90]), [75, 105], iter([1.2, 1.6]),
                              lag_sds=iter([0, 2]), bins=512, assume_perfect=True)
        self.assertEqual(len(result), 16)
        self.assertFalse(result.duplicated(["block_m", "cycle_s", "speed", "lag_sd_s"]).any())
        ref = noise_sweep([1.2, 1.6], [0., 2.], model=replace(WAVE, block_m=90, cycle=105),
                          bins=512, assume_perfect=True)
        pd.testing.assert_frame_equal(result[ref.columns].tail(4).reset_index(drop=True), ref)

    def test_repeated_drop_and_independent_control(self):
        for block, cycle, window in [(80, 90, 0), (100, 60, 1), (130, 60, 2)]:
            star = walk_cutoff(replace(WAVE, block_m=block, cycle=cycle), window=window)
            pair = timing_sweep([block], [cycle], [star - .0001, star + .0001])
            self.assertGreater(pair.wait_gain_s[0] - pair.wait_gain_s[1], 3.)
            self.assertAlmostEqual(pair.independent_s[0], pair.independent_s[1], delta=.001)

    def test_east_only_control_has_no_avenue_wave(self):
        trip = Trip(Trip().start, Corner(86, "First", "NE"))
        result = timing_sweep([80], [90], [1., 2.], trip)
        self.assertTrue(result.fast_cycles.isna().all())
        np.testing.assert_allclose(result.wait_gain_s, 0.)

    def test_time_scaling_preserves_dimensionless_metrics(self):
        base = timing_sweep([80], [90], [2.], lag_sds=[0., 1.], bins=1024)
        slower = timing_sweep([80], [180], [1.], model=replace(WAVE, lag=16.),
                              lag_sds=[0., 2.], bins=1024)
        for name in ["fast_cycles", "gain_cycles"]:
            np.testing.assert_allclose(slower[name], base[name])
        for name in ["turn_s", "adaptive_s", "wait_gain_s"]:
            np.testing.assert_allclose(slower[name], 2 * base[name])

    def test_bad_parameters(self):
        for args in [(WAVE, "E"), (WAVE, "N", -1), (Model(), "S")]:
            with self.assertRaises(ValueError):
                walk_cutoff(*args)
        for args in [([], [90], [1.]), ([80], [], [1.]), ([10], [90], [1.])]:
            with self.assertRaises(ValueError):
                timing_sweep(*args)


if __name__ == "__main__":
    unittest.main()
