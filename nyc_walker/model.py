"""Vectorized walking times. No decision receives a map of signal schedules."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Callable, Mapping

import numpy as np

from .grid import AVENUES, STREETS, Corner, Junction, Trip

Array = np.ndarray
Sensor = Callable[[Junction, Array], Array]


@dataclass(frozen=True)
class Model:
    block_m: float = 80.0               # center to center, both axes
    crossing_m: float = 12.0
    speed: float = 1.4                  # m/s
    speeds: Mapping[Junction, float] = field(default_factory=dict)
    pace_bounds: tuple[float, float] = (0.85, 1.15)  # fractions of local speed
    cycle: float = 90.0
    ns_share: float = 0.5
    pattern: str = "independent"        # independent, wave, synchronized
    lag: float = 8.0                    # northbound wave delay per street, seconds
    speed_cv: float = 0.0               # between-walker preferred speed CV
    block_speed_cv: float = 0.0         # within-walker block speed CV
    pace_error_cv: float = 0.0          # midpoint acceleration execution error CV
    speed_corr: float = 0.0             # adjacent-block log-speed autocorrelation

    def __post_init__(self):
        lo, hi = self.pace_bounds
        values = (self.block_m, self.crossing_m, self.speed, lo, hi, self.cycle,
                  self.ns_share, self.lag, self.speed_cv, self.block_speed_cv,
                  self.pace_error_cv, self.speed_corr, *self.speeds.values())
        if not all(map(isfinite, values)):
            raise ValueError("Parameters must be finite")
        if not 0 < self.crossing_m < self.block_m or self.speed <= 0:
            raise ValueError("Require a positive speed and 0 < crossing_m < block_m")
        if not 0 < lo <= 1 <= hi:
            raise ValueError("Pace multipliers must bracket 1 and be positive")
        if self.cycle <= 0 or not 0 < self.ns_share < 1:
            raise ValueError("Cycle must be positive and WALK share strictly between 0 and 1")
        if self.pattern not in ("independent", "wave", "synchronized"):
            raise ValueError("Unknown signal pattern")
        if min(self.speed_cv, self.block_speed_cv, self.pace_error_cv) < 0:
            raise ValueError("Speed uncertainty coefficients must be nonnegative")
        if not -1 <= self.speed_corr <= 1:
            raise ValueError("speed_corr must lie in [-1, 1]")
        for (street, avenue), speed in self.speeds.items():
            Corner(street, avenue, "NW")
            if speed <= 0:
                raise ValueError("Local speeds must be positive")
        object.__setattr__(self, "speeds", MappingProxyType(dict(self.speeds)))

    @property
    def uncertain(self) -> bool:
        return bool(self.speed_cv or self.block_speed_cv or self.pace_error_cv)

    @property
    def split(self):
        return self.cycle * self.ns_share

    def phase(self, t: Array) -> Array:
        p = t % self.cycle
        # Avoid an entire red interval from round-off at a WALK boundary.
        p = np.where(p > self.cycle - 1e-9, 0.0, p)
        return np.where(np.abs(p - self.split) < 1e-9, self.split, p)

    def wait(self, p: Array, direction: str) -> Array:
        """Time to permission to start. A crossing already underway finishes."""
        if direction in ("N", "S"):
            return np.where(p < self.split, 0.0, self.cycle - p)
        return np.where(p < self.split, self.split - p, 0.0)

    def second_half(self, p: Array, nominal: float, next_crossing: str) -> Array:
        """Return seconds to the curb using only this newly observed phase.

        If normal pace would miss an earlier WALK, hurry. If waiting would
        be unavoidable, arrive as it opens or as slowly as the bounds allow.
        Keep normal pace for a turn, or if the normal arrival is already green.
        """
        lo, hi = self.pace_bounds
        if not next_crossing or (lo == 1 and hi == 1):
            return np.full_like(p, nominal, dtype=float)
        fast, slow = nominal / hi, nominal / lo
        fastest_start = fast + self.wait(self.phase(p + fast), next_crossing)
        regular_wait = self.wait(self.phase(p + nominal), next_crossing)
        # Compare the indices of the available WALK windows. A faster
        # arrival in the very same green window is no reason to hurry.
        origin = 0 if next_crossing in ("N", "S") else self.split
        offset = p - origin + 1e-9
        catch = (offset + fastest_start) // self.cycle < (offset + nominal + regular_wait) // self.cycle
        coast = np.minimum(slow, nominal + regular_wait)
        return np.where(catch, fast, coast)


@dataclass(frozen=True)
class Visit:
    corner: Corner
    approach: str          # one incoming sidewalk, or "" at the start
    crossings: str         # zero, one or two crossings at this intersection


def visits(trip: Trip, path: str) -> list[Visit]:
    points = trip.corners(path)
    start, approach, crossings = points[0], "", ""
    result = []
    for a, b, d in zip(points, points[1:], path):
        if a.junction == b.junction:
            crossings += d
        else:
            result.append(Visit(start, approach, crossings))
            start, approach, crossings = b, d, ""
    result.append(Visit(start, approach, crossings))
    return result


def signals(model: Model, trials: int, seed: int, *, lag_sd: float = 0.) -> Sensor:
    """Freeze paired worlds. A sensor returns only the selected local reading.

    For waves, lag_sd adds independent Gaussian errors to the phase lag
    between adjacent streets. The errors stay fixed within each trial.
    """
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    if not isfinite(lag_sd) or lag_sd < 0 or (lag_sd and model.pattern != "wave"):
        raise ValueError("lag_sd must be nonnegative and applies only to a wave")
    rng = np.random.default_rng(seed)
    rows = len(STREETS) if model.pattern == "independent" else 1
    cols = 1 if model.pattern == "synchronized" else len(AVENUES)
    offsets = rng.uniform(0, model.cycle, (trials, rows, cols))

    if lag_sd:
        # Freeze independent errors on successive northbound links. Uniform
        # starting phases keep the reverse transition law symmetric as well.
        rows = len(STREETS)
        increments = rng.normal(0., lag_sd, (trials, rows - 1, cols))
        clocks = np.empty((trials, rows, cols))
        clocks[:, :1] = offsets
        np.cumsum(increments, axis=1, out=clocks[:, 1:])
        np.subtract(offsets, clocks[:, 1:], out=clocks[:, 1:])
        offsets = clocks

    def observe(junction: Junction, when: Array, *, indices=slice(None)) -> Array:
        street, avenue = junction
        y, x = street - STREETS.start, AVENUES.index(avenue)
        origin = offsets[indices, y % rows, x % cols]
        delay = model.lag * y if model.pattern == "wave" else 0
        return model.phase(origin + when - delay)

    return observe


def advance(model: Model, visit: Visit, t: Array, observe: Sensor, trace=None):
    """Advance all trials through a committed approach and its local crossings."""
    node = visit.corner
    speed = model.speeds.get(node.junction, model.speed)
    half = (model.block_m - model.crossing_m) / 2
    reveal = t + (half / speed if visit.approach else 0.0)
    p = observe(node.junction, reveal)
    wait = np.zeros_like(t)
    if visit.approach:
        duration = model.second_half(p, half / speed, visit.crossings[:1])
        if trace is not None:
            trace.append(_event(model, node, "sidewalk", visit.approach, t, reveal,
                                p, speed, half / duration[0], wait, reveal + duration))
        t = reveal + duration
        p = model.phase(p + duration)
    for direction in visit.crossings:
        delay = model.wait(p, direction)
        finish = t + delay + model.crossing_m / speed
        if trace is not None:
            trace.append(_event(model, node, "crossing", direction, t, t, p,
                                speed, speed, delay, finish))
            node = node.step(direction)
        wait = wait + delay
        t = finish
        p = model.phase(p + delay + model.crossing_m / speed)
    return t, wait


def _event(model, node, kind, direction, start, seen, phase, speed, after, wait, finish):
    north = phase[0] < model.split
    return dict(street=node.street, avenue=node.avenue, side=node.side,
                kind=kind, direction=direction, start_s=start[0], observed_s=seen[0],
                walk="NS" if north else "EW",
                countdown_s=(model.split if north else model.cycle) - phase[0],
                base_mps=speed, actual_mps=after, wait_s=wait[0], finish_s=finish[0])


def walk(model: Model, route: list[Visit], trials: int, observe: Sensor, trace=None):
    elapsed, waiting = np.zeros(trials), np.zeros(trials)
    for visit in route:
        elapsed, delay = advance(model, visit, elapsed, observe, trace)
        waiting += delay
    return elapsed, waiting
