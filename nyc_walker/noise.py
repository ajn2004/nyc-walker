"""Noisy avenue waves. Integrate hidden per-block timing errors by circular convolution."""
from __future__ import annotations

from dataclasses import replace
from math import isfinite

import numpy as np
import pandas as pd

from ._phase import EPS
from .comparison import _prefer_second, _rollout
from .grid import Trip
from .model import Model, signals
from .policy import Policy


def _kernel(cycle, bins, lag_sd):
    """Fourier multipliers of the wrapped normal transition density."""
    omega = 2 * np.pi * np.fft.rfftfreq(bins, d=cycle / bins)
    return np.exp(-0.5 * (omega * np.asarray(lag_sd)[..., None])**2)


def _periodic(values, phase, cycle):
    """Interpolate a smoothed continuation between cell centers."""
    u = phase * (values.shape[-1] / cycle) - 0.5
    lo = np.floor(u).astype(int)
    w = u - lo
    n = values.shape[-1]
    return values[..., lo % n] * (1 - w) + values[..., (lo + 1) % n] * w


class _NoisyWave:
    """Solve at signal reveals. Inside an intersection use the exact local clock.

    Only a transition to a new signal is uncertain. The local recursion ends
    after at most two crossings. The graph supplies the trip and deterministic
    edges. With assume_perfect=True hold the clean-wave choices fixed instead
    of reoptimizing them. Neither walker sees unobserved errors.
    """

    def __init__(self, graph, lag_sd, bins, assume_perfect=False):
        self.graph = graph
        self.model = graph.model
        self.assume_perfect = assume_perfect
        self.means = {}
        self.smoothed = {}
        cycle = self.model.cycle
        grid = (np.arange(bins) + 0.5) * (cycle / bins)
        kernel = _kernel(cycle, bins, lag_sd)
        # Keep midpoint values only at corners that a sidewalk enters.
        entries = {e.target for edges in graph._edges.values() for e in edges if not e.crossing}
        for node in graph._choices:  # downstream first
            if node in entries:
                costs = self._value(node, grid, True)
                self.means[node] = costs.mean(axis=-1, keepdims=True)
                self.smoothed[node] = np.fft.irfft(np.fft.rfft(costs) * kernel, n=bins)
        start = self._value(graph.trip.start, grid, False)
        self.mean_s = np.broadcast_to(start.mean(axis=-1), np.shape(lag_sd))

    def _value(self, node, phase, halfway):
        if node == self.graph.trip.end:
            return np.full_like(phase, self.graph._half(node) if halfway else 0.)
        options = self.action_values(node, phase, halfway)
        if len(options) == 1:
            return options[0]
        if self.assume_perfect:
            # Choose using the clean-wave rule, score using the noisy clock.
            profiles = self.graph._choices[node]
            a, b = ((v.midpoint if halfway else v.curb).values(phase) for v in profiles)
            choose_b = _prefer_second(self.graph._edges[node], a, b)
            return np.where(choose_b, options[1], options[0])
        return np.minimum(*options)

    def action_values(self, node, phase, halfway):
        m = self.model
        edges = self.graph._edges[node]
        costs = []
        for i, e in enumerate(edges):
            # Pace is coupled to the intended next step, just as in Policy.
            approach = e.pace.values(phase) if halfway else 0.
            curb = m.phase(phase + approach) if halfway else phase
            if e.crossing:
                wait = m.wait(curb, e.direction)
                travel = m.crossing_m / m.speeds.get(node.junction, m.speed)
                end_phase = m.phase(curb + wait + travel)
                cost = approach + wait + travel + self._value(e.target, end_phase, False)
                if not self.graph.allow_wait and len(edges) == 2 and not edges[1 - i].crossing:
                    cost = np.where(wait > EPS, np.inf, cost)
            else:
                half = self.graph._half(e.target)
                if e.linked:
                    # E[V(next phase)] before the next offset has been revealed.
                    future = _periodic(self.smoothed[e.target], curb + half + e.shift, m.cycle)
                else:
                    mean = self.means[e.target]
                    future = np.broadcast_to(mean, (*mean.shape[:-1], phase.size))
                cost = approach + half + future
            costs.append(cost)
        return costs


def _validate(model, lag_sd, bins, *, numerical=True):
    if model.pattern != "wave":
        raise ValueError("Use Model(pattern='wave') for the noise experiment")
    if not isfinite(lag_sd) or lag_sd < 0:
        raise ValueError("Use a finite, nonnegative lag standard deviation")
    if type(bins) is not int or bins < 2:
        raise ValueError("bins must be an integer of at least two")
    if numerical and lag_sd and lag_sd < 2 * model.cycle / bins:
        raise ValueError("Increase bins to resolve this noise level (at least 2 cells per SD)")


def _means(graph, levels, bins, assume_perfect):
    # The leading dimension batches noise levels sharing the same local clock
    # arithmetic. Bound storage as grid size and the requested resolution grow.
    batch = max(1, min(12, 4_000_000 // (len(graph._edges) * bins)))
    result = np.full(len(levels), graph.mean_s)
    nonzero = np.flatnonzero(levels)
    for i in range(0, len(nonzero), batch):
        ids = nonzero[i:i + batch]
        result[ids] = _NoisyWave(graph, levels[ids], bins, assume_perfect).mean_s
    return result


def noise_sweep(speeds, lag_sds, trip=Trip(), model=Model(pattern="wave"), *,
                bins=4096, assume_perfect=False):
    """Compare waiting and taking the open sidewalk on the same noisy wave.

    lag_sds are standard deviations of adjacent-block phase errors in seconds.
    Both policies reoptimize unless assume_perfect holds both clean rules fixed.
    Zero uses the original continuous-phase solver. Positive noise is numerical.
    """
    levels = np.array(list(lag_sds), dtype=float)
    if not len(levels) or levels.ndim != 1:
        raise ValueError("Supply a nonempty sequence of lag standard deviations")
    speeds = tuple(speeds)
    if not speeds:
        raise ValueError("Supply at least one speed")
    for sd in levels:
        _validate(model, sd, bins)
    records = []
    for speed in speeds:
        m = replace(model, speed=float(speed))
        free = Policy(trip, m)
        turn = Policy(trip, m, allow_wait=False)
        adaptive_s = _means(free, levels, bins, assume_perfect)
        turn_s = _means(turn, levels, bins, assume_perfect)
        if assume_perfect:
            # At ten cycles all nonconstant Gaussian harmonics vanish to
            # machine precision. Evaluate the frozen rules on fresh phases.
            a = _NoisyWave(free, 10 * m.cycle, bins, True)
            b = _NoisyWave(turn, 10 * m.cycle, bins, True)
            independent = float(b.mean_s - a.mean_s)
        else:
            base = replace(m, pattern="independent")
            independent = Policy(trip, base, allow_wait=False).mean_s - Policy(trip, base).mean_s
        for sd, t, a in zip(levels, turn_s, adaptive_s):
            records.append(dict(speed=m.speed, lag_sd_s=sd, turn_s=t, adaptive_s=a,
                                wait_gain_s=t - a, independent_s=independent,
                                excess_s=t - a - independent, assume_perfect=assume_perfect))
    return pd.DataFrame(records)


def noise_trials(lag_sd, trip=Trip(), model=Model(pattern="wave"), *,
                 trials=10000, seed=2026, bins=4096, assume_perfect=False):
    """Forward simulations on common signal draws, revealing only the chosen approach."""
    _validate(model, lag_sd, bins, numerical=not assume_perfect)
    read = signals(model, trials, seed, lag_sd=lag_sd)
    results = []
    for allow in (True, False):
        graph = Policy(trip, model, allow_wait=allow)
        rule = None
        if lag_sd and not assume_perfect:
            rule = _NoisyWave(graph, lag_sd, bins).action_values
        results.append(_rollout(graph, trials, read, action_values=rule))
    (adaptive, paths, waits), (turn, _, _) = results
    return pd.DataFrame(dict(adaptive_s=adaptive, turn_s=turn, wait_gain_s=turn - adaptive,
                             voluntary_wait_s=waits, path=paths),
                        index=pd.RangeIndex(1, trials + 1, name="trial"))
