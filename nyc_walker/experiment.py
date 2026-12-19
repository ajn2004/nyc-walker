"""Paired route ranking, independent-phase reference and single-trial replay."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .grid import Trip
from .model import Model, Visit, advance, signals, visits, walk


class _IndependentMean:
    """Integrate each *visit* over one uniform cycle, including both crossings.

    A monotone path never returns to a junction. For independent offsets its
    phase at first sight is therefore uniform regardless of prior walk time.
    """
    def __init__(self, model: Model):
        self.model = model
        self.cache = {}

    def cost(self, visit: Visit) -> float:
        speed = self.model.speeds.get(visit.corner.junction, self.model.speed)
        axes = tuple(d in "NS" for d in visit.crossings)
        key = speed, bool(visit.approach), axes
        if key not in self.cache:
            m = self.model
            # Between signal boundaries the visit duration is affine in phase.
            # Split at every possible arrival at a WALK boundary and again
            # after crossing once. A wait pins departure to a signal boundary,
            # so it adds no further breakpoints. Integrate each linear piece
            # by its midpoint, excluding zero-probability endpoint cases.
            half = (m.block_m - m.crossing_m) / (2 * speed)
            approaches = [half / k for k in (*m.pace_bounds, 1)] if visit.approach else [0]
            cuts = {0.0, m.cycle}
            for d in approaches:
                for elapsed in (d, d + m.crossing_m / speed):
                    for boundary in (0.0, m.split):
                        cuts.add((boundary - elapsed) % m.cycle)
            edges = np.array(sorted(cuts))
            phases = (edges[1:] + edges[:-1]) / 2
            duration, _ = advance(m, visit, np.zeros_like(phases), lambda j, t: phases)
            self.cache[key] = float(duration @ np.diff(edges) / m.cycle)
        return self.cache[key]


@dataclass
class Study:
    trip: Trip
    model: Model
    trials: int
    seed: int
    ranking: pd.DataFrame

    @property
    def exhaustive(self) -> bool:
        return len(self.ranking) == self.trip.count

    def replay(self, path: str | None = None, trial: int = 1) -> pd.DataFrame:
        """Replay a 1-based trial. The sidewalk row describes the junction ahead."""
        if type(trial) is not int or not 1 <= trial <= self.trials:
            raise ValueError("Trial outside this experiment")
        if path is None:
            path = self.ranking.iloc[0].path
        sense = signals(self.model, trial, self.seed)
        trace = []
        walk(self.model, visits(self.trip, path), 1,
             lambda j, when: sense(j, when)[-1:], trace)
        return pd.DataFrame(trace)


def rank_routes(trip: Trip = Trip(), model: Model = Model(), *, trials: int = 1000,
                seed: int = 42, limit: int = 5000, route_seed: int = 0) -> Study:
    """Rank fixed paths by sample mean on identical seeded signal worlds.

    Only the candidate list is sampled when the grid is too large to enumerate.
    The independent reference integrates over phase at each new junction.
    """
    sense = signals(model, trials, seed)
    candidates = trip.paths(limit, route_seed)
    reference = _IndependentMean(model) if model.pattern == "independent" else None
    records = []
    for path in candidates:
        route = visits(trip, path)
        times, wait = walk(model, route, trials, sense)
        row = dict(path=path, mean_s=times.mean(), wait_s=wait.mean(),
                   p90_s=np.quantile(times, 0.9),
                   se_s=times.std(ddof=1) / np.sqrt(trials) if trials > 1 else np.nan,
                   double_crossings=sum(len(v.crossings) == 2 for v in route))
        if reference is not None:
            row["integrated_s"] = sum(reference.cost(v) for v in route)
        records.append(row)
    ranked = pd.DataFrame(records).sort_values(["mean_s", "path"], ignore_index=True)
    ranked.index = pd.RangeIndex(1, len(ranked) + 1, name="rank")
    return Study(trip, model, trials, seed, ranked)


def compare_paths(paths, trip: Trip = Trip(), model: Model = Model(), *,
                  trials: int = 5000, seed: int = 43) -> pd.DataFrame:
    """Fresh paired trials for preselected paths. Positive deltas favor the first."""
    if trials < 2:
        raise ValueError("Need two or more trials for paired standard errors")
    sense = signals(model, trials, seed)
    rows, baseline = [], None
    for path in paths:
        times, wait = walk(model, visits(trip, path), trials, sense)
        if baseline is None:
            baseline = times
        delta = times - baseline
        se = delta.std(ddof=1) / np.sqrt(trials)
        rows.append(dict(path=path, mean_s=times.mean(), wait_s=wait.mean(),
                         delta_s=delta.mean(), paired_se_s=se,
                         lower_s=delta.mean() - 1.96 * se, upper_s=delta.mean() + 1.96 * se))
    if not rows:
        raise ValueError("Select at least one path")
    return pd.DataFrame(rows)
