"""Finite-horizon Markov policy and a matched fixed-route baseline."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import pandas as pd

from ._phase import EPS, Profile
from .grid import Corner, Trip
from .model import Model


class _Value(NamedTuple):
    curb: Profile
    midpoint: Profile

    def dominates(self, other):
        return (self.curb.dominates(other.curb) and
                self.midpoint.dominates(other.midpoint))


class _Action(NamedTuple):
    direction: str
    target: Corner
    crossing: bool
    linked: bool
    delay: Profile
    pace: Profile
    shift: float

    def extend(self, tail: _Value) -> _Value:
        if self.crossing:
            curb = self.delay.then(tail.curb)
        elif self.linked:
            curb = self.delay.then(tail.midpoint, self.shift)
        else:
            # Independent clock at the next reveal. Monotonicity guarantees
            # that this clock has never been seen on the trip.
            curb = Profile.constant(self.delay.cycle, self.delay.mean() + tail.midpoint.mean())
        return _Value(curb, self.pace.then(curb))


@dataclass(frozen=True)
class FixedRoute:
    path: str
    mean_s: float


class Policy:
    """Backward induction on (corner, local phase, curb or approach midpoint).

    A transition through a fresh clock integrates over its phase. Linked
    transitions use the model's phase law, never a realized future reading.
    The only pace choices are those of the original fixed-route walker.
    """

    def __init__(self, trip: Trip = Trip(), model: Model = Model(), *, allow_wait=True):
        self.allow_wait = allow_wait
        self.trip = trip
        self.model = model
        self._edges = {}
        self._choices = {}
        self._values = {}
        self._solve(trip.start)

    def _half(self, corner):
        m = self.model
        return (m.block_m - m.crossing_m) / (2 * m.speeds.get(corner.junction, m.speed))

    def _action(self, node, direction):
        target = node.step(direction)
        m = self.model
        crossing = node.junction == target.junction
        half = self._half(node)
        if crossing:
            travel = m.crossing_m / m.speeds.get(node.junction, m.speed)
            delay = Profile.from_delays(m.cycle, [m.split], lambda p: m.wait(p, direction) + travel)
            cuts = [boundary - half / k for k in (*m.pace_bounds, 1)
                    for boundary in (0., m.split)]
            pace = Profile.from_delays(m.cycle, cuts, lambda p: m.second_half(p, half, direction))
        else:
            delay = Profile.constant(m.cycle, self._half(target))
            pace = Profile.constant(m.cycle, half)
        linked = (crossing or m.pattern == "synchronized" or
                  (m.pattern == "wave" and node.avenue == target.avenue))
        shift = -m.lag * (target.street - node.street) if m.pattern == "wave" else 0.
        return _Action(direction, target, crossing, linked, delay, pace, shift)

    def _solve(self, node):
        if node in self._values:
            return self._values[node]
        x, y = node.xy
        u, v = self.trip.end.xy
        directions = []
        if x != u:
            directions.append("E" if u > x else "W")
        if y != v:
            directions.append("N" if v > y else "S")
        edges = tuple(self._action(node, d) for d in directions)
        self._edges[node] = edges
        choices = tuple(edge.extend(self._solve(edge.target)) for edge in edges)
        if not self.allow_wait and len(edges) == 2 and edges[0].crossing != edges[1].crossing:
            i = 0 if edges[0].crossing else 1
            cross, turn = choices[i], choices[1 - i]
            # Award a red crossing exactly the sidewalk cost, then resolve
            # ties in favor of the sidewalk. At the midpoint a change of pace
            # can still line up with WALK, avoiding a standing wait entirely.
            edge = edges[i]
            travel = self.model.crossing_m / self.model.speeds.get(node.junction, self.model.speed)
            approach = edge.pace.then(edge.delay)
            knots = [p.start for c in (edge.pace, approach) for p in c.pieces]
            curb = cross.curb.fallback(turn.curb, [self.model.split],
                                       lambda p: edge.delay.at(p) > travel + EPS)
            mid = cross.midpoint.fallback(turn.midpoint, knots,
                                          lambda p: approach.at(p) > edge.pace.at(p) + travel + EPS)
            choices = list(choices)
            choices[i] = _Value(curb, mid)
        self._choices[node] = choices
        if not choices:
            value = _Value(Profile.constant(self.model.cycle, 0),
                           Profile.constant(self.model.cycle, self._half(node)))
        elif len(choices) == 1:
            value = choices[0]
        else:
            a, b = choices
            value = _Value(a.curb.minimum(b.curb), a.midpoint.minimum(b.midpoint))
        self._values[node] = value
        return value

    @property
    def mean_s(self):
        """Optimal expected elapsed seconds, starting at a uniform departure phase."""
        return self._values[self.trip.start].curb.mean()

    def best_fixed(self) -> FixedRoute:
        """Minimize expected time with every turn chosen before departure.

        A single minimum-mean suffix suffices after an independent reset. Keep
        nondominated alternatives inside a correlated stretch, since different
        prefixes can deliver different phases. A synchronized grid is one stretch.
        """
        @lru_cache(None)
        def suffixes(node):
            if node == self.trip.end:
                return [("", self._values[node])]
            result = []
            for edge in self._edges[node]:
                tails = suffixes(edge.target)
                if not edge.linked:
                    tails = [min(tails, key=lambda item: round(item[1].midpoint.mean(), 9))]
                for path, value in tails:
                    candidate = edge.extend(value)
                    # Either a crossing or a sidewalk can enter this corner.
                    # Drop a suffix only if one fixed alternative covers both
                    # entry modes at every phase. A pointwise minimum here
                    # would incorrectly give the fixed walker adaptive turns.
                    if any(old.dominates(candidate) for _, old in result):
                        continue
                    result = [(s, old) for s, old in result if not candidate.dominates(old)]
                    result.append((edge.direction + path, candidate))
            return result

        paths = suffixes(self.trip.start)
        path, value = min(paths, key=lambda item: round(item[1].curb.mean(), 9))
        suffixes.cache_clear()
        return FixedRoute(path, value.curb.mean())

    def action_costs(self, node: Corner, phase: float, *, midpoint=False):
        """Remaining seconds by direction. Phase zero begins the N/S WALK."""
        if node not in self._edges or not np.isfinite(phase):
            raise ValueError("Expected a reachable corner and a finite phase")
        costs = {}
        edges = self._edges[node]
        for i, (edge, value) in enumerate(zip(edges, self._choices[node])):
            if (not self.allow_wait and edge.crossing and len(edges) == 2
                    and not edges[1 - i].crossing):
                arrival = phase + (edge.pace.at(phase) if midpoint else 0.)
                if self.model.wait(self.model.phase(arrival), edge.direction) > EPS:
                    continue
            costs[edge.direction] = (value.midpoint if midpoint else value.curb).at(phase)
        return costs

    def decide(self, node: Corner, walk: str, countdown: float, *, midpoint=False):
        """Choose a direction given the local WALK axis and seconds left on it.

        Return None at the destination. A tie favors continuing on a sidewalk.
        """
        m = self.model
        if walk not in ("NS", "EW"):
            raise ValueError("WALK must be NS or EW")
        if not 0 < countdown <= (m.split if walk == "NS" else m.cycle - m.split):
            raise ValueError("Countdown outside the current WALK interval")
        phase = (m.split if walk == "NS" else m.cycle) - countdown
        costs = self.action_costs(node, phase, midpoint=midpoint)
        if not costs:
            return None
        best = min(costs.values())
        tied = [e for e in self._edges[node] if costs.get(e.direction, np.inf) <= best + EPS]
        return min(tied, key=lambda edge: edge.crossing).direction

    def wait_intervals(self) -> pd.DataFrame:
        """Every red-crossing vs open-sidewalk choice, indexed by residual red.

        Positive lengths describe strict preferences or indifference throughout
        each open interval. Use action_costs at an exact switch or signal change.
        """
        if not self.allow_wait:
            raise ValueError("Use the unrestricted policy to measure wait thresholds")
        rows = []
        for node, edges in self._edges.items():
            if len(edges) != 2 or edges[0].crossing == edges[1].crossing:
                continue
            i = 0 if edges[0].crossing else 1
            cross, sidewalk = edges[i], edges[1 - i]
            lo, hi = ((0., self.model.split) if cross.direction in "EW"
                      else (self.model.split, self.model.cycle))
            a, b = self._choices[node][i].curb, self._choices[node][1 - i].curb
            for left, right, f, g in reversed(list(a.compare(b, lo, hi))):
                mid = (left + right) / 2
                delta = f.at(mid) - g.at(mid)
                move = "tie" if abs(delta) <= EPS else "wait" if delta < 0 else "turn"
                if rows and rows[-1]["corner"] == node and rows[-1]["action"] == move:
                    rows[-1]["to_s"] = hi - left
                else:
                    rows.append(dict(corner=node, cross=cross.direction, sidewalk=sidewalk.direction,
                                     from_s=hi - right, to_s=hi - left, action=move))
        return pd.DataFrame(rows, columns=["corner", "cross", "sidewalk", "from_s", "to_s", "action"])
