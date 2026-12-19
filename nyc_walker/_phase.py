"""Piecewise affine time-to-go on a cyclic signal clock.

Within an interval a walk either takes a constant time or is pinned to a
future signal change (one second later in, one second less to wait). Left
endpoints are included so an arrival exactly at WALK is handled consistently.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

EPS = 1e-9


class Piece(NamedTuple):
    start: float
    intercept: float
    falls: bool = False

    def at(self, phase):
        return self.intercept - phase if self.falls else self.intercept


def _merge(parts):
    result = []
    for part in parts:
        if result and part.start - result[-1].start < EPS:
            result.pop()
        if (result and result[-1].falls == part.falls
                and abs(result[-1].intercept - part.intercept) < EPS):
            continue
        result.append(part)
    return tuple(result)


@dataclass(frozen=True)
class Profile:
    cycle: float
    pieces: tuple[Piece, ...]

    @classmethod
    def constant(cls, cycle, value):
        return cls(cycle, (Piece(0., value),))

    @classmethod
    def from_delays(cls, cycle, boundaries, evaluate):
        """Recover the two possible slopes between known transition boundaries."""
        cuts = [0.]
        for b in sorted(x % cycle for x in boundaries):
            if b > cuts[-1] + EPS and b < cycle - EPS:
                cuts.append(b)
        edges = np.array(cuts + [cycle])
        mid = (edges[1:] + edges[:-1]) / 2
        quarter = np.diff(edges) / 4
        a, b = evaluate(mid - quarter), evaluate(mid + quarter)
        falls = a - b > quarter
        intercepts = (a + b) / 2 + falls * mid
        return cls(cycle, _merge(Piece(x, float(c), bool(f))
                                 for x, c, f in zip(cuts, intercepts, falls)))

    def intervals(self):
        for i, piece in enumerate(self.pieces):
            right = self.pieces[i + 1].start if i + 1 < len(self.pieces) else self.cycle
            yield piece, right

    def piece(self, phase):
        # Caller has already reduced phase modulo the cycle.
        idx = bisect_right(self.pieces, phase + EPS, key=lambda p: p.start) - 1
        return self.pieces[idx]

    def at(self, phase):
        p = phase % self.cycle
        if p >= self.cycle - EPS:
            p = 0.
        return self.piece(p).at(p)

    def values(self, phases):
        """Vector lookup for replay, including exact boundaries after red waits."""
        phases = np.asarray(phases) % self.cycle
        phases = np.where(phases >= self.cycle - EPS, 0., phases)
        starts, intercepts, falls = np.asarray(self.pieces).T
        idx = np.searchsorted(starts, phases + EPS, side="right") - 1
        return intercepts[idx] - falls[idx] * phases

    def mean(self):
        return sum((r - p.start) * p.at((r + p.start) / 2)
                   for p, r in self.intervals()) / self.cycle

    def then(self, future, shift=0.):
        """Return d(p) + future(p + d(p) + shift), where d is this profile."""
        out = []
        for delay, end in self.intervals():
            d = delay.intercept
            if delay.falls:
                # A wait pins the arrival clock to a single point.
                out.append(Piece(delay.start, d + future.at(d + shift), True))
                continue
            # A constant duration translates all downstream knots, including
            # the wrap at zero. Each knot has at most one preimage per cycle.
            offset = d + shift
            cuts = [delay.start, end]
            for piece in future.pieces:
                x = (piece.start - offset) % self.cycle
                if delay.start + EPS < x < end - EPS:
                    cuts.append(x)
            cuts.sort()
            for a, b in zip(cuts, cuts[1:]):
                x = (a + b) / 2
                q = (x + offset) % self.cycle
                part = future.piece(q)
                cost = d + part.at(q)
                out.append(Piece(a, cost + x if part.falls else cost, part.falls))
        return Profile(self.cycle, _merge(out))

    def compare(self, other, low=0., high=None):
        """Yield intervals of constant ordering, splitting at interior ties."""
        high = self.cycle if high is None else high
        cuts = {low, high}
        for curve in (self, other):
            cuts.update(p.start for p in curve.pieces if low < p.start < high)
        cuts = sorted(cuts)
        for a, b in zip(cuts, cuts[1:]):
            if b - a <= EPS:
                continue
            f, g = self.piece((a + b) / 2), other.piece((a + b) / 2)
            if f.falls != g.falls:
                root = (f.intercept - g.intercept) / (f.falls - g.falls)
                if a + EPS < root < b - EPS:
                    yield a, root, f, g
                    a = root
            yield a, b, f, g

    def minimum(self, other):
        out = []
        for a, b, f, g in self.compare(other):
            x = (a + b) / 2
            winner = f if f.at(x) <= g.at(x) else g
            out.append(Piece(a, winner.intercept, winner.falls))
        return Profile(self.cycle, _merge(out))

    def fallback(self, alternative, boundaries, forbidden):
        """Use the alternative on intervals where this action is unavailable."""
        cuts = set(boundaries) | {self.cycle}
        for curve in self, alternative:
            cuts.update(p.start for p in curve.pieces)
        cuts = sorted(cuts)
        out = []
        for a, b in zip(cuts, cuts[1:]):
            if b - a > EPS:
                x = (a + b) / 2
                part = (alternative if forbidden(x) else self).piece(x)
                out.append(Piece(a, part.intercept, part.falls))
        return Profile(self.cycle, _merge(out))

    def dominates(self, other):
        """No slower at any phase, including either side of every jump."""
        for a, b, f, g in self.compare(other):
            if f.at(a) > g.at(a) + EPS or f.at(b) > g.at(b) + EPS:
                return False
        return True
