"""Corner graph and fixed, shortest-distance routes through the grid."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
from random import Random

AVENUES = ("Fifth", "Madison", "Park", "Lexington", "Third", "Second", "First", "York")
STREETS = range(60, 101)
Junction = tuple[int, str]
DIRECTIONS = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}


@dataclass(frozen=True)
class Corner:
    street: int
    avenue: str
    side: str

    def __post_init__(self):
        if type(self.street) is not int or self.street not in STREETS or self.avenue not in AVENUES:
            raise ValueError(f"Outside the grid: {self.street}, {self.avenue}")
        if self.side not in ("NW", "NE", "SW", "SE"):
            raise ValueError("Side must be NW, NE, SW or SE")

    @property
    def junction(self) -> Junction:
        return self.street, self.avenue

    @property
    def xy(self) -> tuple[int, int]:
        # West/south curbs are even. East/north curbs are odd.
        return (2 * AVENUES.index(self.avenue) + int("E" in self.side),
                2 * (self.street - STREETS.start) + int("N" in self.side))

    def step(self, direction: str) -> Corner:
        if direction not in DIRECTIONS:
            raise ValueError(f"Invalid step: {direction}")
        dx, dy = DIRECTIONS[direction]
        x, y = self.xy
        x, y = x + dx, y + dy
        if not (0 <= x < 2 * len(AVENUES) and 0 <= y < 2 * len(STREETS)):
            raise ValueError("Walk leaves grid")
        return Corner(STREETS[y // 2], AVENUES[x // 2], "SN"[y % 2] + "WE"[x % 2])


@dataclass(frozen=True)
class Trip:
    start: Corner = Corner(86, "Third", "NW")
    end: Corner = Corner(82, "First", "SE")

    @property
    def moves(self) -> tuple[str, str]:
        x, y = self.start.xy
        u, v = self.end.xy
        return (("E" if u >= x else "W") * abs(u - x),
                ("N" if v >= y else "S") * abs(v - y))

    @property
    def count(self) -> int:
        h, v = self.moves
        return comb(len(h) + len(v), len(h))

    def corners(self, path: str) -> list[Corner]:
        if sorted(path) != sorted("".join(self.moves)):
            raise ValueError("Route must be a monotone path between the selected corners")
        points = [self.start]
        for d in path:
            points.append(points[-1].step(d))
        return points

    def paths(self, limit: int = 5000, seed: int = 0) -> list[str]:
        """Enumerate every interleaving, or sample ranks plus both axis-first paths."""
        if type(limit) is not int or limit < 2:
            raise ValueError("Path limit must be at least two")
        h, v = self.moves
        n, k = len(h) + len(v), len(h)
        if self.count <= limit:
            def encode(positions):
                chars = list(v[:1] * n)
                if not v:
                    return h
                for i in positions:
                    chars[i] = h[0]
                return "".join(chars)
            return [encode(c) for c in combinations(range(n), k)]

        # Unrank combinations without materializing a potentially enormous pool.
        def unrank(rank):
            i, j = len(h), len(v)
            chars = []
            while i and j:
                first_h = comb(i + j - 1, i - 1)
                if rank < first_h:
                    chars.append(h[0])
                    i -= 1
                else:
                    chars.append(v[0])
                    rank -= first_h
                    j -= 1
            return "".join(chars) + h[:i] + v[:j]

        others = Random(seed).sample(range(1, self.count - 1), limit - 2)
        return [h + v, v + h, *(unrank(i) for i in others)]
