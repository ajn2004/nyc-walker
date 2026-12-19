"""Timing sweeps and a one-block prediction for a coordinated avenue."""
from dataclasses import replace
from itertools import product
from math import inf, nan

import pandas as pd

from .grid import Trip
from .model import Model
from .noise import noise_sweep


def _fast_distance(model):
    # First crossing, normal first half of the sidewalk, fastest second half.
    half = (model.block_m - model.crossing_m) / 2
    return model.crossing_m + half + half / model.pace_bounds[1]


def _shift(model, direction):
    if model.pattern != "wave" or direction not in ("N", "S"):
        raise ValueError("Choose N or S along a coordinated wave")
    return model.lag if direction == "S" else -model.lag


def walk_cutoff(model: Model, direction: str = "S", window: int = 0) -> float:
    """Base m/s to reach the next curb exactly at the end of an NS WALK.

    Start the first crossing at phase zero. Use the same base speed at both
    ends of the link. Window zero closes at split, window one a cycle later.
    The closing instant itself is red. Return infinity if the window has
    already closed when the walker starts.
    """
    if type(window) is not int or window < 0:
        raise ValueError("window must be a nonnegative integer")
    available = model.split + window * model.cycle - _shift(model, direction)
    return _fast_distance(model) / available if available > 0 else inf


def timing_sweep(blocks, cycles, speeds, trip=Trip(), model=Model(pattern="wave"),
                 *, lag_sds=(0.,), bins=4096, assume_perfect=False) -> pd.DataFrame:
    """Cross center spacings (m), signal periods (s), base speeds and lag SDs.

    Each row extends noise_sweep with the fastest one-block phase advance in
    cycles for the trip's avenue direction and the gain as a share of a cycle.
    The phase diagnostic assumes two adjacent junctions at the base speed
    and is undefined for trips that stay on one street.
    """
    blocks, cycles, speeds, lag_sds = map(tuple, (blocks, cycles, speeds, lag_sds))
    if not blocks or not cycles:
        raise ValueError("Supply at least one block length and signal period")
    streets = trip.start.street - trip.end.street
    direction = "S" if streets > 0 else "N"
    frames = []
    for block, cycle in product(blocks, cycles):
        m = replace(model, block_m=float(block), cycle=float(cycle))
        df = noise_sweep(speeds, lag_sds, trip, m, bins=bins, assume_perfect=assume_perfect)
        df.insert(0, "cycle_s", m.cycle)
        df.insert(0, "block_m", m.block_m)
        shift = _shift(m, direction) if streets else nan
        df["fast_cycles"] = (_fast_distance(m) / df.speed + shift) / m.cycle
        df["gain_cycles"] = df.wait_gain_s / m.cycle
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
