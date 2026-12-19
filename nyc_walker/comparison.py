"""Forward checks on common signal draws and phase-integrated speed sweeps."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ._phase import EPS
from .grid import Trip
from .model import Model, signals, visits, walk
from .policy import Policy


def _prefer_second(edges, a, b):
    # The constrained policy assigns the sidewalk cost to infeasible
    # crossings, so it must take the sidewalk on a tie.
    prefer_second = edges[0].crossing and not edges[1].crossing
    return (a > b + EPS) | ((np.abs(a - b) <= EPS) & prefer_second)


def _rollout(policy, trials, observe, *, action_values=None):
    """Simulate groups of walkers at a curb or at the preceding midpoint.

    At a midpoint the walker can predict the local phase at the curb exactly.
    Select the next edge and its prescribed approach pace as a pair. Only the
    pace changes midblock. Movement onto the next edge begins at the curb.
    """
    trip, m = policy.trip, policy.model
    elapsed = np.zeros(trials)
    voluntary = np.zeros(trials)
    length = sum(map(len, trip.moves))
    paths = np.empty((trials, length), dtype="S1")
    ids = np.arange(trials)
    phase = observe(trip.start.junction, elapsed, indices=ids)
    pending = {trip.start: [(ids, phase, False)]}

    # Reverse postorder is topological. Merge by arrival mode so that the
    # number of groups processed per node is independent of path count.
    for node in reversed(policy._choices):
        edges = policy._edges[node]
        if node not in pending:
            continue
        x, y = node.xy
        step = abs(x - trip.start.xy[0]) + abs(y - trip.start.xy[1])
        arrivals = pending.pop(node)
        for halfway in (False, True):
            groups = [(idx, p) for idx, p, approach in arrivals if approach == halfway]
            if not groups:
                continue
            indices, clock = (np.concatenate(parts) for parts in zip(*groups))
            if not edges:
                if halfway:
                    elapsed[indices] += policy._half(node)
                continue
            choices = policy._choices[node]
            pick = np.zeros(len(indices), dtype=int)
            if len(choices) == 2:
                if action_values is None:
                    costs = [v.midpoint if halfway else v.curb for v in choices]
                    a, b = (v.values(clock) for v in costs)
                else:
                    a, b = action_values(node, clock, halfway)
                pick = _prefer_second(edges, a, b)
            for i, edge in enumerate(edges):
                chosen = pick == i
                if not chosen.any():
                    continue
                group, p = indices[chosen], clock[chosen]
                paths[group, step] = edge.direction
                if halfway:
                    duration = m.second_half(p, policy._half(node),
                                             edge.direction if edge.crossing else "")
                    elapsed[group] += duration
                    p = m.phase(p + duration)
                if edge.crossing:
                    wait = m.wait(p, edge.direction)
                    if len(edges) == 2 and not edges[1 - i].crossing:
                        voluntary[group] += wait
                    duration = wait + m.crossing_m / m.speeds.get(node.junction, m.speed)
                    elapsed[group] += duration
                    next_phase = m.phase(p + duration)
                else:
                    elapsed[group] += policy._half(edge.target)
                    next_phase = observe(edge.target.junction, elapsed[group], indices=group)
                pending.setdefault(edge.target, []).append((group, next_phase, not edge.crossing))
    routes = paths.view(f"S{length}").ravel().astype(str) if length else np.full(trials, "")
    return elapsed, routes, voluntary


def paired_trials(trip: Trip = Trip(), model: Model = Model(), *, trials=10000, seed=2026):
    """Test all three policies on the same worlds, with no selection on this sample."""
    adaptive = Policy(trip, model)
    restricted = Policy(trip, model, allow_wait=False)
    fixed = adaptive.best_fixed()
    read = signals(model, trials, seed)
    fixed_s, _ = walk(model, visits(trip, fixed.path), trials, read)
    times, paths, waiting = _rollout(adaptive, trials, read)
    turn_s, _, _ = _rollout(restricted, trials, read)
    # Sensitivity check: a walker who treats each new light as independent,
    # even when the realized clocks are correlated. Reuse the same sensor.
    unlinked = times
    if model.pattern != "independent":
        naive = Policy(trip, replace(model, pattern="independent"))
        unlinked, _, _ = _rollout(naive, trials, read)
    return pd.DataFrame(dict(fixed_s=fixed_s, turn_s=turn_s, adaptive_s=times,
                             independent_policy_s=unlinked,
                             saved_s=fixed_s - times, wait_gain_s=turn_s - times,
                             voluntary_wait_s=waiting, path=paths),
                        index=pd.RangeIndex(1, trials + 1, name="trial"))


def speed_sweep(speeds, trip: Trip = Trip(), model: Model = Model()):
    """Reoptimize fixed and adaptive routes at every speed, keeping local overrides."""
    rows = []
    for speed in speeds:
        scenario = replace(model, speed=float(speed))
        policy = Policy(trip, scenario)
        fixed = policy.best_fixed()
        turn_s = Policy(trip, scenario, allow_wait=False).mean_s
        gain = fixed.mean_s - policy.mean_s
        rows.append(dict(speed=float(speed), fixed_path=fixed.path, fixed_s=fixed.mean_s,
                         turn_s=turn_s, adaptive_s=policy.mean_s, saved_s=gain,
                         saved_pct=100 * gain / fixed.mean_s if fixed.mean_s else 0.,
                         wait_gain_s=turn_s - policy.mean_s))
    return pd.DataFrame(rows)
