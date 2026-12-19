"""Paired comparisons, sweeps and resonance measurements for Milestone 5."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import erf, exp, isfinite, log, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

from ._phase import EPS
from .comparison import _rollout, paired_trials, speed_sweep
from .grid import Trip
from .model import Model, signals
from .noise import _NoisyWave, noise_sweep, noise_trials
from .pedestrian import (PedestrianModel, PedestrianWorlds, first_arrival_uncertainty,
                         gauss_hermite, local_base_speed, pedestrian_worlds,
                         preferred_nodes, scaled_model)
from .policy import Policy
from .stochastic import (DeterministicRule, StochasticPolicy, _graph,
                         _second_half_vec, stochastic_rollout)


@dataclass(frozen=True)
class FixedChoice:
    path: str
    mean_s: float


def deterministic_path_mean(policy: Policy, trip: Trip, path: str) -> float:
    """Exact expected duration of a fixed route under a deterministic Policy.

    Uses the piecewise-affine profile machinery in :class:`Policy`.  This is
    the clean zero-uncertainty expectation, integrated over a uniform
    departure phase at fresh clocks.
    """
    corners = trip.corners(path)
    value = policy._values[trip.end]
    for node, direction in reversed(list(zip(corners[:-1], path))):
        edge = next(e for e in policy._edges[node] if e.direction == direction)
        value = edge.extend(value)
    return float(value.curb.mean())


def candidate_fixed_paths(trip: Trip = Trip(), model: Model = Model(),
                          ped: PedestrianModel = PedestrianModel(), *,
                          n_nodes: int = 9) -> list[str]:
    """Union of deterministic optima over speed factors and signal patterns."""
    paths = []
    if ped.between_cv:
        factors, _ = preferred_nodes(ped, n_nodes)
    else:
        factors = np.array([1.0])
    patterns = [model.pattern]
    if model.pattern != "independent":
        patterns.append("independent")
    for factor in factors:
        scaled = scaled_model(model, float(factor))
        for pat in patterns:
            scenario = replace(scaled, pattern=pat)
            path = Policy(trip, scenario).best_fixed().path
            if path not in paths:
                paths.append(path)
    # Include a few deterministic speed extremes as a safeguard when within
    # or acceleration uncertainty is present without between-walker spread.
    for factor in (0.85, 1.15):
        scaled = scaled_model(model, factor)
        path = Policy(trip, scaled).best_fixed().path
        if path not in paths:
            paths.append(path)
    return paths


class EnsembleRule:
    """Exact deterministic policies indexed by discrete preferred speed."""

    def __init__(self, trip: Trip, model: Model, nodes, *, allow_wait: bool = True):
        self.trip = trip
        self.model = model
        self.nodes = np.asarray(nodes, dtype=float)
        self.log_nodes = np.log(self.nodes)
        self.policies = [Policy(trip, scaled_model(model, float(p)),
                                allow_wait=allow_wait) for p in self.nodes]
        self.allow_wait = allow_wait
        self.observed_pace = True

    def action_values(self, node, phase, preferred, u_state, halfway, *, start=False):
        phase = np.asarray(phase, dtype=float).reshape(-1)
        preferred = np.asarray(preferred, dtype=float).reshape(-1)
        first = self.policies[0]
        choices = first._choices[node]
        if not choices:
            return []
        costs = [np.empty(phase.size) for _ in choices]
        logp = np.log(np.maximum(preferred, 1e-12))
        bins = np.argmin(np.abs(logp[:, None] - self.log_nodes[None, :]), axis=1)
        for b in np.unique(bins):
            mask = bins == b
            p = self.policies[int(b)]
            ch = p._choices[node]
            for i, value in enumerate(ch):
                prof = value.midpoint if halfway else value.curb
                costs[i][mask] = prof.values(phase[mask] % self.model.cycle)
        return costs


def quantized_worlds(ped: PedestrianModel, trials: int, steps: int, seed: int,
                     nodes) -> PedestrianWorlds:
    """Replace the continuous preferred draw by a quantile-grid node.

    Within-walker and execution draws stay unchanged, so policies share the
    same common random numbers.  The quantile grid is an unbiased discretised
    approximation to the between-walker distribution; convergence is checked
    by changing its size.
    """
    worlds = pedestrian_worlds(ped, trials, steps, seed)
    nodes = np.asarray(nodes, dtype=float)
    if len(nodes) == 1 or ped.between_cv == 0:
        return worlds
    norm = NormalDist()
    sigma = ped.between_log_sigma
    mu = -0.5 * sigma * sigma
    # Map each continuous log draw to the nearest quantile-stratum midpoint.
    z = (worlds.preferred_log - mu) / sigma
    cdf = np.array([norm.cdf(float(v)) for v in z])
    idx = np.clip((cdf * len(nodes)).astype(int), 0, len(nodes) - 1)
    preferred = nodes[idx].copy()
    preferred_log = np.log(preferred)
    return PedestrianWorlds(trials, steps, preferred, worlds.within,
                            worlds.acceleration, preferred_log)


def _observe(model, trials, seed, lag_sd=0.0):
    return signals(model, trials, seed, lag_sd=lag_sd)


def select_fixed_path(trip: Trip, model: Model, ped: PedestrianModel, *,
                      seed: int, trials: int = 6000,
                      signal_lag_sd: float = 0.0,
                      candidates=None,
                      preferred_grid_nodes=None,
                      pace_policy=None) -> FixedChoice:
    """Choose one route before departure for the stochastic world.

    For between-only deterministic policies the expected route time is
    computed from the exact piecewise-affine profiles.  Otherwise candidates
    are replayed on an independent selection seed so selection does not
    contaminate the reported paired confidence intervals.
    """
    if candidates is None:
        candidates = candidate_fixed_paths(trip, model, ped)
    if ped.deterministic and signal_lag_sd == 0:
        p = Policy(trip, model)
        best = min(candidates, key=lambda path: deterministic_path_mean(p, trip, path))
        return FixedChoice(best, deterministic_path_mean(p, trip, best))
    if preferred_grid_nodes is not None and ped.within_cv == 0 and ped.acceleration_cv == 0 and signal_lag_sd == 0:
        nodes = np.asarray(preferred_grid_nodes, dtype=float)
        policies = [Policy(trip, scaled_model(model, float(p))) for p in nodes]
        def mean_for(path):
            return float(np.mean([deterministic_path_mean(pol, trip, path)
                                  for pol in policies]))
        best = min(candidates, key=mean_for)
        return FixedChoice(best, mean_for(best))
    worlds = pedestrian_worlds(ped, trials, sum(map(len, trip.moves)), seed)
    obs = signals(model, trials, seed, lag_sd=signal_lag_sd)
    best_path, best_mean = None, np.inf
    if pace_policy is None and ped.acceleration_cv > 0:
        pace_policy = StochasticPolicy(trip, model, ped, allow_wait=True,
                                       signal_lag_sd=signal_lag_sd, bins=512)
    for path in candidates:
        result = stochastic_rollout(trip, model, ped, worlds, obs, None,
                                    fixed_path=path, pace_policy=pace_policy)
        mean = float(result["elapsed"].mean())
        if mean < best_mean:
            best_path, best_mean = path, mean
    return FixedChoice(best_path, best_mean)


def _metrics(df: pd.DataFrame) -> dict:
    n = len(df)
    def ci(diff):
        se = float(np.std(diff, ddof=1) / sqrt(n)) if n > 1 else float("nan")
        return se, 1.96 * se
    row = {}
    for name, col in [("fixed", "fixed_s"), ("turn", "turn_s"),
                      ("adaptive", "adaptive_s"), ("deterministic", "deterministic_s")]:
        x = df[col].to_numpy()
        row[f"{name}_mean_s"] = float(x.mean())
        row[f"{name}_median_s"] = float(np.median(x))
        row[f"{name}_p90_s"] = float(np.quantile(x, 0.9))
    for name, col in [("saved", "saved_s"), ("wait_gain", "wait_gain_s"),
                      ("mis_spec", "mis_spec_s"), ("turn_saved", "turn_saved_s"),
                      ("mis_wait_gain", "mis_wait_gain_s")]:
        diff = df[col].to_numpy()
        se, half = ci(diff)
        row[f"{name}_mean_s"] = float(diff.mean())
        row[f"{name}_se_s"] = se
        row[f"{name}_lower_s"] = float(diff.mean() - half)
        row[f"{name}_upper_s"] = float(diff.mean() + half)
    row["loss_prob"] = float(np.mean(df["adaptive_s"] > df["fixed_s"] + EPS))
    row["wait_loss_prob"] = float(np.mean(df["adaptive_s"] > df["turn_s"] + EPS))
    row["n_trials"] = n
    return row


def general_comparison(trip: Trip = Trip(), model: Model = Model(),
                       ped: PedestrianModel = PedestrianModel(), *,
                       trials: int = 20000, seed: int = 2026,
                       signal_lag_sd: float = 0.0, bins: int = 1024,
                       p_bins=None, u_bins=None, fixed_path: str | None = None,
                       fixed_candidates=None, selection_trials: int = 6000) -> pd.DataFrame:
    """Paired adaptive, turn-only, fixed and deterministic-assumption walks.

    All policies see exactly the same pedestrian speed draws and frozen
    signals.  The fixed route is selected on an independent seed.
    """
    steps = sum(map(len, trip.moves))
    if ped.deterministic and signal_lag_sd == 0:
        # Exact original engine for the deterministic limit.
        return _general_comparison_zero(trip, model, trials, seed, fixed_path,
                                        fixed_candidates, selection_trials)
    adaptive_rule = StochasticPolicy(trip, model, ped, allow_wait=True,
                                     signal_lag_sd=signal_lag_sd, bins=bins,
                                     p_bins=p_bins, u_bins=u_bins)
    if fixed_path is None:
        choice = select_fixed_path(trip, model, ped, seed=seed + 900_001,
                                   trials=selection_trials,
                                   signal_lag_sd=signal_lag_sd,
                                   candidates=fixed_candidates,
                                   pace_policy=adaptive_rule)
        fixed_path = choice.path
    worlds = pedestrian_worlds(ped, trials, steps, seed)
    obs = signals(model, trials, seed, lag_sd=signal_lag_sd)
    turn_rule = StochasticPolicy(trip, model, ped, allow_wait=False,
                                 signal_lag_sd=signal_lag_sd, bins=bins,
                                 p_bins=p_bins, u_bins=u_bins)
    naive_rule = DeterministicRule(Policy(trip, model))
    fixed = stochastic_rollout(trip, model, ped, worlds, obs, None,
                               fixed_path=fixed_path,
                               pace_policy=adaptive_rule)
    adaptive = stochastic_rollout(trip, model, ped, worlds, obs, adaptive_rule)
    turn = stochastic_rollout(trip, model, ped, worlds, obs, turn_rule,
                              allow_wait=False)
    naive = stochastic_rollout(trip, model, ped, worlds, obs, naive_rule)
    return _comparison_frame(adaptive, turn, fixed, naive, fixed_path)


def _comparison_frame(adaptive, turn, fixed, naive, fixed_path):
    n = adaptive["elapsed"].size
    frame = pd.DataFrame({
        "fixed_s": fixed["elapsed"],
        "turn_s": turn["elapsed"],
        "adaptive_s": adaptive["elapsed"],
        "deterministic_s": naive["elapsed"],
        "fixed_path": np.full(n, fixed_path),
        "adaptive_path": adaptive["path"],
        "turn_path": turn["path"],
        "deterministic_path": naive["path"],
        "voluntary_wait_s": adaptive["voluntary"],
    }, index=pd.RangeIndex(1, n + 1, name="trial"))
    frame["saved_s"] = frame.fixed_s - frame.adaptive_s
    frame["wait_gain_s"] = frame.turn_s - frame.adaptive_s
    frame["mis_spec_s"] = frame.deterministic_s - frame.adaptive_s
    frame["turn_saved_s"] = frame.fixed_s - frame.turn_s
    frame["mis_wait_gain_s"] = frame.deterministic_s - frame.turn_s
    return frame


def _general_comparison_zero(trip, model, trials, seed, fixed_path,
                             fixed_candidates, selection_trials):
    if fixed_path is None:
        if fixed_candidates is None:
            fixed_candidates = candidate_fixed_paths(trip, model)
        p = Policy(trip, model)
        fixed_path = min(fixed_candidates,
                         key=lambda path: deterministic_path_mean(p, trip, path))
    # Exact original paired_trials plus deterministic naive policy.  In the
    # zero-uncertainty limit the optimal and turn policies are the original
    # exact solver, and the deterministic-assumption policy coincides with
    # them.  Call the original engine directly to preserve exact values.
    df = paired_trials(trip, model, trials=trials, seed=seed)
    # paired_trials may select its own fixed route; recompute if a specific
    # path was requested.
    if fixed_path != Policy(trip, model).best_fixed().path:
        read = signals(model, trials, seed)
        from .model import visits, walk
        fixed_s, _ = walk(model, visits(trip, fixed_path), trials, read)
        df["fixed_s"] = fixed_s
        df["saved_s"] = df.fixed_s - df.adaptive_s
    out = pd.DataFrame({
        "fixed_s": df.fixed_s,
        "turn_s": df.turn_s,
        "adaptive_s": df.adaptive_s,
        "deterministic_s": df.adaptive_s,
        "fixed_path": np.full(trials, fixed_path),
        "adaptive_path": df.path,
        "turn_path": df.path,
        "deterministic_path": df.path,
        "voluntary_wait_s": df.voluntary_wait_s,
    }, index=df.index)
    out["saved_s"] = out.fixed_s - out.adaptive_s
    out["wait_gain_s"] = out.turn_s - out.adaptive_s
    out["mis_spec_s"] = out.deterministic_s - out.adaptive_s
    out["turn_saved_s"] = out.fixed_s - out.turn_s
    out["mis_wait_gain_s"] = out.deterministic_s - out.turn_s
    return out


def between_only_comparison(trip: Trip = Trip(), model: Model = Model(),
                            ped: PedestrianModel = PedestrianModel(), *,
                            trials: int = 20000, seed: int = 2026,
                            n_nodes: int = 21,
                            fixed_candidates=None) -> tuple[pd.DataFrame, FixedChoice]:
    """Exact deterministic policies across a quantile grid of preferred speeds.

    This is both faster and more accurate than a phase grid when the only
    uncertainty is between-walker preferred speed (within and execution CVs
    and signal timing noise are zero).
    """
    if ped.within_cv or ped.acceleration_cv:
        raise ValueError("between_only_comparison requires zero within/accel CV")
    nodes, _ = preferred_nodes(ped, n_nodes)
    if fixed_candidates is None:
        fixed_candidates = candidate_fixed_paths(trip, model, ped)
    choice = select_fixed_path(trip, model, ped, seed=seed + 900_001,
                               candidates=fixed_candidates,
                               preferred_grid_nodes=nodes)
    steps = sum(map(len, trip.moves))
    worlds = quantized_worlds(ped, trials, steps, seed, nodes)
    obs = signals(model, trials, seed)
    adaptive_rule = EnsembleRule(trip, model, nodes, allow_wait=True)
    turn_rule = EnsembleRule(trip, model, nodes, allow_wait=False)
    naive_rule = DeterministicRule(Policy(trip, model))
    fixed = stochastic_rollout(trip, model, ped, worlds, obs, None,
                               fixed_path=choice.path)
    adaptive = stochastic_rollout(trip, model, ped, worlds, obs, adaptive_rule)
    turn = stochastic_rollout(trip, model, ped, worlds, obs, turn_rule,
                              allow_wait=False)
    naive = stochastic_rollout(trip, model, ped, worlds, obs, naive_rule)
    return _comparison_frame(adaptive, turn, fixed, naive, choice.path), choice


def walking_cv_sweep(cvs, trip: Trip = Trip(), model: Model = Model(), *,
                     speed: float | None = None, trials: int = 20000,
                     seed: int = 2026, n_nodes: int = 21,
                     signal_lag_sd: float = 0.0, bins: int = 1024,
                     within_cv: float = 0.0, acceleration_cv: float = 0.0,
                     correlation: float = 0.0, p_bins=None,
                     u_bins=None) -> pd.DataFrame:
    """Sweep between-walker speed CV and summarize all policy differences."""
    rows = []
    for cv in cvs:
        ped = PedestrianModel(between_cv=float(cv), within_cv=within_cv,
                              acceleration_cv=acceleration_cv,
                              correlation=correlation)
        scenario = replace(model, speed=model.speed if speed is None else float(speed))
        if ped.within_cv == 0 and ped.acceleration_cv == 0 and signal_lag_sd == 0:
            df, choice = between_only_comparison(
                trip, scenario, ped, trials=trials, seed=seed, n_nodes=n_nodes)
            row = _metrics(df)
            row["fixed_path"] = choice.path
        else:
            df = general_comparison(
                trip, scenario, ped, trials=trials, seed=seed,
                signal_lag_sd=signal_lag_sd, bins=bins, p_bins=p_bins,
                u_bins=u_bins)
            row = _metrics(df)
            row["fixed_path"] = df.fixed_path.iloc[0]
        row.update(between_cv=float(cv), within_cv=float(within_cv),
                   acceleration_cv=float(acceleration_cv),
                   correlation=float(correlation), speed=scenario.speed,
                   signal_lag_sd_s=float(signal_lag_sd), seed=seed,
                   n_nodes=n_nodes if ped.within_cv == 0 and ped.acceleration_cv == 0 and signal_lag_sd == 0 else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def acceleration_sweep(levels, trip: Trip = Trip(), model: Model = Model(),
                       *, speed: float | None = None, trials: int = 20000,
                       seed: int = 2026, bins: int = 1024,
                       signal_lag_sd: float = 0.0) -> pd.DataFrame:
    rows = []
    for level in levels:
        ped = PedestrianModel(acceleration_cv=float(level))
        scenario = replace(model, speed=model.speed if speed is None else float(speed))
        if level == 0 and signal_lag_sd == 0:
            df, choice = between_only_comparison(
                trip, scenario, ped, trials=trials, seed=seed, n_nodes=1)
            row = _metrics(df)
            row["fixed_path"] = choice.path
        else:
            df = general_comparison(trip, scenario, ped, trials=trials, seed=seed,
                                    signal_lag_sd=signal_lag_sd, bins=bins)
            row = _metrics(df)
            row["fixed_path"] = df.fixed_path.iloc[0]
        row.update(acceleration_cv=float(level), speed=scenario.speed,
                   signal_lag_sd_s=float(signal_lag_sd), seed=seed)
        rows.append(row)
    return pd.DataFrame(rows)


def within_sweep(levels, trip: Trip = Trip(), model: Model = Model(), *,
                 speed: float | None = None, trials: int = 20000,
                 seed: int = 2026, bins: int = 1024, correlation: float = 0.0,
                 signal_lag_sd: float = 0.0, u_bins=None) -> pd.DataFrame:
    rows = []
    for level in levels:
        ped = PedestrianModel(within_cv=float(level), correlation=correlation)
        scenario = replace(model, speed=model.speed if speed is None else float(speed))
        if level == 0 and signal_lag_sd == 0:
            df, choice = between_only_comparison(
                trip, scenario, ped, trials=trials, seed=seed, n_nodes=1)
            row = _metrics(df)
            row["fixed_path"] = choice.path
        else:
            df = general_comparison(trip, scenario, ped, trials=trials, seed=seed,
                                    signal_lag_sd=signal_lag_sd, bins=bins,
                                    u_bins=u_bins)
            row = _metrics(df)
            row["fixed_path"] = df.fixed_path.iloc[0]
        row.update(within_cv=float(level), correlation=float(correlation),
                   speed=scenario.speed, signal_lag_sd_s=float(signal_lag_sd),
                   seed=seed)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Signal-noise sweep with paired fixed, adapted, turn-only and frozen rules


def signal_noise_comparison(level: float, trip: Trip = Trip(),
                            model: Model = Model(), *, trials: int = 20000,
                            seed: int = 2026, bins: int = 2048,
                            fixed_path: str | None = None) -> pd.DataFrame:
    """Paired signal-noise walks with deterministic pedestrians."""
    if level < 0 or not isfinite(level):
        raise ValueError("Signal noise level must be finite and nonnegative")
    if level > 0 and model.pattern != "wave":
        raise ValueError("Signal timing noise is defined for a wave model")
    if fixed_path is None:
        fixed_path = Policy(trip, model).best_fixed().path
    read = signals(model, trials, seed, lag_sd=level)
    from .model import visits, walk
    fixed_s, _ = walk(model, visits(trip, fixed_path), trials, read)
    aware = noise_trials(level, trip, model, trials=trials, seed=seed,
                         bins=bins, assume_perfect=False)
    frozen = noise_trials(level, trip, model, trials=trials, seed=seed,
                          bins=bins, assume_perfect=True)
    n = trials
    frame = pd.DataFrame({
        "fixed_s": fixed_s,
        "turn_s": aware.turn_s.to_numpy(),
        "adaptive_s": aware.adaptive_s.to_numpy(),
        "deterministic_s": frozen.adaptive_s.to_numpy(),
        "fixed_path": np.full(n, fixed_path),
        "adaptive_path": aware.path.to_numpy(),
        "turn_path": aware.path.to_numpy(),
        "deterministic_path": frozen.path.to_numpy(),
        "voluntary_wait_s": aware.voluntary_wait_s.to_numpy(),
    }, index=pd.RangeIndex(1, n + 1, name="trial"))
    frame["saved_s"] = frame.fixed_s - frame.adaptive_s
    frame["wait_gain_s"] = frame.turn_s - frame.adaptive_s
    frame["mis_spec_s"] = frame.deterministic_s - frame.adaptive_s
    frame["turn_saved_s"] = frame.fixed_s - frame.turn_s
    frame["mis_wait_gain_s"] = frame.deterministic_s - frame.turn_s
    return frame


def signal_noise_sweep(levels, trip: Trip = Trip(), model: Model = Model(),
                       *, trials: int = 20000, seed: int = 2026,
                       bins: int = 2048) -> pd.DataFrame:
    rows = []
    for level in levels:
        df = signal_noise_comparison(level, trip, model, trials=trials,
                                     seed=seed, bins=bins)
        row = _metrics(df)
        row.update(lag_sd_s=float(level), speed=model.speed, seed=seed,
                   fixed_path=df.fixed_path.iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Resonance curves, fitting and analytical width prediction


def deterministic_wait_gain_curve(speeds, trip: Trip = Trip(),
                                  model: Model = Model()) -> pd.DataFrame:
    """Exact zero-noise wait gain at each base speed."""
    rows = []
    for speed in speeds:
        scenario = replace(model, speed=float(speed))
        free = Policy(trip, scenario).mean_s
        turn = Policy(trip, scenario, allow_wait=False).mean_s
        fixed = float(Policy(trip, scenario).best_fixed().mean_s)
        rows.append(dict(speed=float(speed), adaptive_s=free, turn_s=turn,
                         fixed_s=fixed, wait_gain_s=turn - free,
                         saved_s=fixed - free))
    return pd.DataFrame(rows)


def interpolated_curve(speeds: np.ndarray, values: np.ndarray, query: np.ndarray):
    return np.interp(query, speeds, values, left=values[0], right=values[-1])


def between_cv_resonance(cvs, base_speeds, trip: Trip = Trip(),
                         model: Model = Model(), *,
                         curve_speeds: np.ndarray | None = None,
                         quadrature: int = 401) -> pd.DataFrame:
    """Population average wait gain under between-walker speed CV.

    Each walker knows their preferred speed, so conditional on that speed the
    exact deterministic wait-gain curve applies.  Averages use dense normal
    quadrature over the walker's lognormal preferred-speed factor; this makes
    the broadening effect directly comparable to the analytical phase spread.
    """
    base_speeds = np.asarray(base_speeds, dtype=float)
    cvs = tuple(float(c) for c in cvs)
    center = 2.04229317274
    if curve_speeds is None:
        max_cv = max(cvs)
        if max_cv > 0:
            sigma = sqrt(np.log1p(max_cv ** 2))
            lo_factor = exp(-0.5 * sigma ** 2 - 5 * sigma)
            hi_factor = exp(-0.5 * sigma ** 2 + 5 * sigma)
        else:
            lo_factor = hi_factor = 1.0
        lo = max(0.35, float(base_speeds.min() * lo_factor))
        hi = float(base_speeds.max() * hi_factor)
        # Dense around the first closing because deterministic wait gains
        # jump there; coarser elsewhere is sufficient for the convolution.
        left_lo = max(lo, center - 0.06)
        right_hi = min(hi, center + 0.06)
        points = [np.arange(lo, left_lo, 0.04),
                  np.arange(left_lo, right_hi + 1e-9, 0.001),
                  np.array([center - 1e-5, center]),
                  np.arange(right_hi, hi + 1e-9, 0.04)]
        curve_speeds = np.unique(np.round(np.clip(np.concatenate(points), lo, hi), 7))
    curve = deterministic_wait_gain_curve(curve_speeds, trip, model)
    cs = curve.speed.to_numpy()
    cw = curve.wait_gain_s.to_numpy()
    if quadrature < 51:
        raise ValueError("Use at least 51 quadrature points for sharp curves")
    z = np.linspace(-5.5, 5.5, quadrature)
    pdf = np.exp(-0.5 * z * z) / sqrt(2 * np.pi)
    w = pdf / pdf.sum()
    rows = []
    for cv in cvs:
        ped = PedestrianModel(between_cv=cv)
        if cv == 0:
            vals = np.interp(base_speeds, cs, cw)
            gain = vals
        else:
            sigma = ped.between_log_sigma
            mu = -0.5 * sigma ** 2
            factors = np.exp(mu + sigma * z)
            query = (base_speeds[:, None] * factors[None, :]).ravel()
            vals = np.interp(query, cs, cw).reshape(base_speeds.size, z.size)
            gain = vals @ w
        for base, value in zip(base_speeds, gain):
            pred = first_arrival_uncertainty(float(base), model, ped)
            rows.append(dict(base_speed=float(base), between_cv=cv,
                             wait_gain_s=float(value),
                             analytic_sigma_speed_mps=pred["sigma_speed_mps"],
                             analytic_width_mps=pred["predicted_width_mps"],
                             analytic_sigma_time_s=pred["sigma_time_s"],
                             analytic_sigma_phase_s=pred["sigma_phase_s"]))
    return pd.DataFrame(rows)

def stochastic_wait_gain_curve(speeds, trip: Trip = Trip(), model: Model = Model(),
                               ped: PedestrianModel = PedestrianModel(), *,
                               signal_lag_sd: float = 0.0,
                               bins: int = 1024) -> pd.DataFrame:
    """Integrated wait gain from the grid solver at each base speed."""
    rows = []
    for speed in speeds:
        scenario = replace(model, speed=float(speed))
        free = StochasticPolicy(trip, scenario, ped, allow_wait=True,
                                signal_lag_sd=signal_lag_sd, bins=bins).mean_s
        turn = StochasticPolicy(trip, scenario, ped, allow_wait=False,
                                signal_lag_sd=signal_lag_sd, bins=bins).mean_s
        pred = first_arrival_uncertainty(float(speed), scenario, ped,
                                         signal_lag_sd=signal_lag_sd)
        rows.append(dict(speed=float(speed), adaptive_s=free, turn_s=turn,
                         wait_gain_s=turn - free,
                         analytic_sigma_speed_mps=pred["sigma_speed_mps"],
                         analytic_width_mps=pred["predicted_width_mps"],
                         analytic_sigma_time_s=pred["sigma_time_s"],
                         analytic_sigma_phase_s=pred["sigma_phase_s"]))
    return pd.DataFrame(rows)


def fit_resonance(speeds, wait_gain, center: float = 2.04229317274, *,
                  sigma_grid: np.ndarray | None = None,
                  window: float | None = None) -> dict:
    """Fit a smoothed positive step with linear background around a closing.

    Model: ``wait_gain(v) = b0 + b1*(v-center) + A*Phi((center-v)/sigma)``.
    The fitted ``sigma_mps`` is the arrival-phase uncertainty expressed in
    speed units; ``width_mps`` is the equivalent Gaussian FWHM
    ``2*sqrt(2 log 2)*sigma_mps``.  ``amplitude_s`` is the fitted step jump,
    ``peak_minus_min_s`` a nonparametric local peak height.  The linear
    background absorbs the gently varying non-resonant trend; a wide window
    (about 2.2 predicted SDs) is needed to avoid truncating broad steps.
    """
    v0 = np.asarray(speeds, dtype=float)
    y0 = np.asarray(wait_gain, dtype=float)
    if window is not None:
        mask = np.abs(v0 - center) <= window + 1e-12
        v, y = v0[mask], y0[mask]
    else:
        v, y = v0, y0
    x = v - center
    if sigma_grid is None:
        sigma_grid = np.unique(np.concatenate([
            np.geomspace(1e-4, 0.02, 30),
            np.geomspace(0.021, 1.5, 140),
        ]))
    norm = NormalDist()
    best = None
    for sigma in sigma_grid:
        phi = np.array([norm.cdf(float(-xi / sigma)) for xi in x])
        design = np.column_stack([np.ones_like(x), x, phi])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        if coef[2] < 0:
            continue
        fitted = design @ coef
        sse = float(np.sum((y - fitted) ** 2))
        if best is None or sse < best["sse"]:
            best = dict(sse=sse, sigma_mps=float(sigma),
                        width_mps=float(2 * sqrt(2 * np.log(2)) * sigma),
                        amplitude_s=float(coef[2]),
                        baseline0_s=float(coef[0]),
                        baseline_slope_s_per_mps=float(coef[1]))
    if best is None:
        raise ValueError("Could not fit a positive resonance step")
    best["center_mps"] = float(center)
    best["window_mps"] = float(window) if window is not None else None
    best["peak_wait_gain_s"] = float(np.max(y0))
    best["min_wait_gain_s"] = float(np.min(y0))
    best["peak_minus_min_s"] = float(np.max(y0) - np.min(y0))
    return best

def resonance_sweep(cvs=None, accel_levels=None, within_levels=None,
                    signal_levels=None, trip: Trip = Trip(),
                    model: Model | None = None, *, speeds=None,
                    bins: int = 1024, curve_speeds=None,
                    reference=None, quadrature: int = 401) -> pd.DataFrame:
    """Build resonance profiles and fits for the requested uncertainty axis.

    Only one family should be supplied at a time; the independent sweeps in
    the notebook call this with ``cvs`` or ``accel_levels`` or
    ``within_levels`` or ``signal_levels``.
    """
    if model is None:
        model = Model(pattern="wave")
    center = 2.04229317274
    if speeds is None:
        if cvs is not None:
            max_cv = max(cvs)
        elif accel_levels is not None:
            max_cv = max(accel_levels)
        elif within_levels is not None:
            max_cv = max(within_levels)
        else:
            max_cv = 0.05
        half_window = max(0.32, min(0.8, 2.8 * max(float(max_cv), 0.02) * center))
        speeds = np.round(np.arange(center - half_window, center + half_window + 1e-9, 0.01), 3)
    speeds = np.asarray(speeds, dtype=float)
    frames = []

    def add_axis(frame, axis_name, axis_value):
        analytic_sigma = float(np.median(frame.analytic_sigma_speed_mps.to_numpy()))
        fit_window = float(min(1.5, max(0.25, 2.2 * analytic_sigma)))
        fit = fit_resonance(speeds, frame.wait_gain_s.to_numpy(), center,
                            window=fit_window)
        if reference is not None:
            conv = fit_convolved_resonance(
                speeds, frame.wait_gain_s.to_numpy(),
                reference_speeds=reference.speed.to_numpy(),
                reference_wait_gain=reference.wait_gain_s.to_numpy(),
                center=center, window=fit_window)
        else:
            conv = dict(sigma_conv_mps=np.nan, width_conv_mps=np.nan,
                        amplitude_scale=np.nan, offset_s=np.nan, sse=np.nan)
        frame = frame.copy()
        frame["axis"] = axis_name
        frame["axis_value"] = float(axis_value)
        frame["fit_width_mps"] = fit["width_mps"]
        frame["fit_sigma_mps"] = fit["sigma_mps"]
        frame["fit_amplitude_s"] = fit["amplitude_s"]
        frame["fit_sse"] = fit["sse"]
        frame["fit_window_mps"] = fit["window_mps"]
        frame["peak_wait_gain_s"] = fit["peak_wait_gain_s"]
        frame["min_wait_gain_s"] = fit["min_wait_gain_s"]
        frame["peak_minus_min_s"] = fit["peak_minus_min_s"]
        frame["conv_sigma_mps"] = conv["sigma_conv_mps"]
        frame["conv_width_mps"] = conv["width_conv_mps"]
        frame["amplitude_scale"] = conv["amplitude_scale"]
        frame["conv_sse"] = conv["sse"]
        frame["analytic_width_mps"] = (2 * sqrt(2 * np.log(2))
                                       * frame.analytic_sigma_speed_mps)
        frame["analytic_sigma_speed_mps"] = frame.analytic_sigma_speed_mps
        frames.append(frame)

    if cvs is not None:
        grid = between_cv_resonance(cvs, speeds, trip, model,
                                    curve_speeds=curve_speeds,
                                    quadrature=quadrature)
        for cv in cvs:
            frame = grid[grid.between_cv == float(cv)].drop(columns=["between_cv"])
            frame = frame.rename(columns={"base_speed": "speed"})
            add_axis(frame, "walking_cv", cv)
    if accel_levels is not None:
        for level in accel_levels:
            ped = PedestrianModel(acceleration_cv=float(level))
            if float(level) == 0:
                det = deterministic_wait_gain_curve(speeds, trip, model)
                frame = det[["speed", "adaptive_s", "turn_s", "wait_gain_s"]].copy()
                pred = [first_arrival_uncertainty(float(v), model, ped) for v in speeds]
                frame["analytic_sigma_speed_mps"] = [p["sigma_speed_mps"] for p in pred]
                frame["analytic_sigma_time_s"] = [p["sigma_time_s"] for p in pred]
                frame["analytic_sigma_phase_s"] = [p["sigma_phase_s"] for p in pred]
            else:
                frame = stochastic_wait_gain_curve(speeds, trip, model, ped,
                                                   bins=bins)
            add_axis(frame, "acceleration_cv", level)
    if within_levels is not None:
        for level in within_levels:
            ped = PedestrianModel(within_cv=float(level))
            if float(level) == 0:
                det = deterministic_wait_gain_curve(speeds, trip, model)
                frame = det[["speed", "adaptive_s", "turn_s", "wait_gain_s"]].copy()
                pred = [first_arrival_uncertainty(float(v), model, ped) for v in speeds]
                frame["analytic_sigma_speed_mps"] = [p["sigma_speed_mps"] for p in pred]
                frame["analytic_sigma_time_s"] = [p["sigma_time_s"] for p in pred]
                frame["analytic_sigma_phase_s"] = [p["sigma_phase_s"] for p in pred]
            else:
                frame = stochastic_wait_gain_curve(speeds, trip, model, ped,
                                                   bins=bins)
            add_axis(frame, "within_cv", level)
    if signal_levels is not None:
        for level in signal_levels:
            if float(level) == 0:
                det = deterministic_wait_gain_curve(speeds, trip, model)
                frame = det[["speed", "adaptive_s", "turn_s", "wait_gain_s"]].copy()
                pred = [first_arrival_uncertainty(float(v), model, PedestrianModel(),
                                                  signal_lag_sd=float(level)) for v in speeds]
                frame["analytic_sigma_speed_mps"] = [p["sigma_speed_mps"] for p in pred]
                frame["analytic_sigma_time_s"] = [p["sigma_time_s"] for p in pred]
                frame["analytic_sigma_phase_s"] = [p["sigma_phase_s"] for p in pred]
            else:
                rows = []
                for speed in speeds:
                    scenario = replace(model, speed=float(speed))
                    result = noise_sweep([float(speed)], [float(level)], trip,
                                         scenario, bins=max(bins * 4, 2048)).iloc[0]
                    pred = first_arrival_uncertainty(float(speed), scenario,
                                                     PedestrianModel(),
                                                     signal_lag_sd=float(level))
                    rows.append(dict(speed=float(speed),
                                     adaptive_s=result.adaptive_s,
                                     turn_s=result.turn_s,
                                     wait_gain_s=result.wait_gain_s,
                                     analytic_sigma_speed_mps=pred["sigma_speed_mps"],
                                     analytic_sigma_time_s=pred["sigma_time_s"],
                                     analytic_sigma_phase_s=pred["sigma_phase_s"]))
                frame = pd.DataFrame(rows)
            add_axis(frame, "signal_lag_sd_s", level)
    if not frames:
        raise ValueError("Specify one uncertainty axis to sweep")
    return pd.concat(frames, ignore_index=True, sort=False)


def fit_convolved_resonance(speeds, wait_gain, *, reference_speeds,
                            reference_wait_gain, center: float = 2.04229317274,
                            window: float | None = None,
                            sigma_grid: np.ndarray | None = None,
                            quadrature: int = 161) -> dict:
    """Fit a Gaussian-broadened copy of the deterministic wait-gain curve.

    The deterministic curve contains the full multi-step and background
    structure, so convolving it avoids the single-step bias when speed
    uncertainty changes nearby features.  A positive scale and offset absorb
    overall policy amplitude changes (for example, midpoint pace adaptation
    under within-block variation) while the fitted ``sigma_conv_mps`` measures
    the effective phase-uncertainty broadening in speed units.
    """
    v_all = np.asarray(speeds, dtype=float)
    y_all = np.asarray(wait_gain, dtype=float)
    if window is not None:
        mask = np.abs(v_all - center) <= window + 1e-12
        v, y = v_all[mask], y_all[mask]
    else:
        v, y = v_all, y_all
    if len(v) < 4:
        raise ValueError("Need at least four speed points for a convolved fit")
    ref_s = np.asarray(reference_speeds, dtype=float)
    ref_y = np.asarray(reference_wait_gain, dtype=float)
    z = np.linspace(-4.5, 4.5, quadrature)
    pdf = np.exp(-0.5 * z * z) / sqrt(2 * np.pi)
    w = pdf / pdf.sum()
    if sigma_grid is None:
        sigma_grid = np.unique(np.concatenate([
            np.geomspace(1e-3, 0.02, 18),
            np.geomspace(0.022, 1.0, 60),
        ]))
    def convolved(sigma):
        q = (v[:, None] + sigma * z[None, :]).ravel()
        vals = np.interp(q, ref_s, ref_y).reshape(v.size, z.size)
        return vals @ w
    best = None
    best_at = None
    for sigma in sigma_grid:
        pred = convolved(float(sigma))
        design = np.column_stack([np.ones_like(pred), pred])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        if coef[1] <= 0:
            continue
        fitted = design @ coef
        sse = float(np.sum((y - fitted) ** 2))
        if best is None or sse < best["sse"]:
            best = dict(sigma_conv_mps=float(sigma),
                        width_conv_mps=float(2 * sqrt(2 * np.log(2)) * sigma),
                        amplitude_scale=float(coef[1]),
                        offset_s=float(coef[0]), sse=sse)
    if best is None:
        raise ValueError("Could not fit a positive broadened curve")
    return best


def correlation_sweep(levels, trip: Trip = Trip(), model: Model = Model(), *,
                      speed: float | None = None, within_cv: float = 0.10,
                      trials: int = 20000, seed: int = 2026,
                      bins: int = 1024, u_bins=None,
                      signal_lag_sd: float = 0.0) -> pd.DataFrame:
    """Sweep AR(1) correlation between successive within-walker blocks."""
    rows = []
    scenario = replace(model, speed=model.speed if speed is None else float(speed))
    for level in levels:
        ped = PedestrianModel(within_cv=float(within_cv),
                              correlation=float(level))
        df = general_comparison(trip, scenario, ped, trials=trials,
                                seed=seed, signal_lag_sd=signal_lag_sd,
                                bins=bins, u_bins=u_bins)
        row = _metrics(df)
        row.update(correlation=float(level), within_cv=float(within_cv),
                   speed=scenario.speed, signal_lag_sd_s=float(signal_lag_sd),
                   seed=seed, fixed_path=df.fixed_path.iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)
