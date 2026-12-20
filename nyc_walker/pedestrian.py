"""Stochastic pedestrian speed models and common-random-number worlds.

The deterministic simulator is the special case with all coefficients of
variation set to zero.  Positive-valued speed multipliers are lognormal so a
zero mean log deviation still produces a positive speed.

Three speeds are kept separate:

* ``actual`` is the speed realized during a block, including within-walker
  variation and acceleration execution error;
* ``estimated`` is what the pedestrian knows from completed first halves or
  prior blocks (and the preferred-speed distribution before that);
* ``intended`` is the speed requested by a midpoint pace decision.

No forward simulation passes a future random draw to a policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, log1p, sqrt, tanh

import numpy as np

from .grid import Trip
from .model import Model


def _sigma(cv: float) -> float:
    """Log standard deviation of a unit-mean lognormal with coefficient CV."""
    return sqrt(log1p(cv * cv))


def _mean_log(cv: float) -> float:
    return -0.5 * _sigma(cv) ** 2


@dataclass(frozen=True)
class PedestrianModel:
    """Independent, configurable sources of walking-speed uncertainty.

    Attributes
    ----------
    between_cv:
        Coefficient of variation of a walker's preferred speed across the
        population.  The preference is drawn once per walker.
    within_cv:
        Stationary coefficient of variation of block-to-block speed around
        the walker's preferred speed.
    acceleration_cv:
        Coefficient of variation of the execution of an intended non-nominal
        second-half pace adjustment.  An intended nominal pace executes
        without this extra error.
    correlation:
        AR(1) correlation between successive blocks' log within-walker speed
        deviations.  Zero gives independent blocks.
    """

    between_cv: float = 0.0
    within_cv: float = 0.0
    acceleration_cv: float = 0.0
    correlation: float = 0.0

    def __post_init__(self):
        values = (self.between_cv, self.within_cv, self.acceleration_cv,
                  self.correlation)
        if not all(map(isfinite, values)):
            raise ValueError("Pedestrian uncertainty parameters must be finite")
        if min(self.between_cv, self.within_cv, self.acceleration_cv) < 0:
            raise ValueError("Coefficients of variation must be nonnegative")
        if not -1 <= self.correlation <= 1:
            raise ValueError("Autocorrelation must lie in [-1, 1]")
        if self.correlation and self.within_cv == 0:
            # Harmless mathematically, but make the intent explicit.
            object.__setattr__(self, "correlation", 0.0)

    @classmethod
    def from_model(cls, model: Model) -> "PedestrianModel":
        """Read the pedestrian uncertainty parameters configured on a Model."""
        return cls(between_cv=model.speed_cv,
                   within_cv=model.block_speed_cv,
                   acceleration_cv=model.pace_error_cv,
                   correlation=model.speed_corr)

    @property
    def deterministic(self) -> bool:
        return (self.between_cv == 0 and self.within_cv == 0
                and self.acceleration_cv == 0)

    @property
    def between_log_sigma(self) -> float:
        return _sigma(self.between_cv)

    @property
    def within_log_sigma(self) -> float:
        return _sigma(self.within_cv)

    @property
    def acceleration_log_sigma(self) -> float:
        return _sigma(self.acceleration_cv)

    def preferred_factor(self, log_draw) -> np.ndarray:
        """Map standard-normal draws to unit-mean preferred speed factors."""
        if self.between_cv == 0:
            return np.ones_like(np.asarray(log_draw, dtype=float))
        s = self.between_log_sigma
        return np.exp(_mean_log(self.between_cv) + s * np.asarray(log_draw, dtype=float))

    def within_sequence(self, trials: int, steps: int, rng) -> np.ndarray:
        """Draw a stationary AR(1) sequence of block log deviations.

        Values are unit-mean lognormal factors in expectation: a value ``u``
        multiplies the current block's preferred speed by ``exp(u)``.
        """
        out = np.zeros((trials, steps), dtype=float)
        if self.within_cv == 0 or steps == 0:
            return out
        s = self.within_log_sigma
        mu = _mean_log(self.within_cv)
        rho = self.correlation
        out[:, 0] = rng.normal(mu, s, trials)
        if steps > 1:
            innovation_sd = s * sqrt(1 - rho * rho)
            for k in range(1, steps):
                out[:, k] = (mu + rho * (out[:, k - 1] - mu)
                             + rng.normal(0.0, innovation_sd, trials))
        return out

    def acceleration_sequence(self, trials: int, steps: int, rng) -> np.ndarray:
        """Log execution speed factors, indexed by graph step."""
        out = np.zeros((trials, steps), dtype=float)
        if self.acceleration_cv == 0 or steps == 0:
            return out
        s = self.acceleration_log_sigma
        mu = _mean_log(self.acceleration_cv)
        out[:] = rng.normal(mu, s, (trials, steps))
        return out


@dataclass
class PedestrianWorlds:
    """Paired random pedestrian draws for a common set of trials.

    The arrays are generated once and can be replayed by every policy so that
    differences reflect decisions, not different speed or signal draws.
    """

    trials: int
    steps: int
    preferred: np.ndarray
    within: np.ndarray
    acceleration: np.ndarray
    preferred_log: np.ndarray

    @property
    def within_factor(self) -> np.ndarray:
        return np.exp(self.within)

    @property
    def acceleration_factor(self) -> np.ndarray:
        return np.exp(self.acceleration)


def pedestrian_worlds(ped: PedestrianModel, trials: int, max_steps: int,
                      seed: int) -> PedestrianWorlds:
    """Draw reproducible common random numbers for pedestrian speeds."""
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    # Independent stream from the signal offsets even when both use the seed.
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x50454444]))
    if ped.between_cv:
        s = ped.between_log_sigma
        preferred_log = rng.normal(_mean_log(ped.between_cv), s, trials)
    else:
        preferred_log = np.zeros(trials)
    preferred = np.exp(preferred_log)
    within = ped.within_sequence(trials, max_steps, rng)
    acceleration = ped.acceleration_sequence(trials, max_steps, rng)
    return PedestrianWorlds(trials, max_steps, preferred, within,
                            acceleration, preferred_log)


def local_base_speed(model: Model, junction) -> float:
    """Deterministic base speed at a junction, before personal multipliers."""
    return float(model.speeds.get(junction, model.speed))


def plan_speed_ratio(model: Model) -> float:
    """Common deterministic speed factor used to evaluate scaled policies."""
    return float(model.speed)


def scaled_model(model: Model, factor: float) -> Model:
    """Scale all local speeds by a walker's preferred-speed factor.

    Local overrides in ``model.speeds`` are treated as relative changes to
    the same walker and are scaled too.
    """
    from dataclasses import replace
    if factor <= 0 or not isfinite(factor):
        raise ValueError("Preferred-speed factor must be finite and positive")
    speeds = {junction: speed * factor for junction, speed in model.speeds.items()}
    return replace(model, speed=model.speed * factor, speeds=speeds)


def gauss_hermite(n: int):
    """Nodes and weights for expectation under a standard normal."""
    if type(n) is not int or n < 1:
        raise ValueError("Quadrature order must be a positive integer")
    x, w = np.polynomial.hermite.hermgauss(n)
    return x * sqrt(2.0), w / sqrt(np.pi)


def normal_midpoint_quadrature(n: int):
    """Equal-probability normal midpoint nodes and weights.

    Nodes are ``Phi^{-1}((i + 1/2) / n)`` with equal weight ``1/n``.  In
    probability space this rule handles the abrupt WALK-window jumps in the
    downstream value function far better than Gaussian-Hermite nodes, whose
    convergence for discontinuous integrands is slow and oscillatory.
    """
    if type(n) is not int or n < 1:
        raise ValueError("Quadrature order must be a positive integer")
    from statistics import NormalDist
    norm = NormalDist()
    probabilities = (np.arange(n, dtype=float) + 0.5) / n
    nodes = np.array([norm.inv_cdf(float(p)) for p in probabilities])
    return nodes, np.full(n, 1.0 / n)


def preferred_nodes(ped: PedestrianModel, n: int = 1):
    """Quantile midpoint nodes and weights for the preferred-speed prior.

    The nodes are deterministic stratified quantiles.  When the between
    coefficient is zero there is one node at factor one.  These nodes are
    used for exact deterministic-policy averaging and as grid locations in
    the stochastic solver.
    """
    if type(n) is not int or n < 1:
        raise ValueError("Number of preferred-speed nodes must be positive")
    if ped.between_cv == 0:
        return np.ones(1), np.ones(1)
    from statistics import NormalDist
    norm = NormalDist()
    s = ped.between_log_sigma
    mu = _mean_log(ped.between_cv)
    quantiles = (np.arange(n) + 0.5) / n
    z = np.array([norm.inv_cdf(float(q)) for q in quantiles])
    factors = np.exp(mu + s * z)
    return factors, np.full(n, 1.0 / n)


def _speed_factors_from_log(log_values):
    out = np.exp(np.asarray(log_values, dtype=float))
    return np.maximum(out, 1e-12)


def first_arrival_uncertainty(v: float, model: Model, ped: PedestrianModel, *,
                              signal_lag_sd: float = 0.0) -> dict:
    """Propagate speed/execution uncertainty into arrival time and phase.

    This is the analytical delta-method prediction for the first coordinated
    closing on the standard southbound route.  Starting at phase zero, the
    walker crosses one street, walks the first half of the following block at
    ordinary pace, and the final half at the maximum pace multiplier.
    """
    if not isfinite(v) or v <= 0:
        raise ValueError("Walking speed must be positive and finite")
    if not isfinite(signal_lag_sd) or signal_lag_sd < 0:
        raise ValueError("Signal lag SD must be nonnegative and finite")
    hi = model.pace_bounds[1]
    half = (model.block_m - model.crossing_m) / 2.0
    d_cross = model.crossing_m
    d_first = half
    d_second = half / hi
    distance = d_cross + d_first + d_second
    t0 = distance / v
    w_cross = (d_cross / v) / t0
    w_side = ((d_first + d_second) / v) / t0
    w_accel = (d_second / v) / t0
    # First-order propagation of lognormal factors.  Preferred speed scales
    # all terms together; within variation affects the crossing and the
    # following sidewalk block; execution error only affects the accelerated
    # half.
    var_time = (ped.between_cv ** 2
                + (ped.within_cv ** 2) * (w_cross ** 2 + w_side ** 2
                                         + 2 * ped.correlation * w_cross * w_side)
                + (ped.acceleration_cv ** 2) * w_accel ** 2)
    sigma_time = t0 * sqrt(max(var_time, 0.0))
    sigma_phase = sqrt(sigma_time ** 2 + signal_lag_sd ** 2)
    sigma_speed = sigma_phase * v / t0
    fwhm = 2 * sqrt(2 * log(2)) * sigma_speed
    return dict(v=v, t0=t0, distance=distance, sigma_time_s=sigma_time,
                sigma_phase_s=sigma_phase, sigma_speed_mps=sigma_speed,
                predicted_width_mps=fwhm,
                predicted_relative_time_cv=sqrt(max(var_time, 0.0)))


def analytic_wait_gain(v: float, model: Model, ped: PedestrianModel, *,
                       signal_lag_sd: float = 0.0) -> float:
    """Ratio of the smoothed step contrast at a 0.05 s margin.

    Useful as a quick closed-form check: for a Gaussian phase uncertainty
    sigma and a tiny margin epsilon, the fraction of the deterministic jump
    surviving is ``2 * Phi(epsilon / sigma) - 1``.  When all uncertainty is
    zero the function returns one away from the margin.
    """
    info = first_arrival_uncertainty(v, model, ped, signal_lag_sd=signal_lag_sd)
    sigma = info["sigma_phase_s"]
    if sigma <= 0:
        return 1.0
    from statistics import NormalDist
    from math import erf, sqrt as _sqrt
    eps = 0.05
    return float(erf(eps / (sigma * _sqrt(2))))
