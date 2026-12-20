"""Uncertainty-aware pedestrian policies and paired forward simulation.

The solver is backward induction on a grid of signal phase, preferred speed
and (when needed) the last within-walker block deviation.  Hidden future speed
and acceleration draws are integrated with equal-probability normal midpoint
quadrature (default 31 nodes), which converges reliably across the abrupt
WALK-window jumps in the downstream value function.  Signal timing noise on
a linked avenue uses the same wrapped-Gaussian convolution as the
deterministic noise solver.  When all uncertainties are zero the original
continuous-phase solver in :mod:`nyc_walker.policy` remains exact; this module
provides a numerical grid solver for positive uncertainty.
"""
from __future__ import annotations

from dataclasses import replace
from math import exp, isfinite, sqrt
from typing import NamedTuple

import numpy as np

from ._phase import EPS
from .grid import Trip
from .model import Model
from .pedestrian import (PedestrianModel, PedestrianWorlds,
                         local_base_speed, normal_midpoint_quadrature,
                         pedestrian_worlds)
from .policy import Policy

DEFAULT_QUADRATURE = 31


def _resolve_ped(model: Model, ped: PedestrianModel | None) -> PedestrianModel:
    """Resolve explicit pedestrian settings or read them from the Model."""
    if ped is not None:
        if not isinstance(ped, PedestrianModel):
            raise TypeError("ped must be a PedestrianModel or None")
        return ped
    return PedestrianModel.from_model(model)


def deterministic_model(model: Model) -> Model:
    """Return the same signal/geometry model with zero pedestrian noise."""
    return replace(model, speed_cv=0.0, block_speed_cv=0.0,
                   pace_error_cv=0.0, speed_corr=0.0)


class Edge(NamedTuple):
    direction: str
    target: object
    crossing: bool
    linked: bool
    shift: float


def _graph(trip: Trip, model: Model):
    """Build the monotone decision graph in downstream-first order."""
    edges = {}
    order = []

    def visit(node):
        if node in edges:
            return
        x, y = node.xy
        u, v = trip.end.xy
        directions = []
        if x != u:
            directions.append("E" if u > x else "W")
        if y != v:
            directions.append("N" if v > y else "S")
        result = []
        for d in directions:
            target = node.step(d)
            crossing = node.junction == target.junction
            linked = (crossing or model.pattern == "synchronized" or
                      (model.pattern == "wave" and node.avenue == target.avenue))
            shift = (-model.lag * (target.street - node.street)
                     if model.pattern == "wave" else 0.0)
            result.append(Edge(d, target, crossing, linked, shift))
            visit(target)
        edges[node] = tuple(result)
        order.append(node)

    visit(trip.start)
    return edges, order


def _phase_interp_array(values, phases, cycle):
    """Periodic linear interpolation along the last axis.

    ``values`` has shape ``(..., N)`` and ``phases`` has exactly the same
    shape.  Grids are sampled at cell centres.
    """
    values = np.asarray(values, dtype=float)
    phases = np.asarray(phases, dtype=float)
    if values.shape != phases.shape:
        raise ValueError(f"Shape mismatch in phase interpolation: {values.shape} vs {phases.shape}")
    n = values.shape[-1]
    u = phases * n / cycle - 0.5
    lo = np.floor(u).astype(np.intp)
    w = u - lo
    lo %= n
    hi = (lo + 1) % n
    return ((1 - w) * np.take_along_axis(values, lo, axis=-1)
            + w * np.take_along_axis(values, hi, axis=-1))


def _interp_u(values, u_nodes, u_query):
    """Linearly interpolate an (nP, nU, N) grid in u at a scalar query."""
    if len(u_nodes) == 1:
        return values[:, 0, :]
    q = float(u_query)
    idx = int(np.searchsorted(u_nodes, q, side="right") - 1)
    idx = min(max(idx, 0), len(u_nodes) - 2)
    w = (q - u_nodes[idx]) / (u_nodes[idx + 1] - u_nodes[idx])
    w = min(max(w, 0.0), 1.0)
    return (1 - w) * values[:, idx, :] + w * values[:, idx + 1, :]


def _eval_costs(costs, phase, logp, u_val, logp_nodes, u_nodes, cycle, *,
                u_mode="none"):
    """Evaluate edge cost grids at vectorised trial states.

    Parameters
    ----------
    costs:
        List of arrays shaped (nP, N) for ``u_mode='none'`` or (nP, nU, N)
        for ``u_mode='u'``.
    phase, logp, u_val:
        One-dimensional arrays of trial states (broadcast to a common shape).
    """
    phase = np.asarray(phase, dtype=float).reshape(-1)
    logp = np.asarray(logp, dtype=float).reshape(-1)
    t = phase.size
    if logp.size == 1 and t > 1:
        logp = np.full(t, logp[0])
    if logp.size != t:
        raise ValueError("Trial phase and preferred-speed arrays must match")
    if len(logp_nodes) == 1:
        pi = np.zeros(t, dtype=np.intp)
        pw = np.zeros(t)
    else:
        lo = np.searchsorted(logp_nodes, logp, side="right") - 1
        lo = np.clip(lo, 0, len(logp_nodes) - 2)
        pi = lo
        pw = np.clip((logp - logp_nodes[lo])
                     / (logp_nodes[lo + 1] - logp_nodes[lo]), 0.0, 1.0)
    if u_mode == "u":
        u_arr = np.asarray(u_val, dtype=float).reshape(-1)
        if u_arr.size == 1 and t > 1:
            u_arr = np.full(t, u_arr[0])
        if u_arr.size != t:
            raise ValueError("Trial u and phase arrays must match")
        if len(u_nodes) == 1:
            ui = np.zeros(t, dtype=np.intp)
            uw = np.zeros(t)
        else:
            lo = np.searchsorted(u_nodes, u_arr, side="right") - 1
            lo = np.clip(lo, 0, len(u_nodes) - 2)
            ui = lo
            uw = np.clip((u_arr - u_nodes[lo])
                         / (u_nodes[lo + 1] - u_nodes[lo]), 0.0, 1.0)
    result = []
    for arr in costs:
        arr = np.asarray(arr, dtype=float)
        n = arr.shape[-1]
        u = (phase % cycle) * n / cycle - 0.5
        flo = np.floor(u).astype(np.intp)
        fw = u - flo
        flo %= n
        fhi = (flo + 1) % n
        pi1 = np.minimum(pi + 1, arr.shape[0] - 1) if arr.shape[0] > 1 else pi
        if arr.ndim == 2 or u_mode == "none":
            c00 = arr[pi, flo]
            c01 = arr[pi, fhi]
            c10 = arr[pi1, flo]
            c11 = arr[pi1, fhi]
            v0 = (1 - fw) * c00 + fw * c01
            v1 = (1 - fw) * c10 + fw * c11
            result.append((1 - pw) * v0 + pw * v1)
        else:
            ui1 = np.minimum(ui + 1, arr.shape[1] - 1) if arr.shape[1] > 1 else ui
            c000 = arr[pi, ui, flo]
            c001 = arr[pi, ui, fhi]
            c010 = arr[pi, ui1, flo]
            c011 = arr[pi, ui1, fhi]
            c100 = arr[pi1, ui, flo]
            c101 = arr[pi1, ui, fhi]
            c110 = arr[pi1, ui1, flo]
            c111 = arr[pi1, ui1, fhi]
            def phase_pair(a, b):
                return (1 - fw) * a + fw * b
            v00 = phase_pair(c000, c001)
            v01 = phase_pair(c010, c011)
            v10 = phase_pair(c100, c101)
            v11 = phase_pair(c110, c111)
            v0 = (1 - uw) * v00 + uw * v01
            v1 = (1 - uw) * v10 + uw * v11
            result.append((1 - pw) * v0 + pw * v1)
    return result


def _second_half_grid(model: Model, p, nominal, next_crossing):
    """Vectorised version of Model.second_half on a state grid."""
    lo, hi = model.pace_bounds
    shape = np.broadcast_shapes(p.shape, nominal.shape)
    if not next_crossing or (lo == 1 and hi == 1):
        return np.broadcast_to(nominal, shape).astype(float).copy()
    fast, slow = nominal / hi, nominal / lo
    fastest_start = fast + model.wait(model.phase(p + fast), next_crossing)
    regular_wait = model.wait(model.phase(p + nominal), next_crossing)
    origin = 0.0 if next_crossing in ("N", "S") else model.split
    offset = p - origin + 1e-9
    catch = ((offset + fastest_start) // model.cycle
             < (offset + nominal + regular_wait) // model.cycle)
    coast = np.minimum(slow, nominal + regular_wait)
    return np.where(catch, fast, coast)


def _kernel(cycle, bins, lag_sd):
    """Fourier multipliers of a wrapped normal phase kernel."""
    omega = 2 * np.pi * np.fft.rfftfreq(bins, d=cycle / bins)
    return np.exp(-0.5 * (omega * lag_sd) ** 2)


class StochasticPolicy:
    """Uncertainty-aware finite-horizon policy on a phase/speed grid.

    The walker knows their preferred speed factor but not future within-block
    or acceleration-execution draws.  At a midpoint the first half reveals the
    current block's realized baseline speed; the estimate used for the
    second-half pace is therefore the actual baseline speed.  Future blocks
    are integrated over the prior conditional on the last observed deviation
    when ``PedestrianModel.correlation`` is nonzero.

    Set ``allow_wait=False`` for the adaptive-turn benchmark that takes an
    open sidewalk whenever a crossing would require standing at a red.
    """

    def __init__(self, trip: Trip = Trip(), model: Model = Model(),
                 ped: PedestrianModel | None = None, *,
                 allow_wait: bool = True, signal_lag_sd: float = 0.0,
                 bins: int = 512, p_bins: int | None = None,
                 u_bins: int | None = None,
                 quadrature: int = DEFAULT_QUADRATURE):
        if not isfinite(signal_lag_sd) or signal_lag_sd < 0:
            raise ValueError("signal_lag_sd must be finite and nonnegative")
        if signal_lag_sd and model.pattern != "wave":
            raise ValueError("Signal timing noise applies only to a wave")
        if type(bins) is not int or bins < 4:
            raise ValueError("bins must be an integer of at least four")
        if not isfinite(model.speed) or model.speed <= 0:
            raise ValueError("Model speed must be positive and finite")
        if not isfinite(model.pace_bounds[0]) or not isfinite(model.pace_bounds[1]):
            raise ValueError("Pace bounds must be finite")
        ped = _resolve_ped(model, ped)
        self.trip = trip
        self.model = model
        self.ped = ped
        self.allow_wait = allow_wait
        self.observed_pace = True
        self.signal_lag_sd = float(signal_lag_sd)
        self.bins = bins
        self.quadrature = quadrature
        self._exact = None
        if ped.deterministic and signal_lag_sd == 0:
            self._exact = Policy(trip, model, allow_wait=allow_wait)
            self.mean_s = self._exact.mean_s
            self.edges = self._exact._edges
            self.optimize_pace = False
            return
        self.cycle = model.cycle
        self.phase_grid = (np.arange(bins) + 0.5) * (model.cycle / bins)
        self.quad_z, self.quad_w = normal_midpoint_quadrature(quadrature)
        self.rho = ped.correlation if ped.within_cv > 0 else 0.0
        self.within_sigma = ped.within_log_sigma
        self.within_mu = -0.5 * self.within_sigma ** 2
        self.accel_sigma = ped.acceleration_log_sigma
        self.accel_mu = -0.5 * self.accel_sigma ** 2

        # Preferred-speed grid in log space, covering +-3 prior SDs.
        if ped.between_cv == 0:
            self.logp_nodes = np.zeros(1)
        else:
            s = ped.between_log_sigma
            n = p_bins if p_bins is not None else max(
                9, min(25, int(round(6 * s / 0.05)) + 1))
            if type(n) is not int or n < 2:
                raise ValueError("p_bins must be an integer of at least two")
            self.logp_nodes = np.linspace(-0.5 * s * s - 3 * s,
                                          -0.5 * s * s + 3 * s, n)
        self.p_nodes = np.exp(self.logp_nodes)
        self.nP = len(self.p_nodes)

        # Within-block log deviation grid.
        if ped.within_cv == 0:
            self.u_nodes = np.zeros(1)
        else:
            s = self.within_sigma
            n = u_bins if u_bins is not None else max(
                7, min(17, int(round(6 * s / 0.08)) + 1))
            if type(n) is not int or n < 2:
                raise ValueError("u_bins must be an integer of at least two")
            self.u_nodes = np.linspace(-0.5 * s * s - 3 * s,
                                       -0.5 * s * s + 3 * s, n)
        self.nU = len(self.u_nodes)
        self.u_curb = self.rho != 0.0
        self.curb_shape = ((self.nP, bins) if not self.u_curb
                           else (self.nP, self.nU, bins))
        self.mid_shape = (self.nP, self.nU, bins)

        self.edges, self.order = _graph(trip, model)
        self.optimize_pace = (ped.acceleration_cv > 0
                              and model.pace_bounds != (1.0, 1.0))
        self._curb = {}
        self._mid = {}
        self.curb_costs = {}
        self.mid_costs = {}
        self.mid_paces = {}
        self.start_costs = None
        self._smoothed_mid = {}
        self._prior_weights = self._preferred_grid_weights()
        self._solve()

    def _preferred_grid_weights(self):
        """Approximate prior weights on the log-speed nodes."""
        if self.nP == 1:
            return np.ones(1)
        from statistics import NormalDist
        sigma = self.ped.between_log_sigma
        mu = -0.5 * sigma * sigma
        norm = NormalDist()
        edges = np.empty(self.nP + 1)
        edges[1:-1] = (self.logp_nodes[:-1] + self.logp_nodes[1:]) / 2
        edges[0] = mu - 4 * sigma
        edges[-1] = mu + 4 * sigma
        cdf = np.array([norm.cdf((x - mu) / sigma) for x in edges])
        diff = np.diff(cdf)
        # Fold the tiny tail probabilities into the edge nodes.
        diff[0] += cdf[0]
        diff[-1] += 1 - cdf[-1]
        return diff / diff.sum()

    def _next_u_quadrature(self, prev_u=None, conditional=False):
        if self.ped.within_cv == 0:
            return [(0.0, 1.0)]
        if conditional and self.u_curb and prev_u is not None:
            mean = self.within_mu + self.rho * (prev_u - self.within_mu)
            sd = self.within_sigma * sqrt(1 - self.rho * self.rho)
        else:
            mean = self.within_mu
            sd = self.within_sigma
        return [(mean + sd * z, w)
                for z, w in zip(self.quad_z, self.quad_w)]

    def _mid_with_u(self, target, u_new):
        arr = self._mid[target]
        return _interp_u(arr, self.u_nodes, u_new)

    def _target_curb_with_u(self, target, u_new):
        arr = self._curb[target]
        if self.u_curb:
            return _interp_u(arr, self.u_nodes, u_new)
        return arr

    def _smoothed_target_mid(self, target):
        if target not in self._smoothed_mid:
            arr = self._mid[target]
            kernel = _kernel(self.cycle, self.bins, self.signal_lag_sd)
            self._smoothed_mid[target] = np.fft.irfft(
                np.fft.rfft(arr, axis=-1) * kernel, n=self.bins, axis=-1)
        return self._smoothed_mid[target]

    def _curb_edge_one(self, node, edge, prev_u=None, conditional=False):
        """Edge cost from a curb, shape (nP, N) or (nP, N) for one prev state."""
        model = self.model
        p_grid = self.phase_grid[None, :]
        if edge.crossing:
            junction = node.junction
        else:
            junction = edge.target.junction
        v0 = local_base_speed(model, junction)
        half = (model.block_m - model.crossing_m) / 2.0
        total = np.zeros((self.nP, self.bins))
        for u_new, weight in self._next_u_quadrature(prev_u, conditional):
            speeds = v0 * self.p_nodes * exp(u_new)  # (nP,)
            if edge.crossing:
                travel = model.crossing_m / speeds  # (nP,)
                wait = model.wait(self.phase_grid, edge.direction)  # (N,)
                elapsed = wait[None, :] + travel[:, None]  # (nP, N)
                target_curb = self._target_curb_with_u(edge.target, u_new)
                phase_next = (p_grid + elapsed) % model.cycle
                downstream = _phase_interp_array(
                    np.broadcast_to(target_curb, phase_next.shape),
                    phase_next, model.cycle)
                total += weight * (elapsed + downstream)
            else:
                d1 = half / speeds  # (nP,)
                mid = self._mid_with_u(edge.target, u_new)  # (nP, N)
                if not edge.linked:
                    downstream = np.broadcast_to(
                        mid.mean(axis=-1, keepdims=True), (self.nP, self.bins))
                else:
                    if (model.pattern == "wave" and self.signal_lag_sd > 0):
                        mid = _interp_u(self._smoothed_target_mid(edge.target),
                                        self.u_nodes, u_new)
                    phase_mid = (p_grid + d1[:, None] + edge.shift) % model.cycle
                    downstream = _phase_interp_array(mid, phase_mid, model.cycle)
                total += weight * (d1[:, None] + downstream)
        return total

    def _curb_edge_arrays(self, node, edge, *, stationary=False):
        if not self.u_curb:
            return self._curb_edge_one(node, edge)
        if stationary:
            return self._curb_edge_one(node, edge, None, False)
        parts = [self._curb_edge_one(node, edge, u, True)
                 for u in self.u_nodes]
        return np.stack(parts, axis=1)

    def _pace_candidates(self, node, edge, p_mid, nominal):
        """Candidate intended pace multipliers for uncertainty-aware pacing.

        The deterministic rule is always the first candidate and is the only
        candidate when normal pace already arrives on WALK; this preserves
        the original no-unnecessary-hurrying behavior.  On a red arrival
        under normal pace, additional candidates allow hedging imperfect
        acceleration execution by choosing a faster or intermediate intent,
        or coasting to an opening.
        """
        model = self.model
        lo, hi = model.pace_bounds
        next_crossing = edge.direction if edge.crossing else ""
        d_rule = _second_half_grid(model, p_mid, nominal, next_crossing)
        a_rule = nominal / d_rule
        if not next_crossing:
            return [a_rule]
        wait_normal = model.wait(model.phase(p_mid + nominal), next_crossing)
        red = (wait_normal > EPS).astype(float)
        candidates = [a_rule]
        def add(a):
            a = np.broadcast_to(a, a_rule.shape)
            candidates.append(np.where(red > 0.5, a, a_rule))
        for a in sorted(set([float(lo), float(hi), 1.0,
                             float((lo + 1.0) / 2), float((1.0 + hi) / 2)])):
            add(np.full_like(a_rule, a))
        origin = 0.0 if next_crossing in ("N", "S") else model.split
        d_fast = nominal / hi
        d_slow = nominal / lo
        d_open = (origin - p_mid) % model.cycle
        valid = (d_open > 0) & (d_open >= d_fast - EPS) & (d_open <= d_slow + EPS)
        a_open = np.where(valid, nominal / np.where(valid, d_open, 1.0), 1.0)
        add(a_open)
        return candidates

    def _mid_edge_cost(self, node, edge, curb_edge, *,
                       fallback=None, forbid_wait=False):
        model = self.model
        half = (model.block_m - model.crossing_m) / 2.0
        v0 = local_base_speed(model, node.junction)
        baseline = v0 * self.p_nodes[:, None] * np.exp(self.u_nodes)[None, :]
        nominal = half / baseline  # (nP, nU)
        p_mid = self.phase_grid[None, None, :]
        nom = nominal[:, :, None]
        next_crossing = edge.direction if edge.crossing else ""
        d_rule = _second_half_grid(model, p_mid, nom, next_crossing)
        if self.optimize_pace and next_crossing:
            candidates = self._pace_candidates(node, edge, p_mid, nom)
        else:
            candidates = [nom / d_rule]
        if self.ped.acceleration_cv > 0 and next_crossing:
            exec_nodes = [(exp(self.accel_mu + self.accel_sigma * z), w)
                          for z, w in zip(self.quad_z, self.quad_w)]
        else:
            exec_nodes = [(1.0, 1.0)]
        cur = curb_edge
        if not self.u_curb:
            cur = np.broadcast_to(cur[:, None, :], d_rule.shape)
        best_cost = None
        best_pace = None
        for a_int in candidates:
            a_int = np.broadcast_to(a_int, d_rule.shape)
            d_int = nom / a_int
            if self.ped.acceleration_cv > 0 and next_crossing:
                accelerated = np.abs(a_int - 1.0) > EPS
            else:
                accelerated = np.zeros(d_int.shape, dtype=bool)
            cost = np.zeros(d_int.shape)
            for speed_factor, weight in exec_nodes:
                # speed_factor is the realized multiplier exp(e); duration
                # scales inversely.  Nominal pace executes cleanly.
                d2 = np.where(accelerated, d_int / speed_factor, d_int)
                phase_after = (p_mid + d2) % model.cycle
                downstream = _phase_interp_array(cur, phase_after, model.cycle)
                term = d2 + downstream
                if forbid_wait and edge.crossing:
                    wait_after = model.wait(phase_after, edge.direction)
                    term = np.where(wait_after > EPS, fallback, term)
                cost += weight * term
            if best_cost is None:
                best_cost, best_pace = cost, a_int.copy()
            else:
                better = cost < best_cost - 1e-12
                best_cost = np.where(better, cost, best_cost)
                best_pace = np.where(better, a_int, best_pace)
        return best_cost, best_pace

    def pace_multiplier(self, node, phase, preferred, u_state, edge_index):
        """Stored intended pace multiplier for one edge at midpoint states."""
        if self._exact is not None:
            return np.ones(np.shape(np.asarray(phase, dtype=float)))
        paces = self.mid_paces[node][edge_index]
        logp = np.log(np.maximum(np.asarray(preferred, dtype=float), 1e-12))
        return _eval_costs([paces], phase, logp, np.asarray(u_state, dtype=float),
                           self.logp_nodes, self.u_nodes, self.cycle,
                           u_mode="u")[0]

    def _solve(self):
        model = self.model
        for node in self.order:
            edges = self.edges[node]
            if not edges:
                curb = np.zeros(self.curb_shape)
                half = (model.block_m - model.crossing_m) / 2.0
                v0 = local_base_speed(model, node.junction)
                base = v0 * self.p_nodes[:, None] * np.exp(self.u_nodes)[None, :]
                mid_val = half / base
                mid = np.broadcast_to(mid_val[:, :, None], self.mid_shape).copy()
                self._curb[node] = curb
                self._mid[node] = mid
                self.curb_costs[node] = []
                self.mid_costs[node] = []
                self.mid_paces[node] = []
                continue

            raw = [self._curb_edge_arrays(node, edge) for edge in edges]
            restricted = [arr.copy() for arr in raw]
            # No discretionary waits: on a red crossing with an open sidewalk
            # alternative, the crossing edge takes the sidewalk's curb cost.
            if (not self.allow_wait and len(edges) == 2
                    and edges[0].crossing != edges[1].crossing):
                i_cross = 0 if edges[0].crossing else 1
                i_walk = 1 - i_cross
                wait = model.wait(self.phase_grid, edges[i_cross].direction)
                mask = wait > EPS
                arr = restricted[i_cross]
                if arr.ndim == 2:
                    mask_b = mask[None, :]
                else:
                    mask_b = mask[None, None, :]
                restricted[i_cross] = np.where(mask_b, restricted[i_walk], arr)
            self.curb_costs[node] = restricted
            if len(restricted) == 1:
                curb = restricted[0]
            else:
                curb = np.minimum(restricted[0], restricted[1])
            self._curb[node] = curb
            pace_list = [None] * len(edges)
            if (not self.allow_wait and len(edges) == 2
                    and edges[0].crossing != edges[1].crossing):
                icross = 0 if edges[0].crossing else 1
                iwalk = 1 - icross
                mid_list = [None, None]
                mid_list[iwalk], pace_list[iwalk] = self._mid_edge_cost(
                    node, edges[iwalk], raw[iwalk])
                mid_list[icross], pace_list[icross] = self._mid_edge_cost(
                    node, edges[icross], raw[icross], forbid_wait=True,
                    fallback=mid_list[iwalk])
            else:
                mid_list = []
                for i, edge in enumerate(edges):
                    cost_i, pace_i = self._mid_edge_cost(node, edge, raw[i])
                    mid_list.append(cost_i)
                    pace_list[i] = pace_i
            self.mid_costs[node] = mid_list
            self.mid_paces[node] = pace_list
            mid = mid_list[0] if len(mid_list) == 1 else np.minimum(mid_list[0], mid_list[1])
            self._mid[node] = mid

        if self.u_curb:
            start = self.trip.start
            edges = self.edges[start]
            if edges:
                stationary = [self._curb_edge_arrays(start, edge,
                                                     stationary=True)
                              for edge in edges]
                if (not self.allow_wait and len(edges) == 2
                        and edges[0].crossing != edges[1].crossing):
                    i_cross = 0 if edges[0].crossing else 1
                    wait = self.model.wait(self.phase_grid,
                                           edges[i_cross].direction)
                    mask = wait > EPS
                    stationary[i_cross] = np.where(mask[None, :],
                                                   stationary[1 - i_cross],
                                                   stationary[i_cross])
                self.start_costs = stationary
                start_grid = (stationary[0] if len(stationary) == 1
                              else np.minimum(stationary[0], stationary[1]))
            else:
                self.start_costs = []
                # No departure edge means zero remaining time; average the
                # (constant) curb array over the stationary within grid so the
                # cached start value retains the (nP, N) profile shape.
                start_grid = self._curb[start].mean(axis=1)
        else:
            start = self.trip.start
            start_grid = self._curb[start]
        self._start_grid = start_grid
        # Integrated expected time from a uniform departure phase and the
        # preferred-speed prior (approximated on the grid).
        self.mean_s = float(self._prior_weights @ start_grid.mean(axis=-1))

    def action_values(self, node, phase, preferred, u_state, halfway, *, start=False):
        """Return a list of edge costs at arbitrary trial states.

        ``preferred`` is the known preferred-speed factor.  ``u_state`` is the
        last realized within-block deviation at a curb or the current one at a
        midpoint.  ``start=True`` selects stationary first-block draws when
        autocorrelation is active.
        """
        if self._exact is not None:
            phase = np.asarray(phase, dtype=float).reshape(-1)
            choices = self._exact._choices[node]
            if not choices:
                return []
            vals = [v.midpoint if halfway else v.curb for v in choices]
            return [v.values(phase % self.model.cycle) for v in vals]
        logp = np.log(np.maximum(np.asarray(preferred, dtype=float), 1e-12))
        if halfway:
            costs = self.mid_costs[node]
            u_mode = "u"
            u_arg = np.asarray(u_state, dtype=float)
        else:
            if start and self.u_curb:
                costs = self.start_costs
                u_mode = "none"
                u_arg = None
            else:
                costs = self.curb_costs[node]
                u_mode = "u" if self.u_curb else "none"
                u_arg = np.asarray(u_state, dtype=float) if self.u_curb else None
        return _eval_costs(costs, phase, logp, u_arg,
                           self.logp_nodes, self.u_nodes, self.cycle,
                           u_mode=u_mode)

    def choose(self, node, phase, preferred, u_state, halfway, *, start=False):
        """Vectorised chosen edge index; ties favor an open sidewalk."""
        costs = self.action_values(node, phase, preferred, u_state, halfway,
                                   start=start)
        if len(costs) <= 1:
            return np.zeros_like(np.asarray(phase), dtype=int).reshape(-1)
        edges = self.edges[node]
        return _choose_index(edges, costs).reshape(-1)


class DeterministicRule:
    """Apply a policy learned at zero pedestrian/signal uncertainty.

    The rule reacts to the countdown it actually sees but evaluates action
    values from the clean deterministic profiles.  Pace multipliers are also
    chosen as if the walker's baseline speed were the model's nominal speed.
    This is the incorrectly-deterministic benchmark.
    """

    def __init__(self, policy: Policy, *, observed_pace: bool = False):
        self.policy = policy
        self.trip = policy.trip
        self.model = policy.model
        self.allow_wait = policy.allow_wait
        self.observed_pace = observed_pace
        self.edges, self.order = _graph(policy.trip, policy.model)

    def action_values(self, node, phase, preferred, u_state, halfway, *, start=False):
        phase = np.asarray(phase, dtype=float).reshape(-1)
        choices = self.policy._choices[node]
        if not choices:
            return []
        vals = [v.midpoint if halfway else v.curb for v in choices]
        return [v.values(phase % self.model.cycle) for v in vals]


def _second_half_vec(model: Model, p, nominal, next_crossing):
    lo, hi = model.pace_bounds
    p = np.asarray(p, dtype=float)
    nominal = np.broadcast_to(np.asarray(nominal, dtype=float), p.shape)
    if not next_crossing or (lo == 1 and hi == 1):
        return nominal.copy()
    fast, slow = nominal / hi, nominal / lo
    fastest_start = fast + model.wait(model.phase(p + fast), next_crossing)
    regular_wait = model.wait(model.phase(p + nominal), next_crossing)
    origin = 0.0 if next_crossing in ("N", "S") else model.split
    offset = p - origin + 1e-9
    catch = ((offset + fastest_start) // model.cycle
             < (offset + nominal + regular_wait) // model.cycle)
    coast = np.minimum(slow, nominal + regular_wait)
    return np.where(catch, fast, coast)


def _choose_index(edges, costs):
    arrs = np.stack(costs, axis=0)
    if len(edges) == 1:
        return np.zeros(arrs.shape[1], dtype=int)
    a, b = arrs[0], arrs[1]
    prefer_second = edges[0].crossing and not edges[1].crossing
    choose_b = (a > b + EPS) | ((np.abs(a - b) <= EPS) & prefer_second)
    return choose_b.astype(int)


def _step_distance(trip, node):
    x, y = node.xy
    sx, sy = trip.start.xy
    return abs(x - sx) + abs(y - sy)


def stochastic_rollout(trip: Trip, model: Model, ped: PedestrianModel,
                       worlds: PedestrianWorlds, observe,
                       rule, *, fixed_path: str | None = None,
                       allow_wait: bool | None = None,
                       pace_policy=None,
                       record_trace: bool = False):
    """Vectorised forward walks on shared pedestrian and signal worlds.

    ``rule`` supplies action costs for adaptive routing.  With ``fixed_path``
    decisions follow the given route, using the same pedestrian pace and
    execution model.  Only observations from up to the current moment are
    passed to the rule.
    """
    trials = worlds.trials
    length = sum(map(len, trip.moves))
    if worlds.steps < length:
        raise ValueError("Worlds have too few steps for this trip")
    if allow_wait is None:
        allow = getattr(rule, "allow_wait", True)
    else:
        allow = allow_wait
    observed_pace = (True if fixed_path is not None and rule is None
                     else getattr(rule, "observed_pace", True))
    elapsed = np.zeros(trials)
    voluntary = np.zeros(trials)
    path_chars = np.empty((trials, length), dtype="S1")
    # Optional per-trial per-step traces of speeds for diagnostics.
    trace_actual = np.full((trials, length), np.nan) if record_trace else None
    trace_intended = np.full((trials, length), np.nan) if record_trace else None
    trace_estimated = np.full((trials, length), np.nan) if record_trace else None

    edges_by_node, order = _graph(trip, model)
    start = trip.start
    phase0 = observe(start.junction, elapsed, indices=np.arange(trials))
    pending = {start: [(np.arange(trials), phase0, False)]}
    half = (model.block_m - model.crossing_m) / 2.0
    if fixed_path is not None:
        if sorted(fixed_path) != sorted("".join(trip.moves)):
            raise ValueError("Fixed path is not monotone for this trip")

    def move_edge(node, d, indices, phase_curb, edge):
        """Execute an edge leaving ``node`` at graph step ``d``."""
        path_chars[indices, d] = edge.direction
        P = worlds.preferred[indices]
        if edge.crossing:
            wait = model.wait(phase_curb, edge.direction)
            has_sidewalk = any(not e.crossing for e in edges_by_node[node])
            if not allow and has_sidewalk and np.any(wait > EPS):
                # Robust no-wait fallback at curb for any execution miss.
                walk_edge = next(e for e in edges_by_node[node] if not e.crossing)
                green = wait <= EPS
                if green.any():
                    move_edge(node, d, indices[green], phase_curb[green], edge)
                if (~green).any():
                    move_edge(node, d, indices[~green], phase_curb[~green], walk_edge)
                return
            u = worlds.within[indices, d]
            baseline = (local_base_speed(model, node.junction) * P * np.exp(u))
            voluntary_local = wait if has_sidewalk else np.zeros_like(wait)
            if record_trace:
                trace_actual[indices, d] = baseline
                trace_intended[indices, d] = baseline
                trace_estimated[indices, d] = baseline
            travel = model.crossing_m / baseline
            elapsed[indices] += wait + travel
            voluntary[indices] += voluntary_local
            target = edge.target
            phase_next = observe(target.junction, elapsed[indices], indices=indices)
            pending.setdefault(target, []).append((indices, phase_next, False))
        else:
            u = worlds.within[indices, d]
            baseline = (local_base_speed(model, edge.target.junction) * P * np.exp(u))
            d1 = half / baseline
            if record_trace:
                trace_actual[indices, d] = baseline
                trace_intended[indices, d] = baseline
                trace_estimated[indices, d] = baseline
            elapsed[indices] += d1
            target = edge.target
            phase_mid = observe(target.junction, elapsed[indices], indices=indices)
            pending.setdefault(target, []).append((indices, phase_mid, True))

    def finish_second_half(node, d, indices, phase_mid, edge_choice, edge_index):
        """Walk the second half into ``node`` and then execute chosen edge."""
        u = worlds.within[indices, d - 1]
        P = worlds.preferred[indices]
        baseline = local_base_speed(model, node.junction) * P * np.exp(u)
        nominal = half / baseline
        next_crossing = edge_choice.direction if edge_choice.crossing else ""
        provider = pace_policy
        if provider is None and rule is not None and hasattr(rule, "pace_multiplier"):
            provider = rule
        if (provider is not None and getattr(provider, "optimize_pace", False)
                and next_crossing):
            a_int = provider.pace_multiplier(node, phase_mid, P, u, edge_index)
            d_int = nominal / a_int
        else:
            if observed_pace:
                nominal_for_rule = nominal
            else:
                nominal_for_rule = np.full_like(
                    nominal, half / local_base_speed(model, node.junction))
            d_int = _second_half_vec(model, phase_mid, nominal_for_rule, next_crossing)
            a_int = nominal_for_rule / d_int
        if ped.acceleration_cv > 0 and next_crossing:
            adjusted = np.abs(a_int - 1.0) > EPS
            exec_factor = np.where(adjusted,
                                   worlds.acceleration_factor[indices, d - 1], 1.0)
        else:
            exec_factor = np.ones_like(a_int)
        # Actual second-half duration: nominal / (pace multiplier *
        # execution factor).
        d2 = nominal / (a_int * exec_factor)
        if record_trace:
            # actual = baseline * intended multiplier * execution error;
            # intended = baseline * requested multiplier; estimated is the
            # baseline learned in the first half of this block.
            trace_actual[indices, d - 1] = baseline * a_int * exec_factor
            trace_intended[indices, d - 1] = baseline * a_int
            trace_estimated[indices, d - 1] = baseline
        # Voluntary waiting happens only at the curb after the second half.
        elapsed[indices] += d2
        phase_curb = observe(node.junction, elapsed[indices], indices=indices)
        # A no-wait walker whose execution miss lands on red takes the open
        # sidewalk instead of standing.  This mirrors the deterministic
        # midpoint fallback rather than allowing a discretionary wait.
        actual_edge = edge_choice
        if (not allow and edge_choice.crossing
                and len(edges_by_node[node]) == 2
                and edges_by_node[node][0].crossing != edges_by_node[node][1].crossing):
            wait = model.wait(phase_curb, edge_choice.direction)
            if np.any(wait > EPS):
                walk_edge = next(e for e in edges_by_node[node] if not e.crossing)
                switch = wait > EPS
                # Split the group: those that arrive green keep their crossing;
                # those that arrive red switch to the open sidewalk.
                green = ~switch
                if green.any():
                    gi = indices[green]
                    move_edge(node, d, gi, phase_curb[green], edge_choice)
                if switch.any():
                    ri = indices[switch]
                    move_edge(node, d, ri, phase_curb[switch], walk_edge)
                return
        move_edge(node, d, indices, phase_curb, actual_edge)

    for node in reversed(order):
        if node not in pending:
            continue
        d = _step_distance(trip, node)
        arrivals = pending.pop(node)
        for halfway in (False, True):
            groups = [(idx, p) for idx, p, ha in arrivals if ha == halfway]
            if not groups:
                continue
            indices = np.concatenate([g[0] for g in groups])
            phase = np.concatenate([g[1] for g in groups])
            edges = edges_by_node[node]
            if not edges:
                if halfway:
                    # Finish the committed sidewalk toward the destination.
                    u = worlds.within[indices, d - 1]
                    P = worlds.preferred[indices]
                    baseline = local_base_speed(model, node.junction) * P * np.exp(u)
                    d2 = half / baseline
                    elapsed[indices] += d2
                    if record_trace:
                        trace_actual[indices, d - 1] = baseline
                        trace_intended[indices, d - 1] = baseline
                        trace_estimated[indices, d - 1] = baseline
                continue
            if fixed_path is not None:
                direction = fixed_path[d]
                chosen = np.full(indices.size,
                                 next(i for i, e in enumerate(edges)
                                      if e.direction == direction),
                                 dtype=int)
            else:
                if halfway:
                    u_state = worlds.within[indices, d - 1]
                else:
                    u_state = (worlds.within[indices, d - 1] if d > 0
                               else np.zeros(indices.size))
                costs = rule.action_values(
                    node, phase, worlds.preferred[indices], u_state,
                    halfway, start=(node == start and d == 0))
                chosen = _choose_index(edges, costs)
            if halfway:
                # Different chosen edges may imply different second-half pace
                # rules; process each chosen edge group separately.
                for ei in range(len(edges)):
                    mask = chosen == ei
                    if mask.any():
                        finish_second_half(node, d, indices[mask], phase[mask],
                                           edges[ei], ei)
            else:
                for ei, edge in enumerate(edges):
                    mask = chosen == ei
                    if mask.any():
                        move_edge(node, d, indices[mask], phase[mask], edge)

    routes = (path_chars.view(f"S{length}").ravel().astype(str)
              if length else np.full(trials, ""))
    result = dict(elapsed=elapsed, path=routes, voluntary=voluntary)
    if record_trace:
        result.update(actual_mps_by_step=trace_actual,
                      intended_mps_by_step=trace_intended,
                      estimated_mps_by_step=trace_estimated)
    return result
