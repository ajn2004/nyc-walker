"""Reproducible Milestone 5 stochastic-pedestrian experiments.

Run from the repository root:

    uv run python -m nyc_walker.milestone5 --out results

The notebook reads the resulting CSV files by default; pass ``--quick`` for
smaller trial counts during development.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist
from math import sqrt

import numpy as np
import pandas as pd

from .grid import Trip
from .model import Model, signals
from .pedestrian import (PedestrianModel, first_arrival_uncertainty,
                         pedestrian_worlds)
from .stochastic_experiment import (acceleration_sweep,
                                    correlation_sweep, deterministic_wait_gain_curve,
                                    fit_resonance, fit_convolved_resonance,
                                    general_comparison, _metrics,
                                    signal_noise_sweep,
                                    stochastic_wait_gain_curve, walking_cv_sweep,
                                    within_sweep)
from .stochastic import (DEFAULT_QUADRATURE, StochasticPolicy,
                         stochastic_rollout)

CV_LEVELS = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
ACCEL_LEVELS = CV_LEVELS
WITHIN_LEVELS = CV_LEVELS
SIGNAL_LEVELS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
SIGNAL_RESONANCE_LEVELS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
CORRELATION_LEVELS = (0.0, 0.25, 0.50, 0.75)
CENTER = 2.04229317274



def reference_curve(trip, model):
    """Deterministic wait-gain reference for broadened-curve fits."""
    points = [np.arange(0.15, CENTER - 0.08, 0.05),
              np.arange(CENTER - 0.08, CENTER + 0.08, 0.001),
              np.array([CENTER - 1e-5, CENTER]),
              np.arange(CENTER + 0.08, 7.01, 0.05)]
    speeds = np.unique(np.round(np.concatenate(points), 6))
    return deterministic_wait_gain_curve(speeds, trip, model)


def _resonance_speeds(model, ped, *, points=61, half_window_cap=1.5,
                      signal_lag_sd=0.0):
    sigma = first_arrival_uncertainty(CENTER, model, ped,
                                      signal_lag_sd=signal_lag_sd)["sigma_speed_mps"]
    half = min(half_window_cap, max(0.25, 2.8 * sigma + 0.08))
    dense_half = min(half, max(0.02, 2.5 * sigma))
    if dense_half >= 0.98 * half:
        speeds = np.linspace(CENTER - half, CENTER + half, points)
    else:
        n_dense = max(21, int(round(points * 0.65)))
        rest = max(8, points - n_dense)
        left_n = rest // 2
        right_n = rest - left_n
        dense = np.linspace(CENTER - dense_half, CENTER + dense_half, n_dense)
        left = (np.linspace(CENTER - half, CENTER - dense_half, left_n + 1)[:-1]
                if left_n else np.array([]))
        right = (np.linspace(CENTER + dense_half, CENTER + half, right_n + 1)[1:]
                 if right_n else np.array([]))
        speeds = np.r_[left, dense, right]
    # Include the exact cutoff in the profile when it falls in range.
    speeds = np.unique(np.round(np.r_[speeds, CENTER, CENTER - 1e-5], 6))
    return speeds, sigma


def _add_fits(frame, speeds, reference, ped):
    sigma = float(np.median(frame.analytic_sigma_speed_mps.to_numpy()))
    window = float(min(1.5, max(0.25, 2.2 * sigma)))
    fit = fit_resonance(speeds, frame.wait_gain_s.to_numpy(), CENTER,
                        window=window)
    conv = fit_convolved_resonance(
        speeds, frame.wait_gain_s.to_numpy(),
        reference_speeds=reference.speed.to_numpy(),
        reference_wait_gain=reference.wait_gain_s.to_numpy(),
        center=CENTER, window=window)
    analytic_sigma = sigma
    return dict(fit_sigma_mps=fit["sigma_mps"],
                fit_width_mps=fit["width_mps"],
                fit_amplitude_s=fit["amplitude_s"],
                fit_sse=fit["sse"],
                fit_window_mps=fit["window_mps"],
                conv_sigma_mps=conv["sigma_conv_mps"],
                conv_width_mps=conv["width_conv_mps"],
                amplitude_scale=conv["amplitude_scale"],
                conv_sse=conv["sse"],
                analytic_sigma_speed_mps=analytic_sigma,
                analytic_width_mps=2 * sqrt(2 * np.log(2)) * analytic_sigma,
                peak_wait_gain_s=fit["peak_wait_gain_s"],
                min_wait_gain_s=fit["min_wait_gain_s"],
                peak_minus_min_s=fit["peak_minus_min_s"])


def _resonance_axis(trip, model, reference, *, axis, levels, builder,
                    points=61, bins=1024, quick=False):
    profiles = []
    summaries = []
    for level in levels:
        ped = builder(float(level))
        lag_sd = float(level) if axis == "signal_lag_sd_s" else 0.0
        speeds, sigma = _resonance_speeds(model, ped, points=points,
                                          signal_lag_sd=lag_sd)
        preds = [first_arrival_uncertainty(float(v), model, ped) for v in speeds]
        analytic_cols = dict(
            analytic_sigma_speed_mps=[p["sigma_speed_mps"] for p in preds],
            analytic_width_mps=[p["predicted_width_mps"] for p in preds],
            analytic_sigma_time_s=[p["sigma_time_s"] for p in preds],
            analytic_sigma_phase_s=[p["sigma_phase_s"] for p in preds])
        if level == 0 or axis == "walking_cv":
            # Pure between-walker speed uncertainty (and the clean curve)
            # averages the exact deterministic wait-gain curve over speed.
            cs = reference.speed.to_numpy()
            cw = reference.wait_gain_s.to_numpy()
            if level == 0:
                gain = np.interp(speeds, cs, cw)
                frame = pd.DataFrame({
                    "speed": speeds, "adaptive_s": np.nan, "turn_s": np.nan,
                    "wait_gain_s": gain, **analytic_cols})
            else:
                z = np.linspace(-5.5, 5.5, 401 if not quick else 141)
                wp = np.exp(-0.5 * z * z) / sqrt(2 * np.pi)
                wp /= wp.sum()
                sig = ped.between_log_sigma
                factors = np.exp(-0.5 * sig * sig + sig * z)
                q = (speeds[:, None] * factors[None, :]).ravel()
                vals = np.interp(q, cs, cw).reshape(speeds.size, z.size)
                gain = vals @ wp
                frame = pd.DataFrame({
                    "speed": speeds, "adaptive_s": np.nan, "turn_s": np.nan,
                    "wait_gain_s": gain, **analytic_cols})
        else:
            frame = stochastic_wait_gain_curve(
                speeds, trip, model, ped,
                signal_lag_sd=lag_sd, bins=bins)
        summary = _add_fits(frame, speeds, reference, ped)
        summary.update(axis=axis, axis_value=float(level), speed_points=len(speeds))
        frame = frame.assign(axis=axis, axis_value=float(level))
        profiles.append(frame)
        summaries.append(summary)
    return pd.concat(profiles, ignore_index=True, sort=False), pd.DataFrame(summaries)


def run_all(out: Path | str = "results", *, trials: int = 20000,
            seed: int = 2026, bins: int = 1024,
            resonance_bins: int = 1024, quick: bool = False) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if quick:
        trials = min(trials, 3000)
        bins = min(bins, 512)
        resonance_bins = min(resonance_bins, 512)
    trip = Trip()
    model = Model(pattern="wave", speed=1.4, lag=8.0)
    print("Milestone 5: deterministic reference curve...", flush=True)
    reference = reference_curve(trip, model)
    reference.to_csv(out / "stochastic_reference_curve.csv", index=False)

    print("Walking-speed CV sweep...", flush=True)
    walk = walking_cv_sweep(CV_LEVELS, trip, model, trials=trials, seed=seed,
                            n_nodes=31 if not quick else 15)
    walk.to_csv(out / "stochastic_walking_cv.csv", index=False)

    print("Within-walker CV sweep...", flush=True)
    within = within_sweep(WITHIN_LEVELS, trip, model, trials=trials, seed=seed,
                          bins=bins)
    within.to_csv(out / "stochastic_within_sweep.csv", index=False)

    print("Acceleration execution-error sweep...", flush=True)
    accel = acceleration_sweep(ACCEL_LEVELS, trip, model, trials=trials,
                               seed=seed, bins=bins)
    accel.to_csv(out / "stochastic_acceleration_sweep.csv", index=False)

    print("Autocorrelation sweep...", flush=True)
    corr = correlation_sweep(CORRELATION_LEVELS, trip, model,
                             within_cv=0.10, trials=trials, seed=seed,
                             bins=bins)
    corr.to_csv(out / "stochastic_autocorrelation_sweep.csv", index=False)

    print("Signal timing-noise sweep...", flush=True)
    signal = signal_noise_sweep(SIGNAL_LEVELS, trip, model, trials=trials,
                                seed=seed, bins=4096 if not quick else 1024)
    signal.to_csv(out / "stochastic_signal_noise_sweep.csv", index=False)

    print("Interaction scenarios...", flush=True)
    interactions = []
    scenarios = [
        ("baseline", PedestrianModel(), 0.0),
        ("between_10", PedestrianModel(between_cv=.10), 0.0),
        ("within_10", PedestrianModel(within_cv=.10), 0.0),
        ("accel_10", PedestrianModel(acceleration_cv=.10), 0.0),
        ("signal_5", PedestrianModel(), 5.0),
        ("between_10_signal_5", PedestrianModel(between_cv=.10), 5.0),
        ("between_10_within_10", PedestrianModel(between_cv=.10, within_cv=.10), 0.0),
        ("combined_all", PedestrianModel(between_cv=.10, within_cv=.10,
                                         acceleration_cv=.10), 5.0),
    ]
    for name, ped, lag_sd in scenarios:
        df = general_comparison(trip, model, ped, trials=trials, seed=seed,
                                signal_lag_sd=lag_sd, bins=bins)
        row = _metrics(df)
        row.update(name=name, between_cv=ped.between_cv,
                   within_cv=ped.within_cv,
                   acceleration_cv=ped.acceleration_cv,
                   correlation=ped.correlation,
                   signal_lag_sd_s=lag_sd, seed=seed,
                   fixed_path=df.fixed_path.iloc[0])
        interactions.append(row)
    pd.DataFrame(interactions).to_csv(out / "stochastic_interactions.csv", index=False)

    print("Resonance profiles...", flush=True)
    profile_frames, summaries = [], []
    for axis, levels, builder in [
        ("walking_cv", CV_LEVELS, lambda x: PedestrianModel(between_cv=x)),
        ("within_cv", WITHIN_LEVELS, lambda x: PedestrianModel(within_cv=x)),
        ("acceleration_cv", ACCEL_LEVELS,
         lambda x: PedestrianModel(acceleration_cv=x)),
        ("signal_lag_sd_s", SIGNAL_RESONANCE_LEVELS, lambda x: PedestrianModel()),
    ]:
        print(f"  {axis}...", flush=True)
        prof, summ = _resonance_axis(trip, model, reference, axis=axis,
                                     levels=levels, builder=builder,
                                     points=41 if quick else 61,
                                     bins=resonance_bins, quick=quick)
        profile_frames.append(prof)
        summaries.append(summ)
    profiles = pd.concat(profile_frames, ignore_index=True, sort=False)
    summary = pd.concat(summaries, ignore_index=True, sort=False)
    profiles.to_csv(out / "stochastic_resonance_profiles.csv", index=False)
    summary.to_csv(out / "stochastic_resonance_summary.csv", index=False)

    # Analytic comparison table: measured fitted width/amplitude against
    # propagation of speed/execution/signal uncertainty into arrival phase.
    analytic = summary.copy()
    analytic["width_ratio_conv_to_analytic"] = (
        analytic.conv_sigma_mps / analytic.analytic_sigma_speed_mps)
    analytic["width_ratio_step_to_analytic"] = (
        analytic.fit_sigma_mps / analytic.analytic_sigma_speed_mps)
    analytic["amplitude_ratio_vs_clean"] = (
        analytic.amplitude_scale / analytic.groupby("axis").amplitude_scale
        .transform("first"))
    analytic.to_csv(out / "stochastic_analytic_check.csv", index=False)

    print("Convergence and validation checks...", flush=True)
    convergences = []
    # Monte Carlo sample convergence for between-walker CV.
    from .stochastic_experiment import between_only_comparison
    p = PedestrianModel(between_cv=.10)
    for t in ([3000, 8000] if quick else [5000, 10000, 20000, 40000]):
        df, ch = between_only_comparison(trip, model, p, trials=t, seed=seed,
                                         n_nodes=21)
        m = _metrics(df)
        convergences.append(dict(check="mc_between_cv_10", parameter=f"trials={t}",
                                 value=t, metric="saved_mean_s",
                                 estimate=m["saved_mean_s"], se=m["saved_se_s"],
                                 fixed_path=ch.path))
        convergences.append(dict(check="mc_between_cv_10", parameter=f"trials={t}",
                                 value=t, metric="wait_gain_mean_s",
                                 estimate=m["wait_gain_mean_s"], se=m["wait_gain_se_s"],
                                 fixed_path=ch.path))
    # Preferred-speed quadrature node convergence.
    for n_nodes in ([11, 21] if quick else [15, 31, 61]):
        df, ch = between_only_comparison(trip, model, p, trials=10000,
                                         seed=seed, n_nodes=n_nodes)
        m = _metrics(df)
        for col in ("saved_mean_s", "wait_gain_mean_s", "fixed_mean_s"):
            convergences.append(dict(check="between_nodes", parameter=f"nodes={n_nodes}",
                                     value=n_nodes, metric=col,
                                     estimate=m[col], se=np.nan,
                                     fixed_path=ch.path))
    # Grid phase-bin convergence for the stochastic solver.
    for ped_name, ped in [("accel_10", PedestrianModel(acceleration_cv=.10)),
                          ("within_10", PedestrianModel(within_cv=.10))]:
        for b in ([512, 1024] if quick else [512, 1024, 2048]):
            free = StochasticPolicy(trip, model, ped, allow_wait=True, bins=b)
            turn = StochasticPolicy(trip, model, ped, allow_wait=False, bins=b)
            convergences.append(dict(check="phase_bins", parameter=f"{ped_name}:bins={b}",
                                     value=b, metric="adaptive_s",
                                     estimate=free.mean_s, se=np.nan,
                                     fixed_path=""))
            convergences.append(dict(check="phase_bins", parameter=f"{ped_name}:bins={b}",
                                     value=b, metric="wait_gain_s",
                                     estimate=turn.mean_s - free.mean_s, se=np.nan,
                                     fixed_path=""))
    # Quadrature-order convergence for discontinuous WALK-window decisions.
    # The resonance speed is the strongest stress test for the execution-error
    # and within-block integrals.
    resonance_model = replace(model, speed=CENTER)
    for ped_name, ped, orders in [
        ("accel_20_resonance", PedestrianModel(acceleration_cv=.20),
         [15, 31] if quick else [15, 31, 61]),
        ("within_20_resonance", PedestrianModel(within_cv=.20),
         [15, 31] if quick else [15, 31, 61]),
    ]:
        for q in orders:
            free = StochasticPolicy(trip, resonance_model, ped,
                                    allow_wait=True, bins=bins,
                                    quadrature=q)
            turn = StochasticPolicy(trip, resonance_model, ped,
                                    allow_wait=False, bins=bins,
                                    quadrature=q)
            for metric, estimate in [
                ("adaptive_s", free.mean_s),
                ("wait_gain_s", turn.mean_s - free.mean_s),
            ]:
                convergences.append(dict(
                    check="quadrature", parameter=f"{ped_name}:q={q}",
                    value=q, metric=metric, estimate=estimate, se=np.nan,
                    fixed_path=""))
    # Monte Carlo trial convergence for general stochastic model.
    gp = PedestrianModel(within_cv=.10, acceleration_cv=.05)
    for t in ([3000, 6000] if quick else [5000, 10000, 20000]):
        df = general_comparison(trip, model, gp, trials=t, seed=seed, bins=512)
        m = _metrics(df)
        convergences.append(dict(check="mc_general", parameter=f"trials={t}",
                                 value=t, metric="saved_mean_s",
                                 estimate=m["saved_mean_s"], se=m["saved_se_s"],
                                 fixed_path=df.fixed_path.iloc[0]))
    # Independent seed repeats for uncertainty in reported means.
    seed_rows = []
    for s in (seed, seed + 1, seed + 2, seed + 3, seed + 4):
        df, _ = between_only_comparison(trip, model, p, trials=5000, seed=s,
                                        n_nodes=21)
        m = _metrics(df)
        seed_rows.append(dict(seed=s, saved_mean_s=m["saved_mean_s"],
                              wait_gain_mean_s=m["wait_gain_mean_s"],
                              fixed_mean_s=m["fixed_mean_s"]))
    seed_df = pd.DataFrame(seed_rows)
    for col in ("saved_mean_s", "wait_gain_mean_s", "fixed_mean_s"):
        convergences.append(dict(check="seed_repeats", parameter=col,
                                 value=len(seed_rows), metric=col,
                                 estimate=float(seed_df[col].mean()),
                                 se=float(seed_df[col].std(ddof=1) / sqrt(len(seed_df))),
                                 fixed_path=""))
    pd.DataFrame(convergences).to_csv(out / "stochastic_convergence.csv", index=False)

    # Seeded replay showing actual, estimated and intended speeds separately.
    print("Seeded replay example...", flush=True)
    replay_ped = PedestrianModel(between_cv=.10, within_cv=.05,
                                 acceleration_cv=.15, correlation=.25)
    replay_worlds = pedestrian_worlds(replay_ped, 200, 14, seed=seed + 7)
    replay_obs = signals(model, 200, seed + 7)
    replay_rule = StochasticPolicy(trip, model, replay_ped, bins=512)
    replay = stochastic_rollout(trip, model, replay_ped, replay_worlds,
                                replay_obs, replay_rule, record_trace=True)
    # Pick a seeded trial whose midpoint pace was adjusted so the example
    # visibly separates actual, estimated and intended speed.
    delta = np.abs(replay["actual_mps_by_step"]
                   - replay["intended_mps_by_step"])
    trial_idx = int(np.nanargmax(delta.max(axis=1)))
    path = replay["path"][trial_idx]
    rows = []
    for step in range(len(path)):
        rec = dict(trial=trial_idx + 1, step=step, edge=path[step],
                   preferred_factor=float(replay_worlds.preferred[trial_idx]),
                   block_log_deviation=float(replay_worlds.within[trial_idx, step]),
                   actual_mps=float(replay["actual_mps_by_step"][trial_idx, step]),
                   intended_mps=float(replay["intended_mps_by_step"][trial_idx, step]),
                   estimated_mps=float(replay["estimated_mps_by_step"][trial_idx, step]))
        rows.append(rec)
    pd.DataFrame(rows).to_csv(out / "stochastic_replay_example.csv", index=False)
    _save_uncertainty_figure(out / "stochastic_uncertainty.png", walk,
                             profiles)
    import json
    manifest = dict(
        milestone="Milestone 5 stochastic pedestrian behavior",
        trip=dict(start=[trip.start.street, trip.start.avenue, trip.start.side],
                  end=[trip.end.street, trip.end.avenue, trip.end.side]),
        model=dict(pattern=model.pattern, speed=model.speed, lag=model.lag,
                   cycle=model.cycle, block_m=model.block_m,
                   crossing_m=model.crossing_m,
                   pace_bounds=list(model.pace_bounds)),
        trials=int(trials), seed=int(seed), bins=int(bins),
        resonance_bins=int(resonance_bins), quadrature=int(DEFAULT_QUADRATURE),
        quick=bool(quick),
        cv_levels=list(CV_LEVELS), acceleration_levels=list(ACCEL_LEVELS),
        within_levels=list(WITHIN_LEVELS), signal_levels=list(SIGNAL_LEVELS),
        signal_resonance_levels=list(SIGNAL_RESONANCE_LEVELS),
        correlation_levels=list(CORRELATION_LEVELS),
        files=sorted([p.name for p in out.glob("stochastic_*.csv")]
                     + ["stochastic_uncertainty.png"]),
        notes=("Paired common-random-number trials; positive unit-mean "
               "lognormal speed factors; zero-uncertainty engine delegates to "
               "the original continuous-profile solver; positive uncertainty "
               "uses a phase/speed grid with equal-probability normal midpoint "
               "quadrature (31 nodes; convergence checked in "
               "stochastic_convergence.csv); between-only averages use exact "
               "deterministic policies over a preferred-speed quantile grid."),
    )
    (out / "stochastic_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote Milestone 5 results to {out}", flush=True)


def _save_uncertainty_figure(path, walk, profiles):
    """Save the three-panel Milestone 5 summary figure from CSV results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    navy, blue, orange, green, gray = (
        "#172f47", "#066d86", "#c64728", "#3b7d5a", "#7b8996")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9),
                             layout="constrained")
    cv = walk.between_cv * 100
    ax = axes[0]
    ax.plot(cv, walk.fixed_mean_s, "o-", color=gray, lw=1.8,
            label="Fixed path")
    ax.plot(cv, walk.adaptive_mean_s, "o-", color=blue, lw=2.0,
            label="Optimal adaptive")
    ax.plot(cv, walk.turn_mean_s, "o--", color=orange, lw=1.6,
            label="Turn only")
    ax.set(xlabel="Between-walker speed CV (%)",
           ylabel="Mean trip time (s)")
    ax.set_title("Trip time", loc="left", color=navy, weight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", color="#e2e8eb", lw=.8)

    ax = axes[1]
    ax.errorbar(cv, walk.saved_mean_s,
                yerr=[walk.saved_mean_s - walk.saved_lower_s,
                      walk.saved_upper_s - walk.saved_mean_s],
                fmt="o-", color=blue, capsize=3, lw=1.9,
                label="Adaptive vs fixed")
    ax.errorbar(cv, walk.wait_gain_mean_s,
                yerr=[walk.wait_gain_mean_s - walk.wait_gain_lower_s,
                      walk.wait_gain_upper_s - walk.wait_gain_mean_s],
                fmt="s--", color=orange, capsize=3, lw=1.5,
                label="Waiting value")
    ax.plot(cv, walk.mis_spec_mean_s, "d:", color=green, lw=1.7,
            label="Naive deterministic loss")
    ax.axhline(0, color="#9aa8b4", lw=.9)
    ax.set(xlabel="Between-walker speed CV (%)",
           ylabel="Seconds (paired mean / 95% CI)")
    ax.set_title("Value of adaptation", loc="left", color=navy, weight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", color="#e2e8eb", lw=.8)

    ax = axes[2]
    sub = profiles[profiles.axis == "walking_cv"]
    levels = sorted(sub.axis_value.unique())
    colors = plt.cm.viridis(np.linspace(.02, .88, len(levels)))
    for value, color in zip(levels, colors):
        g = sub[sub.axis_value == value].sort_values("speed")
        ax.plot(g.speed, g.wait_gain_s, color=color, lw=1.7,
                label=f"{value * 100:.0f}%")
    ax.axvline(CENTER, color="#7f8b96", ls=":", lw=1.0)
    ax.set(xlabel="Base walking speed (m/s)", ylabel="Waiting value (s)")
    ax.set_title("Resonance broadening", loc="left", color=navy, weight="bold")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
    ax.grid(axis="y", color="#e2e8eb", lw=.8)

    for a in axes:
        for s in a.spines.values():
            s.set_visible(False)
    fig.suptitle("Walking-speed uncertainty broadens the waiting peak and "
                 "raises misspecification cost", color=navy, weight="bold",
                 fontsize=15)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results")
    parser.add_argument("--trials", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bins", type=int, default=1024)
    parser.add_argument("--resonance-bins", type=int, default=1024)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run_all(args.out, trials=args.trials, seed=args.seed, bins=args.bins,
            resonance_bins=args.resonance_bins, quick=args.quick)


if __name__ == "__main__":
    main()
