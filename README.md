# NYC Walker

A pedestrian routing simulator on a synthetic Upper East Side grid, from E 60th to E 100th. The [fixed-route notebook](upper_east_side.ipynb) ranks paths before departure. The [Markov decision notebook](wait_or_turn.ipynb) lets the walker adapt at each corner. The [noise experiment](noisy_waves.ipynb) tests how reliable the signal timing needs to be, and the [pedestrian uncertainty notebook](pedestrian_uncertainty.ipynb) models stochastic walking speed and pace execution.

## Milestone 5 · Stochastic pedestrian behavior

Walking speeds are uncertain in four independent, configurable ways: a between-walker preferred-speed CV, a within-walker block-speed CV, imperfect execution of an intended midpoint acceleration, and optional AR(1) correlation between successive blocks. All multipliers are positive unit-mean lognormal factors, so zero uncertainty reduces exactly to the original continuous-profile engine. The model keeps **actual**, **estimated**, and **intended** speed separate, and no policy sees a future random draw.

The [pedestrian uncertainty notebook](pedestrian_uncertainty.ipynb) executes the full study on common seeded worlds. Published CSVs live in `results/stochastic_*.csv`; a manifest records the seeds, parameters, and file list.

![Walking-speed uncertainty broadens the waiting peak and raises the misspecification cost](results/stochastic_uncertainty.png)

### Walking-speed coefficient of variation

At 1.4 m/s on the wave, each sweep uses paired trials on identical pedestrian speed draws and signal clocks. `Deterministic` is an adaptive walker that keeps the clean zero-uncertainty policy and nominal-speed pace assumption while the world is stochastic. `Loss` is the probability that the optimal adaptive walker arrives strictly later than its best fixed route.

| Between-walker CV | Fixed (s) | Adaptive (s) | Waiting value (s) | Adaptive vs fixed (s) | Deterministic loss (s) | Adaptive median / P90 (s) | Adaptive loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 432.11 | 391.70 | 6.65 | 40.42 | 0.00 | 383.5 / 435.8 | 1% |
| 1% | 432.07 | 391.67 | 6.67 | 40.40 | 1.25 | 383.6 / 435.9 | 1% |
| 2% | 432.18 | 391.67 | 6.74 | 40.51 | 2.67 | 384.0 / 436.0 | 1% |
| 5% | 433.54 | 392.49 | 6.54 | 41.05 | 7.21 | 387.8 / 437.6 | 1% |
| 10% | 437.92 | 394.66 | 6.41 | 43.26 | 14.47 | 393.2 / 446.8 | 1% |
| 15% | 443.72 | 399.05 | 6.33 | 44.67 | 20.06 | 397.6 / 463.3 | 1% |
| 20% | 453.30 | 403.56 | 5.55 | 49.74 | 26.98 | 401.4 / 486.6 | 1% |

The remaining value of having the option to wait is durable across walking-speed uncertainty, holding near 6–7 s through 15% CV and **5.55 s** at 20% CV. The total adaptive routing advantage grows from **40.4 s to 49.7 s** because fixed routes suffer more from heterogeneous walkers. An incorrectly deterministic adaptive walker loses 27 s to the uncertainty-aware walker at 20% CV. Individual adaptive walkers still occasionally lose to the fixed path (about 1% of trials) even though the mean advantage is large.

### Independent sweeps

Each source was varied while the others stayed at zero (20,000 paired trials, seed 2026; 1024 phase bins for the stochastic grid and 4096 phase bins for the signal-noise sweep).

| Sweep | Range | Adaptive vs fixed (s) | Waiting value (s) | Deterministic loss (s) | Loss probability |
| --- | --- | ---: | ---: | ---: | ---: |
| Acceleration execution CV | 0% -> 20% | 40.42 -> 38.64 | 6.65 -> 7.68 | 0.00 -> 5.94 | 1% -> 2% |
| Within-walker block CV | 0% -> 20% | 40.42 -> 44.81 | 6.65 -> 5.32 | 0.00 -> 22.68 | 1% -> 7% |
| Signal timing noise SD | 0 -> 20 s/block | 40.42 -> 60.95 | 6.65 -> 2.84 | 0.00 -> 4.92 | 1% -> 4% |

Uncertainty-aware midpoint pacing raises the value of waiting slightly under acceleration execution error: the walker hedges between intended pace choices instead of trusting an exact pace, while the deterministic-assumption walker cannot. At high signal noise, coordination is largely erased: waiting value falls toward 2.8 s and the adaptive advantage moves toward the independent-light regime. Within-walker variation is observed at the midpoint after the first half, so walkers compensate with pace; at 20% CV the waiting value falls to 5.32 s and adaptive walkers lose to the fixed route in 7% of trials.

Autocorrelation in within-walker speed at 10% within CV changes the mean results only modestly: across correlations 0, 0.25, 0.5, and 0.75 the adaptive mean moves from 395.26 to 395.40 s, while waiting value stays 6.4–6.7 s. The interaction scenarios in [results/stochastic_interactions.csv](results/stochastic_interactions.csv) show the four sources combine nearly additively for mean routing advantage, with the largest misspecification loss when between-walker and within-walker variation are both present.

### Resonance broadening and analytic prediction

The first coordinated closing at 80 m / 90 s remains near **2.0423 m/s**. Propagating the speed/execution/timing uncertainty into arrival-time variance at the next curb and then into speed units gives an analytic Gaussian speed width `sigma_v = v * sigma_phase_s / t0`, where `t0` is the deterministic arrival time at the next curb. The fitted resonance widths are compared with this prediction in [results/stochastic_analytic_check.csv](results/stochastic_analytic_check.csv) and plotted in the notebook. The primary fit convolves the exact deterministic wait-gain curve with a Gaussian speed kernel (`conv_*`); the single-step `fit_sigma_mps` is a diagnostic and is less stable once uncertainty distorts the curve shape.

The analytic prediction works best where the uncertainty is not compensated later in the trip:

- **Between-walker speed CVs of 1–20%** broaden the convolved resonance width in direct proportion to the analytic `sigma_v`, from 0.020 to 0.404 m/s; fitted convolved widths are within about 4% of prediction at every level (ratios 0.98–1.04), and the resonant amplitude stays within about 6% of the clean curve. The local peak-to-minimum contrast falls from 9.6 s to 5.1 s as the peak spreads.
- **Acceleration execution CVs of 1–20%** give convolved widths within about 20% of the analytic formula once uncertainty-aware midpoint pacing is used: ratios are 1.00–1.05 through 10% CV, 1.20 at 15% CV, and 1.02 at 20% CV. Midpoint pace hedging raises the fitted amplitude to roughly 1.15–1.22 times the clean curve at 15–20% CV.
- **Within-walker block-speed CVs** give convolved widths about 14–21% wider than the first-arrival prediction through 10% CV as the midpoint policy reacts to the first-half speed; at 15% the ratio is 0.98, and at 20% observation and pace compensation saturate the fitted convolved `sigma` near 0.26 m/s instead of the analytic 0.35 m/s (ratio 0.74), while the fitted amplitude falls to about 0.80 of the clean curve.
- **Signal timing noise** matches the propagation prediction through about 1 s per block (width ratios 1.10 and 1.05 at 0.5 and 1 s); it over-predicts the response at 2 s (ratio 1.30), then the resonance weakens to ratios of 0.87 at 5 s and 0.50 at 10 s, with amplitude about 0.65 of the clean curve at 10 s, consistent with the earlier noise experiment.

The propagation prediction therefore describes broadening wherever the pedestrian cannot observe and compensate for the uncertainty; mid-trip observation and large timing noise break the simple single-step variance propagation.

### Reproduce Milestone 5

```sh
uv run --extra notebook python -m nyc_walker.milestone5 --out results --trials 20000 --seed 2026
uv run --extra notebook jupyter nbconvert --to notebook --execute pedestrian_uncertainty.ipynb --inplace
uv run python -m unittest discover -s tests -v
```

```python
from nyc_walker import (Model, PedestrianModel, StochasticPolicy, Trip,
                        general_comparison, first_arrival_uncertainty)

model = Model(pattern="wave", speed=1.4, cycle=90, lag=8)
ped = PedestrianModel(between_cv=0.10, within_cv=0.05,
                      acceleration_cv=0.05, correlation=0.25)
policy = StochasticPolicy(Trip(), model, ped)
print(policy.mean_s)
print(first_arrival_uncertainty(2.0423, model, ped))
df = general_comparison(Trip(), model, ped, trials=20_000, seed=2026)
print(df[["fixed_s", "adaptive_s", "turn_s"]].mean())
```

- `PedestrianModel` also reads from optional fields on `Model`: `speed_cv`, `block_speed_cv`, `pace_error_cv`, and `speed_corr`. All default to zero and leave every earlier API unchanged.
- `StochasticPolicy` solves the uncertainty-aware finite Markov decision problem on a phase/speed grid, integrating hidden speed and execution draws with equal-probability normal midpoint quadrature (31 nodes by default). With all pedestrian uncertainty and signal noise zero it delegates directly to the original exact solver. `DeterministicRule` applies a clean deterministic policy to a stochastic world for the misspecification benchmark.
- `general_comparison` / `walking_cv_sweep` / `acceleration_sweep` / `within_sweep` / `signal_noise_sweep` return paired trial or summary data frames. `first_arrival_uncertainty`, `fit_resonance`, and `fit_convolved_resonance` expose the analytical phase propagation and the width fits; the convolved fit is the primary resonance-width measure.
- The model assumes positive lognormal speed factors, a known personal preferred speed, Gaussian log-speed AR(1) deviations, and acceleration execution noise only on non-nominal intended midpoint adjustments. Monotone routes, exact local countdowns, and synthetic signal schedules remain in force.

## Milestone 4 · Where the timing peaks come from

**Waiting is most valuable just before the walker becomes fast enough to catch the next WALK.** On the 86th and Third to 82nd and First trip, the [timing experiment](resonance.ipynb) varies square block spacing from 50 to 130 m, period from 60 to 120 s and speed from 0.80 to 2.60 m/s. The [full sweep](results/timing_sweep.csv) covers 9,430 combinations under perfect coordination.

![Seconds saved by having the option to wait at different walking speeds and block lengths, with the predicted cutoffs overlaid](results/resonance.png)

A red light can send many walkers into a crossing at exactly the start of WALK. The next light along the avenue then depends on how long it takes to cross and reach the following curb. With 80 m blocks, the earliest southbound arrival advances the next clock by `(12 + 34 + 34 / 1.15) / speed + 8` seconds. The first 12 m are the crossing, the next 34 m are at normal pace, and the final 34 m allow a 15% speed increase. The 8 s term comes from walking against the northbound wave.

Set that time equal to the end of WALK, half a cycle plus any whole cycles. At equality the light has turned red. With 90 s lights the first threshold is **2.0423 m/s**. At a fixed 2 m/s, the same boundary occurs at **78.33 m** spacing with a 90 s period, or **91.57 s** period with 80 m spacing.

| Spacing (m) | Period (s) | Cutoff (m/s) | Gain on a near miss (s) | Gain on a near catch (s) |
| ---: | ---: | ---: | ---: | ---: |
| 60 | 90 | 1.537 | 12.26 | 3.07 |
| 80 | 90 | 2.042 | 9.96 | 2.28 |
| 100 | 90 | 2.548 | 8.41 | 1.70 |
| 80 | 105 | 1.698 | 11.87 | 2.71 |
| 80 | 120 | 1.453 | 13.77 | 3.14 |

The columns compare speeds that put the earliest arrival 0.05 s late or early after a phase-zero start. Gain is the average **whole-trip** time saved by allowing voluntary waits over taking the available sidewalk when crossing would require standing still. Both walkers can choose their route and adjust pace after the midpoint reveal.

- A predicted closing falls within the speed sweep on 193 of the 205 grids. On all 193, the last sampled speed before a closing gives the highest gain, followed by the largest drop. There are 127 peaks at a half-cycle and 66 one cycle later. The prediction that ignores the midpoint speed increase misses all 193 drops at 0.04 m/s resolution.
- Across [46 finer comparisons](results/timing_probes.csv), the median drop across that 0.10 s interval goes from **8.56 s** under perfect timing to **0.35 s** with 1 s of Gaussian noise per block and **0.06 s** with 5 s. Both policies account for noise here. Independent lights give less than 0.003 s change in every pair.
- The [close-up around 2 m/s](results/timing_zoom.csv) also tests rules that assume perfect coordination. At 1 s of noise and the same 0.783 s near miss as in the original experiment, the waiting rule loses time in 22 of 29 first-window cases and none of the 17 later-window cases. The noisy calculations use 16,384 phase samples.

![Timing noise smooths the sharp change in waiting value, while decisions based on perfect coordination can lose time](results/timing_noise.png)

These results depend on exact countdowns, a sharp WALK cutoff and a common base pace. The peak locations are predictions for this synthetic trip. Real signal schedules, reaction times and variable speeds could shift or broaden them.

### Reproduce the timing experiment

```sh
uv run --extra notebook jupyter lab resonance.ipynb
uv run python -m nyc_walker --blocks 60 80 100 --cycles 75 90 105 --sweep 1.4 1.6 1.8 2.0 --noise 0 1 5 --csv timing.csv
```

```python
from nyc_walker import Model, timing_sweep, walk_cutoff

wave = Model(pattern="wave", lag=8)
print(walk_cutoff(wave))                 # first southbound closing
print(walk_cutoff(wave, "N", window=1)) # next cycle going north
print(timing_sweep([60, 80], [90, 120], [1.4, 2.0], model=wave, lag_sds=[0, 1, 5]))
```

The notebook loads the published runs by default. Set `recompute = True` to regenerate them. The sweep keeps the supplied crossing width and lag fixed. `fast_cycles` is the fastest one-block phase advance in cycles, using the base speed at both intersections. The trip solver still honors local speed overrides. `gain_cycles` is the trip gain divided by the period.

## Milestone 3 · Noisy coordinated lights

How much of the benefit of waiting survives when the lights along an avenue are only approximately coordinated? The [full sweep](results/noise_sweep.csv) includes 972 combinations of speed, noise and policy assumptions.

On the 86th and Third to 82nd and First trip, the option to wait still pays at every noise level tested when **both** walkers adjust their decision rules for the noise. Its value approaches the independent-light result, about 1.5–2.2 seconds per trip across these speeds. The approach can be nonmonotonic. At 1.0 m/s, the gain drops to about 0.62 s at 16 s of noise, then rises toward 1.51 s.

![Expected time saved by allowing waits at six walking speeds under two assumptions about signal coordination](results/noisy_waves.png)

The first three numerical columns are seconds saved **per trip** relative to taking an open sidewalk when a crossing would require a standing wait. Both walkers can still change direction elsewhere, and both use the same pacing and visibility rules. The last two columns measure **timing noise per block**, in seconds of standard deviation.

| Speed (m/s) | Perfect wave | 5 s noise | 20 s noise | Noise that halves the gain | First loss with perfect-wave rules |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | 5.30 | 2.76 | 0.74 | 5.2 | 4.8 |
| 1.2 | 2.64 | 2.39 | 1.81 | None through 60 | None through 60 |
| 1.4 | 6.54 | 6.55 | 2.97 | 18.2 | 30.7 |
| 1.6 | 8.58 | 8.34 | 3.50 | 16.3 | 18.0 |
| 1.8 | 9.23 | 7.37 | 3.60 | 14.4 | 6.1 |
| 2.0 | 9.87 | 4.87 | 3.54 | 4.6 | 0.8 |

The last column changes the assumption. Both walkers keep applying their own zero-noise policies while reacting to the countdowns they actually see. With these rules at 2.0 m/s, waiting starts losing near 0.8 s of noise and recovers around 20 s. The simulated timing is unusually sensitive at this speed. A walker who starts south at the beginning of WALK and quickens pace at the next midpoint can miss the following WALK by just 0.78 s. Changing the mean lag by one second can flip the result.

### Reproduce the noise experiment

```sh
uv run --extra notebook jupyter lab noisy_waves.ipynb
uv run python -m nyc_walker --sweep 1 1.2 1.4 1.6 1.8 2 --noise 0 1 5 10 20 40 60 --bins 8192
uv run python -m nyc_walker --speed 2 --noise 0 0.5 1 3 5 --assume-perfect
```

```python
from nyc_walker import Model, noise_sweep, noise_trials

wave = Model(pattern="wave", lag=8, speed=1.4)
print(noise_sweep([1.0, 1.4, 2.0], [0, 1, 5, 10, 20], model=wave, bins=8192))
sample = noise_trials(5, model=wave, trials=20_000, seed=3007)
print(sample.wait_gain_s.mean(), sample.wait_gain_s.sem())
```

- Each avenue begins at an independent uniform phase. Each step north adds a delay of 8 s plus an independent Gaussian error. The error SD is the noise level. Offsets accumulate spatially, wrap on a 90 s clock and stay fixed within a trial. Each pair of walkers shares the realization. Errors can reverse the order of neighboring lights. The countdown itself is exact once it becomes visible.
- The walker sees the upcoming signal at the sidewalk midpoint. A new avenue has a fresh phase. A new signal on the same avenue has a conditional phase distribution centered on the original wave prediction. The policy averages over this unknown error before choosing a sidewalk. A second crossing at the current junction uses the same clock.
- Zero noise uses the original exact solver. For positive noise, a circular convolution applies the wrapped Gaussian transition to the next midpoint's value function. The published run uses 8,192 phase samples. The notebook checks resolution and validates selected estimates against paired forward trials.
- `wait_gain_s = turn_s - adaptive_s`. Positive numbers favor allowing waits. `independent_s` evaluates the same policy assumptions on independent lights. `excess_s` subtracts that reference. The half-gain column above uses the full initial benefit. The notebook also measures when half the extra benefit above the independent reference is gone.
- `assume_perfect=True` holds the decision rules fixed, including their reactions to local observations. The usual `Policy` and `speed_sweep` APIs still describe the zero-noise model. Use `noise_sweep` for integrated comparisons and `noise_trials` for paired walks with spatial noise.

## Milestone 2 · Wait or turn

At the northeast corner of **E 85th and Second**, imagine walking south toward E 82nd and First. You can wait to cross 85th or walk east along it now. At 1.4 m/s, wait if the red has less than **14.74 seconds** left under independent signals, or **24.69 seconds** under the northbound wave. With 20 seconds left, the two models recommend opposite moves. These limits are conditional on that corner, heading, destination and timing law.

For the whole trip from the northwest corner of E 86th and Third to the southeast corner of E 82nd and First, the following are expected seconds saved against the best fixed route at **each** speed. The last two columns isolate how much of that gain comes from the option to stand at a red when taking a sidewalk is possible.

| Speed (m/s) | Independent, total | Wave, total | Independent, waiting | Wave, waiting |
| ---: | ---: | ---: | ---: | ---: |
| 1.0 | 71.01 | 42.47 | 1.51 | 5.30 |
| 1.2 | 72.14 | 45.70 | 1.77 | 2.64 |
| 1.4 | 72.91 | 40.48 | 1.95 | 6.54 |
| 1.6 | 73.43 | 34.35 | 2.06 | 8.58 |
| 1.8 | 73.80 | 27.37 | 2.12 | 9.23 |
| 2.0 | 74.07 | 16.30 | 2.16 | 9.87 |

At 1.4 m/s on the wave, the best fixed path averages 432.28 s. The optimized policy that takes the sidewalk whenever the crossing would require waiting averages 398.35 s. Allowing voluntary waits gets the mean down to 391.81 s. The restricted policy may still wait at corners with no onward sidewalk and adjust pace on the approach.

The **wave-aware** policy knows the synthetic phase relationship along the current avenue. It cannot read a neighboring clock in advance. A second walker assumes fresh phases even when facing the wave. In 20,000 shared trials at 1.4 m/s, that walker still saved 36.17 s on average versus the best fixed route. See the notebook for paired uncertainty and comparisons.

### Reproduce the comparison

```sh
uv run --extra notebook jupyter lab wait_or_turn.ipynb
uv run python -m nyc_walker --pattern wave --sweep 1 1.2 1.4 1.6 1.8 2 --csv speeds.csv
uv run python -m nyc_walker --pattern independent --speed 1.4 --waits --csv corners.csv
```

```python
from nyc_walker import Corner, Model, Policy, Trip, paired_trials, speed_sweep

trip = Trip()  # 86th & Third NW to 82nd & First SE
model = Model(pattern="wave", speed=1.4, lag=8)
policy = Policy(trip, model)
here = Corner(85, "Second", "NE")
print(policy.decide(here, walk="EW", countdown=20))  # S
print(policy.action_costs(here, phase=70))  # cycle starts at N/S WALK
intervals = policy.wait_intervals()
print(intervals[intervals.corner == here])
print(speed_sweep([1., 1.4, 1.8], trip, model))
print(paired_trials(trip, model, trials=20_000, seed=2026).saved_s.describe())
```

### How the policy works

- The state is a corner, the phase on that intersection's clock, and whether the walker is at the curb or the midpoint approaching it. Every edge reduces Manhattan distance, so backward induction solves this finite Markov decision process.
- At the curb, choose the step minimizing elapsed time plus expected time left. At the midpoint, evaluate the same choices including their approach pace. The intended next step determines the second-half pace under the original rules. The walker follows the committed sidewalk to the curb before changing direction.
- A new independent clock has uniform phase at first sight. For the wave, this reset occurs on entering a different avenue. On a linked clock, phase advances according to elapsed time and the signed offset between streets. Neither solver nor walker gets a map of realized offsets.
- Time to go is piecewise affine in phase. The solver propagates each interval across signal changes, splits at action-cost intersections and integrates the lowest cost over a uniform departure phase. `wait_intervals()` reports the open ranges of remaining red where waiting, taking the sidewalk or either is optimal. Use `decide()` at a boundary. The table covers corners with one crossing and one sidewalk, while the solver also handles two crossings, two sidewalks and forced moves.
- `best_fixed()` keeps whole route continuations. It discards a continuation only when another covers it for every phase and both entry modes, or when a fresh clock makes only the mean relevant. It optimizes over all monotone paths, independently of the Monte Carlo candidate limit. Tied optima return one representative. Large correlated grids can require many continuations.
- `speed_sweep()` reports integrated means. `turn_s` uses the reoptimized restricted policy, `saved_s = fixed_s - adaptive_s`, and `wait_gain_s = turn_s - adaptive_s`. `paired_trials()` replays on shared clocks and returns the adaptive path, actual voluntary waiting time, and results for the independent policy. Individual walks can lose time despite a better mean.

## Milestone 1 · Fixed routes

Walk from the **northwest corner of E 86th and Third** to the **southeast corner of E 82nd and First**. All 2,002 monotone routes cover 504 m including eight crossings. The original notebook ranked them on 1,000 shared signal draws per scenario (seed 42). It then compared the following three fixed paths on 10,000 fresh draws (seed 43).

| Route | Independent lights | Northbound wave |
| --- | ---: | ---: |
| Zigzag via 85th and 84th | 452.37 s | 432.66 s |
| All the way east, then south | 453.04 s | 513.40 s |
| All the way south, then east | 453.06 s | 515.16 s |

Under independent lights, 180 routes tie at an integrated mean of 453.22 seconds. The apparent lead of the fastest sampled route is consistent with selection noise. Crossing both axes at the same junction tends to cost time because the second light is often red when the first crossing ends.

With the synthetic wave at 1.4 m/s, one of the top routes heads south to 85th, east to Second, south to 84th, east to First and south to 82nd. The paired savings over going east first average 80.74 seconds (approximate 95% interval 79.71–81.78 s). At 1.0 m/s the order reverses and east first saves about 15 seconds. These are model results. Actual NYC geometry and signal timings have not been measured.

## Run it

Python 3.10+ with NumPy and pandas. From the repository root using uv, run

```sh
uv run python -m nyc_walker
uv run python -m nyc_walker --pattern wave --local 85,Third,1.1 --csv ranking.csv
uv run --extra notebook jupyter lab upper_east_side.ipynb
uv run python -m unittest discover -s tests -v
```

Alternatively, install with `python -m pip install -e '.[notebook]'` inside a virtual environment and omit the uv prefixes. Use `python -m nyc_walker --help` for the CLI options.

```python
from dataclasses import replace
from nyc_walker import Corner, Model, Trip, compare_paths, rank_routes

trip = Trip(Corner(86, "Third", "NW"), Corner(82, "First", "SE"))
model = Model(speed=1.4, speeds={(85, "Third"): 1.1}, pattern="wave", lag=8)
study = rank_routes(trip, model, trials=1_000, seed=42)
print(study.exhaustive, study.ranking.head())
print(study.replay(trial=4).round(2))

h, v = trip.moves
choices = [study.ranking.iloc[0].path, h + v, v + h]
for pace in (1.0, 1.4, 1.8):
    print(compare_paths(choices, trip, replace(model, speed=pace), trials=10_000, seed=43))
```

## Reading the model

- The grid spans E 60th through E 100th, inclusive, with Fifth, Madison, Park, Lexington, Third, Second, First and York. All intersections exist in the model, even where real streets end. Each has NW, NE, SW and SE corners. Default center spacing is 80 m along both axes, with a 12 m crossing and 68 m of sidewalk.
- Each letter of a path is one graph edge. From the NW corner, `SS` crosses south and then follows the sidewalk to the next intersection. Only steps toward the destination are allowed. Turning along the sidewalk needs no signal. Crossing perpendicular streets at one junction uses the same running signal clock.
- An intersection's speed controls its incoming sidewalks and its crossings. At departure the current light is visible. The next countdown is revealed halfway down the committed sidewalk. A walker at Third and 86th cannot consult 85th and Third and 86th and Second before choosing a block.
- On the second half, the walker speeds up if that catches an earlier WALK window. If waiting is unavoidable, the walker slows down to reach the opening, within bounds. Otherwise the walker keeps normal pace. Bounds default to 85–115% of local speed. Use `pace_bounds=(1, 1)` or `--steady` to disable adjustment. No midblock turnarounds or crossing sprints.
- Each 90 s cycle allows north–south starts for the first 45 s and east–west starts for the remaining 45 s. Once started, a crossing can finish after the change. There are no clearance intervals, traffic conflicts, crowd interactions or jaywalking in this model.
- `independent` draws a uniform starting phase per junction. `synchronized` uses one clock across the grid. `wave` draws one offset per avenue and delays the cycle start by `lag` seconds per block north. These schedules belong to the simulation. Pace decisions see only local observations.
- With H horizontal and V vertical curb or sidewalk steps there are binomial(H + V, H) monotone paths. Above `limit` (default 5,000), the model keeps the two axis-first extremes and samples distinct remaining paths uniformly using `route_seed`. Check `study.exhaustive` before interpreting a rank. The trial seed is separate.

## Reading the output

| Column | Meaning |
| --- | --- |
| `mean_s`, `p90_s` | Mean and 90th percentile of elapsed time in seconds |
| `wait_s` | Mean time standing at a red light, excluding slower walking |
| `se_s` | Standard error of the sample mean for one fixed path |
| `double_crossings` | Junctions where the walker crosses both axes in one visit |
| `integrated_s` | Independent-light mean calculated by integrating over arrival phase |
| `delta_s` | Paired mean time minus the first path's time in `compare_paths` |
| `lower_s`, `upper_s` | Approximate 95% interval for that paired difference |

For independent lights, a monotone path reaches each new junction with a uniform phase. The code splits a visit at the phases where a pace choice or WALK state can change. Between those boundaries elapsed time is affine in phase, so the midpoint of each interval gives its mean. Both crossings at a junction stay together in this calculation. The original ranking reports only simulation results for coordinated patterns. The Markov solver also tracks correlated phases and can integrate those patterns.
