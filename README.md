# NYC Walker

How much time can a pedestrian save by turning instead of waiting at a light? The first experiment establishes a baseline by **ranking fixed routes before departure**. The walker can adjust pace after seeing a countdown. The choice of where to turn stays fixed throughout each walk.

Open [the worked notebook](upper_east_side.ipynb) for the route diagrams, a walking-speed sweep, holdout comparisons and a replay of what the walker saw. Everything here uses a synthetic square grid and synthetic lights.

## First result

Walk from the **northwest corner of E 86th and Third** to the **southeast corner of E 82nd and First**. All 2,002 monotone routes cover 504 m including eight crossings. We ranked them on 1,000 shared signal draws per scenario (seed 42). We then compared the following three fixed paths on 10,000 fresh draws (seed 43).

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

For independent lights, a monotone path reaches each new junction with a uniform phase. The code splits a visit at the phases where a pace choice or WALK state can change. Between those boundaries elapsed time is affine in phase, so the midpoint of each interval gives its mean. Both crossings at a junction stay together in this calculation. Coordinated patterns break the independent-arrival assumption, so only simulation results are reported for them.

## Milestone 1 · Fixed routes

Complete. The experiment covers enumeration, paired signal draws, midpoint observations, local walking speeds, bounded pace changes, replay and validation against analytic waits. The next research question is how much an adaptive policy can improve on this baseline when it can choose between crossing and turning at a corner.
