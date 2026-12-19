"""Small CLI for running a notebook experiment from the repository root."""
import argparse

from . import Corner, Model, Policy, Trip, noise_sweep, rank_routes, speed_sweep, timing_sweep


def parse_corner(text):
    try:
        street, avenue, side = text.split(",")
        return Corner(int(street), avenue, side)
    except ValueError as err:
        raise argparse.ArgumentTypeError("Expected e.g. 86,Third,NW") from err


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=parse_corner, default=Trip().start)
    p.add_argument("--end", type=parse_corner, default=Trip().end)
    p.add_argument("--speed", type=float, default=1.4, help="m/s")
    p.add_argument("--local", action="append", default=[], metavar="85,Third,1.2",
                   help="override approach and crossing speed, repeatable")
    p.add_argument("--steady", action="store_true", help="disable midpoint pace adjustment")
    periods = p.add_mutually_exclusive_group()
    periods.add_argument("--cycle", type=float, default=90, help="seconds")
    periods.add_argument("--cycles", type=float, nargs="+", metavar="SECONDS",
                         help="compare wave periods with optional --blocks and --sweep")
    p.add_argument("--share", type=float, default=0.5, help="fraction open to N/S starts")
    lengths = p.add_mutually_exclusive_group()
    lengths.add_argument("--block", type=float, default=80, help="centerline spacing in meters")
    lengths.add_argument("--blocks", type=float, nargs="+", metavar="METERS",
                         help="compare wave block lengths with optional --cycles and --sweep")
    p.add_argument("--pattern", choices=("independent", "synchronized", "wave"),
                   help="default independent, or wave with --noise, --blocks or --cycles")
    p.add_argument("--lag", type=float, default=8, help="wave delay per block north in seconds")
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=5000, help="maximum routes to test")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--sweep", type=float, nargs="+", metavar="MPS",
                      help="compare fixed and adaptive means at each speed")
    mode.add_argument("--waits", action="store_true",
                      help="report wait versus turn intervals at the chosen speed")
    p.add_argument("--noise", type=float, nargs="+", metavar="SD",
                   help="SDs in seconds for wave lag errors, optionally paired with --sweep")
    p.add_argument("--assume-perfect", action="store_true",
                   help="apply the clean-wave policies at each --noise level")
    p.add_argument("--bins", type=int, default=4096, help="phase grid resolution for --noise")
    p.add_argument("--csv", help="save the full output table")
    args = p.parse_args()
    if args.assume_perfect and not args.noise:
        p.error("--assume-perfect requires --noise")
    timing = args.blocks or args.cycles
    if (args.noise or timing) and args.waits:
        p.error("--waits requires a single block length and period with no noise")
    if not args.pattern:
        args.pattern = "wave" if args.noise or timing else "independent"
    trip = Trip(args.start, args.end)
    try:
        local = {}
        for override in args.local:
            street, avenue, speed = override.split(",")
            local[int(street), avenue] = float(speed)
        model = Model(speed=args.speed, speeds=local, cycle=args.cycle, ns_share=args.share,
                      lag=args.lag, block_m=args.block, pattern=args.pattern,
                      pace_bounds=(1, 1) if args.steady else Model().pace_bounds)
        if timing or args.noise or args.sweep or args.waits:
            if timing:
                table = timing_sweep(args.blocks or [args.block], args.cycles or [args.cycle],
                                     args.sweep or [args.speed], trip, model,
                                     lag_sds=args.noise or [0.], bins=args.bins,
                                     assume_perfect=args.assume_perfect)
            elif args.noise:
                table = noise_sweep(args.sweep or [args.speed], args.noise, trip, model,
                                    bins=args.bins, assume_perfect=args.assume_perfect)
            elif args.sweep:
                table = speed_sweep(args.sweep, trip, model)
            else:
                table = Policy(trip, model).wait_intervals()
                table["corner"] = table.corner.map(lambda c: f"{c.street} {c.avenue} {c.side}")
            print(f"Synthetic {model.pattern} lights | phase-integrated policy")
            print(table.round(3).to_string(index=False))
            if args.csv:
                table.to_csv(args.csv, index=False)
            return
        print(f"Synthetic {model.pattern} lights | {args.trials:,} paired trials | "
              f"{min(args.limit, trip.count):,} of {trip.count:,} paths", flush=True)
        study = rank_routes(trip, model, trials=args.trials, seed=args.seed, limit=args.limit)
    except ValueError as error:
        p.error(str(error))
    print(study.ranking.head(10).round(3).to_string())
    if "integrated_s" in study.ranking:
        means = study.ranking.integrated_s.round(3)
        print(f"Best integrated mean: {means.min():.3f} s shared by "
              f"{(means == means.min()).sum()} evaluated paths at 1 ms precision")
    if args.csv:
        study.ranking.to_csv(args.csv)


if __name__ == "__main__":
    main()
