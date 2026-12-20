"""Run the optional sequence and multi-task extensions without changing the original studies."""

import argparse
import time
from threadpoolctl import threadpool_limits
from cpu_lab import configure, THREADS
from experiments.shared import paths, SEEDS, write_json, log


def run(name, quick):
    start = time.perf_counter()
    cache, out = paths(name, quick)
    seeds = SEEDS[:1] if quick else SEEDS
    if name == "recommender":
        from recommender import replay, challengers, report
        from experiments.plots import recommendation as plot

        configure()
        write_json(cache / "replay.json", replay.prepare(cache))
        replay.fit_sequences(cache, seeds)
        challengers.fit_all(cache, seeds)
    else:
        from sponsored_search import interest, report
        from experiments.plots import conversion as plot

        configure()
        interest.prepare(cache)
        interest.fit_all(cache, seeds)
    report.report(cache, out, seeds)
    plot(out)
    log(
        f"{name} / {len(seeds)} seeds / {time.perf_counter() - start:.1f}s / {THREADS} threads / {out}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "project", choices=["recommender", "sponsored_search", "both"], default="both", nargs="?"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Use seed 2026 only, writing results inside data/"
    )
    args = parser.parse_args()
    for name in ("recommender", "sponsored_search") if args.project == "both" else (args.project,):
        with threadpool_limits(limits=THREADS):
            run(name, args.quick)


if __name__ == "__main__":
    main()
