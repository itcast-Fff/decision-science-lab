"""Run one or both CPU experiments, keeping the original three studies independent."""
import argparse
import time
from importlib import import_module
from threadpoolctl import threadpool_limits
from cpu_lab import THREADS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    projects=("recommender","sponsored_search")
    parser.add_argument("project",nargs="?",default="both",choices=(*projects,"both"))
    which=parser.parse_args().project
    for name in projects if which=="both" else [which]:
        module=import_module(name+".study")
        start=time.perf_counter()
        with threadpool_limits(limits=THREADS):
            module.run()
        print(f"{name} finished in {time.perf_counter()-start:.1f}s, CPU threads: {THREADS}",flush=True)


if __name__=="__main__":
    main()
