"""Usage: python run.py [growth|search|moderation|all]."""
import argparse
from importlib import import_module
from threadpoolctl import threadpool_limits

PROJECTS = ("growth", "search", "moderation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", default="all", choices=(*PROJECTS, "all"))
    args = parser.parse_args()
    for project in PROJECTS if args.project == "all" else (args.project,):
        module = import_module(f"{project}.study")
        with threadpool_limits(limits=1):
            module.run()


if __name__ == "__main__":
    main()
