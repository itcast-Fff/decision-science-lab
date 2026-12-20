"""Reproduce the analyst, experiment and evaluation projects on CPU."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live",
        action="store_true",
        help="Re-run local Qwen inference, overwriting recorded calls",
    )
    parser.add_argument(
        "--orders", action="store_true", help="Rebuild Olist aggregates from the original ZIP"
    )
    parser.add_argument("--no-web", action="store_true", help="Exit after validation")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    env = {
        **os.environ,
        "LOKY_MAX_CPU_COUNT": "2",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "PYTHONUTF8": "1",
    }

    def run(*cmd):
        start = time.monotonic()
        print("Running", " ".join(cmd), flush=True)
        subprocess.run([sys.executable, *cmd], cwd=root, env=env, check=True)
        print(f"{cmd[-1]} finished in {time.monotonic() - start:.1f}s", flush=True)

    def execute(name):
        run("-m", name)

    if args.orders:
        run("delivery_risk/prepare.py")
        execute("delivery_risk.diagnose")
    execute("experiment_lab.study")
    execute("report_rag.study")
    execute("report_rag.plot")
    if args.live:
        execute("field_agent.router")
        execute("agent_eval.infer")
    execute("field_agent.study")
    execute("agent_eval.study")
    execute("agent_eval.plot")
    run("-m", "unittest", "discover", "-s", "lab_tests")
    if not args.no_web:
        run("workbench.py", *(["--live"] if args.live else []))


if __name__ == "__main__":
    main()
