"""CPU launcher for the MultiWOZ benchmark, order regressions and dialogue console."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true", help="Record all local model decisions again")
    p.add_argument("--no-web", action="store_true")
    p.add_argument("--port", type=int, default=8767)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
        LOKY_MAX_CPU_COUNT="2",
        PYTHONUTF8="1",
    )

    def call(module, *options):
        print("Running", module, *options, flush=True)
        subprocess.run([sys.executable, "-m", module, *options], cwd=root, env=env, check=True)

    live = ["--live"] if args.live else []
    call("journey.source")
    if args.live:
        call("journey.infer")
    call("journey.study")
    call("agent_eval.score_dialogues")
    call("journey.balanced", *live)
    call("journey.plan_eval", *live)
    call("journey.plan_eval", "--compact", *live)
    call("journey.plot")
    call("field_agent.sequence_study")
    call("unittest", "discover", "-s", "journey_tests")
    if not args.no_web:
        call("journey.app", "--port", str(args.port), *live)


if __name__ == "__main__":
    main()
