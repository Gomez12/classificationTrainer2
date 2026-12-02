"""Start one Teacher experiment with an explicit per-run review deadline."""

import argparse
from datetime import datetime
from pathlib import Path

from framework.experiments.runner import run
from framework.methodology.state import read_json, task_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-seconds", type=int, required=True)
    parser.add_argument("--deadline", type=datetime.fromisoformat)
    args = parser.parse_args()
    result = run(task_path("etimclassification"), read_json(args.config), "etim-hour-20261202",
                 budget_seconds=3600, run_limit_seconds=args.run_seconds, wall_deadline=args.deadline)
    print(result["status"], result["elapsed_seconds"])


if __name__ == "__main__":
    main()
