"""Teacher workspace commands."""

import argparse
import json
from pathlib import Path

from framework.experiments.runner import run
from framework.methodology.state import evolve, initialize, prepare, read_json, task_path
from framework.release_management.releases import install, select, verify


def main():
    parser = argparse.ArgumentParser(prog="python -m framework")
    commands = parser.add_subparsers(dest="action", required=True)
    new = commands.add_parser("new")
    new.add_argument("task")
    new.add_argument("version")
    new.add_argument("title")
    new.add_argument("specification", type=Path)
    start = commands.add_parser("prepare")
    start.add_argument("task")
    change = commands.add_parser("evolve")
    change.add_argument("task")
    change.add_argument("version")
    change.add_argument("decision", type=Path)
    launch = commands.add_parser("run")
    launch.add_argument("task")
    launch.add_argument("configuration", type=Path)
    launch.add_argument("--session", required=True)
    launch.add_argument("--budget-seconds", type=int, default=10800)
    inspect = commands.add_parser("verify")
    inspect.add_argument("bundle", type=Path)
    register = commands.add_parser("install")
    register.add_argument("bundle", type=Path)
    register.add_argument("store", type=Path)
    promote = commands.add_parser("promote")
    promote.add_argument("store", type=Path)
    promote.add_argument("release")
    promote.add_argument("decision", type=Path)
    rollback = commands.add_parser("rollback")
    rollback.add_argument("store", type=Path)
    rollback.add_argument("release")
    args = parser.parse_args()
    match args.action:
        case "new":
            result = str(initialize(args.task, args.version, args.title, args.specification.read_text()))
        case "prepare":
            result = prepare(task_path(args.task))
        case "evolve":
            result = evolve(task_path(args.task), args.version, read_json(args.decision))
        case "run":
            result = run(task_path(args.task), read_json(args.configuration), args.session, args.budget_seconds)
        case "verify":
            result = verify(args.bundle)
        case "install":
            result = str(install(args.bundle, args.store))
        case "promote":
            result = str(select(args.store, args.release, read_json(args.decision)))
        case "rollback":
            result = str(select(args.store, args.release, {"reason": "Explicit rollback"}, rollback=True))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
