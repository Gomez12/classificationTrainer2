"""Close a running supplier-input session and record its aggregate results locally."""

import argparse
from datetime import datetime, timedelta, timezone
import os
import subprocess
import sys
from time import sleep

from dirty_trial import ROOT, TASK
from framework.experiments.runner import now
from framework.methodology.state import identifier, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--commit", action="store_true", help="Commit this session's tracked files locally")
    args = parser.parse_args()
    session = identifier(args.session)
    journal = TASK / "experiments/runs" / f"{session}.json"
    directory = ROOT / ".artifacts" / session
    marker = directory / "supervisor.json"
    run = read_json(journal)
    deadline = datetime.fromisoformat(run["started_at"]) + timedelta(seconds=run["budget_seconds"] + 30)
    supervisor = {"session": session, "pid": os.getpid(), "status": "waiting", "started_at": now()}
    write_json(marker, supervisor)
    try:
        while run["status"] == "running":
            if datetime.now(timezone.utc) > deadline:
                progress = read_json(directory / "progress.json")
                run.update(
                    status="completed" if progress["status"] in {"completed", "sample_budget_exhausted"} else "interrupted",
                    elapsed_seconds=progress["elapsed_seconds"], finished_at=progress["updated_at"],
                    runner_recovery="The journal did not close at the deadline. Restored its terminal state from the durable progress snapshot.",
                )
                write_json(journal, run)
                break
            sleep(10)
            run = read_json(journal)
        tools = TASK / "tools"
        subprocess.run([sys.executable, str(tools / "finish_dirty_trial.py"), session], cwd=ROOT, check=True)
        subprocess.run([sys.executable, str(tools / "report.py")], cwd=ROOT, check=True)
        if args.commit:
            relative = TASK.relative_to(ROOT)
            files = [str(relative / name) for name in (
                "TASK_STATE.json", "deliverables/CurrentState/index.html",
                f"deliverables/CurrentState/session-{session}.html",
                f"experiments/configs/{session}.json", f"experiments/runs/{session}.json",
                f"experiments/sessions/{session}-sources.json", f"experiments/sessions/{session}-start.json",
                f"experiments/evaluations/{session}.json",
                "tests/test_dirty_adapters.py", "tools/dirty_adapters.py", "tools/dirty_trial.py",
                "tools/finish_dirty_trial.py", "tools/report.py", "tools/watch_dirty_trial.py",
            )]
            subprocess.run(["git", "add", "--", *files], cwd=ROOT, check=True)
            subprocess.run(["git", "diff", "--cached", "--check", "--", *files], cwd=ROOT, check=True)
            subprocess.run(["git", "commit", "--only", "-m",
                            "Record 30-minute supplier-input trial", "--", *files], cwd=ROOT, check=True)
        supervisor.update(status="completed", finished_at=now())
    except Exception as exception:
        supervisor.update(status="failed", error=f"{type(exception).__name__}: {exception}", finished_at=now())
        raise
    finally:
        write_json(marker, supervisor)


if __name__ == "__main__":
    main()
