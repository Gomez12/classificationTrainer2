"""Run versioned experiment commands under a persistent session time budget."""

from datetime import datetime, timezone
import os
import signal
import subprocess
import sys
from time import monotonic

from framework.methodology.state import ROOT, VERSION, digest, identifier, read_json, write_json
from framework.training.governance import verify_models


def now():
    return datetime.now(timezone.utc).isoformat()


def run(task, config, session_id, budget_seconds=10800, review_seconds=900, *,
        authorized_budget_seconds=None, run_limit_seconds=None, wall_deadline=None):
    experiment = identifier(config["id"])
    session_id = identifier(session_id)
    if budget_seconds <= 0 or review_seconds <= 0 or (run_limit_seconds is not None and run_limit_seconds <= 0):
        raise ValueError("Experimental limits must be positive")
    if budget_seconds > 10800 and authorized_budget_seconds != budget_seconds:
        raise ValueError("An experimental budget beyond three hours requires a matching user-authorized limit")
    if wall_deadline is not None and wall_deadline.utcoffset() is None:
        raise ValueError("The experiment deadline must include a time zone")
    verify_models(config.get("models", []))
    state = read_json(task / "TASK_STATE.json")
    if digest(task / "TASK_SPEC.md") != state["spec_sha256"]:
        raise ValueError("Version and assess the task specification change before running experiments")
    journal = task / "experiments/runs"
    path = journal / f"{experiment}.json"
    def command_argument(arg):
        if arg.startswith("{root}/"):
            return str(ROOT / arg.removeprefix("{root}/"))
        return arg.replace("{python}", sys.executable).replace("{root}", str(ROOT))

    command = [command_argument(arg) for arg in config["command"]]
    record = {
        **config, "session_id": session_id, "framework_version": VERSION,
        "task_version": state["task_version"], "spec_sha256": state["spec_sha256"],
        "session_budget_seconds": budget_seconds, "authorized_budget_seconds": authorized_budget_seconds,
        "run_limit_seconds": run_limit_seconds,
        "started_at": now(), "status": "running", "elapsed_seconds": 0, "reviews": [],
    }
    if wall_deadline is not None:
        record["wall_deadline"] = wall_deadline.isoformat()
    session_lock = journal / ".active.lock"
    with session_lock.open("a") as lock:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spent = 0
        for item in journal.glob("*.json"):
            previous = read_json(item)
            if previous.get("session_id") == session_id:
                if previous["status"] == "running":
                    raise ValueError("Reconcile the previous interrupted run before continuing this session")
                spent += previous["elapsed_seconds"]
        remaining = budget_seconds - spent
        if remaining <= 0:
            raise TimeoutError("Session experimental budget exhausted")
        if run_limit_seconds is not None:
            remaining = min(remaining, run_limit_seconds)
        if path.exists():
            raise FileExistsError(path)
        write_json(path, record)
        with (journal / f"{experiment}.log").open("x") as output:
            start = monotonic()
            child = None
            try:
                if wall_deadline is not None and datetime.now(timezone.utc) >= wall_deadline:
                    record["status"] = "wall_deadline_reached"
                    return record
                child = subprocess.Popen(command, cwd=task, stdout=output,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                next_review = review_seconds
                while True:
                    elapsed = monotonic() - start
                    until_deadline = ((wall_deadline - datetime.now(timezone.utc)).total_seconds()
                                      if wall_deadline is not None else float("inf"))
                    if until_deadline <= 0:
                        record["status"] = "wall_deadline_reached"
                        break
                    if elapsed >= remaining:
                        record["status"] = "budget_exhausted"
                        break
                    try:
                        wait_time = min(remaining, next_review) - elapsed
                        if wall_deadline is not None:
                            wait_time = min(wait_time, until_deadline, 5)
                        code = child.wait(timeout=max(0.001, wait_time))
                    except subprocess.TimeoutExpired:
                        if monotonic() - start >= next_review:
                            record["reviews"].append({"at": now(), "elapsed_seconds": round(monotonic() - start, 3)})
                            record["elapsed_seconds"] = round(monotonic() - start, 3)
                            write_json(path, record)
                            next_review += review_seconds
                        continue
                    record.update(exit_code=code, status="completed" if code == 0 else "failed")
                    break
            except BaseException as error:
                record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                              failure=type(error).__name__)
                raise
            finally:
                if child is not None and child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                record.update(elapsed_seconds=round(monotonic() - start, 3), finished_at=now())
                write_json(path, record)
    return record
