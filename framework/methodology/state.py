"""Persistent task identity, session inputs and source fingerprints."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


WORKSPACE = Path(__file__).resolve().parents[2]


class WorkspacePath(type(Path())):
    """Keep historical artifact receipts readable after a task moves its storage."""

    def __truediv__(self, other):
        if not isinstance(other, (str, os.PathLike)):
            return NotImplemented
        target = Path(self) / other
        if target.is_relative_to(WORKSPACE):
            parts = target.relative_to(WORKSPACE).parts
            if len(parts) >= 2 and parts[0] == ".artifacts":
                task = os.environ.get("CLASSIFICATION_TASK_ASSETS") if parts[1] == "models" else parts[1]
                if task and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", task):
                    assets = WORKSPACE / "tasks" / task / "assets"
                    if (assets / "sessions").is_dir():
                        store = "models" if parts[1] == "models" else "sessions"
                        target = assets.joinpath(store, *parts[2:])
        return WorkspacePath(target)


ROOT = WorkspacePath(WORKSPACE)
VERSION = (ROOT / "framework/VERSION").read_text().strip()
IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*\Z")


def identifier(value):
    if not IDENTIFIER.fullmatch(value):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(directory):
    return {
        path.relative_to(directory).as_posix(): digest(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and not path.is_symlink() and not path.name.startswith(".")
    }


def task_path(task_id):
    return ROOT / "tasks" / identifier(task_id)


def initialize(task_id, version, title, specification):
    task = task_path(task_id)
    task.mkdir(parents=True)
    (task / "TASK_SPEC.md").write_text(specification, encoding="utf-8")
    for name in (ROOT / "framework/templates/task-directories.txt").read_text().splitlines():
        folder = task / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ".gitkeep").touch()
    write_json(task / "TASK_STATE.json", {
        "task_id": task_id, "title": title, "task_version": version,
        "framework_version": VERSION, "spec_sha256": digest(task / "TASK_SPEC.md"),
        "stable_release": None, "candidate": None, "experiments": [], "datasets": {},
        "checkpoints": [], "evaluations": [], "known_problems": [], "unfinished_work": [],
        "next_steps": [], "sessions": [], "input_fingerprints": {}, "reference_fingerprints": {},
        "dataset_manifest_fingerprints": {}, "task_history": [],
    })
    index_path = ROOT / "PROJECT_INDEX.json"
    index = read_json(index_path) if index_path.exists() else {"tasks": {}}
    index["tasks"][task_id] = {"version": version, "status": "initialized", "path": f"tasks/{task_id}"}
    write_json(index_path, index)
    return task


def git(*args):
    process = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False)
    return process.stdout.strip() if process.returncode == 0 else None


def prepare(task):
    state = read_json(task / "TASK_STATE.json")
    inputs = inventory(task / "input")
    references = inventory(task / "references")
    datasets = {path.relative_to(task / "datasets").as_posix(): digest(path)
                for path in sorted((task / "datasets").rglob("*.manifest.json"))}
    specification = digest(task / "TASK_SPEC.md")
    changes = {
        name: sorted(key for key in set(current) | set(previous) if current.get(key) != previous.get(key))
        for name, current, previous in (
            ("inputs", inputs, state["input_fingerprints"]),
            ("references", references, state["reference_fingerprints"]),
            ("dataset_manifests", datasets, state.get("dataset_manifest_fingerprints", {})),
        )
    }
    return {
        "state": state, "changes": changes,
        "spec_changed": state["spec_sha256"] != specification,
        "comparable_by_fingerprint": not any(changes.values()) and state["spec_sha256"] == specification,
        "current_spec_sha256": specification, "input_fingerprints": inputs,
        "reference_fingerprints": references, "git_status": git("status", "--short"),
        "dataset_manifest_fingerprints": datasets,
        "recent_commits": git("log", "-5", "--oneline"),
        "incomplete_runs": [
            path.name for path in sorted((task / "experiments/runs").glob("*.json"))
            if read_json(path).get("status") in {"running", "interrupted", "budget_exhausted"}
        ],
    }


def evolve(task, version, decision):
    """Record a reviewed specification change while retaining existing releases and history."""
    state = read_json(task / "TASK_STATE.json")
    modified = digest(task / "TASK_SPEC.md")
    previous_versions = {item["version"] for item in state.get("task_history", [])}
    if version == state["task_version"] or version in previous_versions or modified == state["spec_sha256"]:
        raise ValueError("Task evolution requires a new task version and a changed specification")
    for field in ("affected_components", "dataset_compatibility", "evaluation_comparability", "reuse"):
        if field not in decision:
            raise ValueError(f"Missing compatibility assessment: {field}")
    state.setdefault("task_history", []).append({"version": state["task_version"],
                                                  "spec_sha256": state["spec_sha256"]})
    state.update(task_version=identifier(version), spec_sha256=modified, evolution_decision=decision)
    write_json(task / "TASK_STATE.json", state)
    index = read_json(ROOT / "PROJECT_INDEX.json")
    index["tasks"][state["task_id"]].update(version=version, status="specification-updated")
    write_json(ROOT / "PROJECT_INDEX.json", index)
    return state
