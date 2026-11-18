"""Seal, validate and select immutable task bundles without touching running files."""

from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import fcntl
import shutil
import tempfile

from framework.methodology.state import VERSION, digest, identifier, inventory, read_json, write_json
from framework.training.governance import verify_models


def seal(bundle, descriptor):
    release_id = identifier(descriptor["release_id"])
    verify_models(descriptor["models"])
    paths = [path for path in bundle.rglob("*") if path.is_symlink()]
    if paths:
        raise ValueError("Release bundles cannot contain symlinks")
    artifacts = inventory(bundle)
    artifacts = {
        name: {"sha256": checksum, "id": f"sha256:{checksum}", "version": release_id,
               "origin": descriptor.get("artifact_origins", {}).get(name, "release bundle"),
               "release": release_id, "location": name}
        for name, checksum in artifacts.items()
        if name != "manifest.json" and "__pycache__" not in PurePosixPath(name).parts
    }
    result = {**descriptor, "framework_version": VERSION, "artifacts": artifacts}
    write_json(bundle / "manifest.json", result)
    return result


def verify(bundle):
    if any(path.is_symlink() for path in bundle.rglob("*")):
        raise ValueError("Release bundles cannot contain symlinks")
    manifest = read_json(bundle / "manifest.json")
    identifier(manifest["release_id"])
    verify_models(manifest["models"])
    actual = {
        name: checksum for name, checksum in inventory(bundle).items()
        if name != "manifest.json" and "__pycache__" not in PurePosixPath(name).parts
    }
    expected = {name: artifact["sha256"] for name, artifact in manifest["artifacts"].items()}
    if actual != expected:
        raise ValueError("Bundle inventory differs from the sealed manifest")
    return manifest


def install(bundle, store):
    manifest = verify(bundle)
    destination = store / manifest["release_id"]
    store.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if manifest != verify(destination):
            raise FileExistsError(destination)
        return destination
    with tempfile.TemporaryDirectory(dir=store) as staging:
        copy = Path(staging) / "bundle"
        shutil.copytree(bundle, copy, ignore=shutil.ignore_patterns("__pycache__", ".gitkeep", "*.pyc"))
        verify(copy)
        try:
            copy.rename(destination)
        except OSError:
            if not destination.is_dir() or manifest != verify(destination):
                raise
    return destination


def select(store, release_id, decision, *, rollback=False):
    with (store / ".stable.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _select(store, release_id, decision, rollback)


def _select(store, release_id, decision, rollback):
    destination = store / identifier(release_id)
    manifest = verify(destination)
    pointer = store / "stable.json"
    previous = read_json(pointer) if pointer.exists() else None
    if rollback:
        if previous is None or release_id not in previous["history"]:
            raise ValueError("Rollback requires a previously promoted release")
    elif (
        not decision.get("approved") or decision.get("release_id") != release_id
        or decision.get("manifest_sha256") != digest(destination / "manifest.json")
        or decision.get("compared_to") != (previous["release_id"] if previous else None)
        or not decision.get("gates") or not all(value is True for value in decision["gates"].values())
    ):
        raise ValueError("Promotion requires approval against the active release and passing task gates")
    history = [release_id] + [item for item in (previous["history"] if previous else []) if item != release_id]
    write_json(pointer, {
        "release_id": manifest["release_id"], "history": history, "rollback": rollback,
        "previous": previous["release_id"] if previous else None, "decision": decision,
        "at": datetime.now(timezone.utc).isoformat(),
    })
    return destination
