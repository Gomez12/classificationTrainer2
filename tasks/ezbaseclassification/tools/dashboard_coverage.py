"""Count catalog labels and supplier evidence used in measured work."""

from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

from framework.methodology.state import ROOT, digest, read_json
from framework.reporting.html import table


ARTIFACTS = ROOT / ".artifacts/ezbaseclassification"


def local_artifact(relative, checksum):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ARTIFACTS) or not path.is_file() or digest(path) != checksum:
        raise ValueError("Coverage evidence is unavailable by its registered fingerprint")
    return path


@lru_cache(maxsize=128)
def rows(relative, checksum):
    path = local_artifact(relative, checksum)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return tuple(json.loads(line) for line in stream)


def artifact_rows(descriptor):
    return rows(descriptor["path"], descriptor["sha256"])


@lru_cache(maxsize=8)
def catalog_leaves(path, checksum):
    if digest(path) != checksum:
        raise ValueError("The coverage catalog does not match the active snapshot")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return frozenset(key for key in json.load(stream)["nodes"] if key.count("/") == 3)


def current_sources(archive, progress):
    fingerprints = archive.get("input_fingerprints", {})
    return {name for name in progress.get("source_profile", {})
            if (fingerprint := progress.get("input_fingerprints", {}).get(f"DirtyInputData/{name}"))
            and fingerprints.get(f"DirtyInputData/{name}") == fingerprint}


def supplier_evidence(row):
    return row["source"], sha256(row["evidence"].encode()).hexdigest()


def training_coverage(state, progress, archives):
    checkpoint = next((run["checkpoint"] for run in reversed(progress["runs"])
                       if run.get("checkpoint") and "training" in run and run.get("run_status") == "completed"),
                      state.get("model_selection", {}).get("breadth_resume", {}).get("checkpoint")
                      or state.get("model_selection", {}).get("reference_checkpoint"))
    if not checkpoint or "training.json" not in checkpoint.get("files", {}):
        return set(), set(), None
    ledger = local_artifact(checkpoint["path"] + "/training.json", checkpoint["files"]["training.json"])
    data = read_json(ledger)
    events = data["events"]
    labels = {row["expected"] for row in events if row.get("expected") and row.get("answer") != "X"}
    native_ids = {row["id"] for row in events if row.get("training_variant") == "native caption corroborated"}
    archive = next((archive for archive in archives if archive["session"] == ledger.parent.parent.name), {})
    sources = current_sources(archive, progress)
    bank = data.get("config", {}).get("training")
    articles = {supplier_evidence(row) for row in artifact_rows(bank)
                if row["id"] in native_ids and row["source"] in sources} if native_ids and bank else set()
    return labels, articles, checkpoint["steps"]


def teacher_coverage(task, progress, archives):
    labels, articles = set(), set()
    for archive in archives:
        if archive.get("catalog", {}).get("snapshot_sha256") != progress["catalog"]["snapshot_sha256"]:
            continue
        sources = current_sources(archive, progress)
        for run in archive["runs"]:
            trace = run.get("diagnostics", {})
            if (not run.get("scores") or not run.get("review")
                    or not trace.get("path", "").endswith(".jsonl")):
                continue
            try:
                evaluated = [record.get("fitted", record.get("mlx_metal", record))
                             for record in artifact_rows(trace)]
                scored = {row["id"]: row for row in evaluated
                          if isinstance(row, dict) and "prediction" in row and "id" in row}
                labels.update(row["expected"] for row in scored.values() if row.get("expected"))
                native = {key for key, row in scored.items()
                          if key.startswith("native-") and row.get("source") in sources}
                if native:
                    config = read_json(task / "experiments/configs" / f"{run['id']}.json")
                    articles.update(supplier_evidence(row) for row in artifact_rows(config["panel"])
                                    if row["id"] in native and row["source"] in sources)
            except (KeyError, OSError, ValueError):
                continue
    return labels, articles


def share(count, total, digits):
    return f"{count / total:.{digits}%} · {count:,} / {total:,}" if total else "—"


def render_coverage(task, state, progress, archives):
    catalog = progress.get("catalog", {})
    if not catalog.get("snapshot") or not progress.get("source_articles"):
        return ""
    snapshot = catalog["snapshot"]
    if Path(snapshot).name != snapshot:
        raise ValueError("Invalid coverage catalog snapshot name")
    leaves = catalog_leaves(task / "references/catalogs" / snapshot, catalog["snapshot_sha256"])
    trained, training_articles, steps = training_coverage(state, progress, archives)
    evaluated, evaluation_articles = teacher_coverage(task, progress, archives)
    trained &= leaves
    evaluated &= leaves
    total = progress["source_articles"]
    training = f"Training · LoRA {steps:,}" if steps is not None else "Training"
    prepared = ""
    if path := state["datasets"].get("all_catalog_golden_coverage"):
        manifest = read_json(task / path)
        if manifest.get("catalog_sha256") == catalog["snapshot_sha256"]:
            prepared = f"<p>Prepared Golden Synthetic categories · {share(manifest['leaves'], len(leaves), 1)}</p>"
    return (
        "<h3>Training and Teacher evaluation coverage</h3>"
        + table(("Coverage", training, "Teacher evaluation", "Either"),
                [("EZ-base level-4 categories", share(len(trained), len(leaves), 1) if steps is not None else "—",
                  share(len(evaluated), len(leaves), 1), share(len(trained | evaluated), len(leaves), 1)),
                 ("DirtyInput articles (estimate)", share(len(training_articles), total, 3) if steps is not None else "—",
                  share(len(evaluation_articles), total, 3), share(len(training_articles | evaluation_articles), total, 3))])
        + "<p>Teacher evaluation uses available scored cases. The DirtyInput estimate counts matching real article "
          "evidence in the same source file once.</p>"
        + prepared
    )
